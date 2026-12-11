#!/usr/bin/env python3
"""Pure-Heavy Softmax trace checker and isolated public runner.

Revision 2026-12-03, Codex: independently check both UPTs, all physical final
writes/readbacks, stage values and repeated batch completions. The AH19 checker
reuses the UDM/DSW observer and supplies its own numerical contract.

历史修订
修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-11-10：全量检查四行有序部分和及双路FDIV，按实际阶段路由核对固定II2/II10；原C/cmodel保持。
修订 2026-11-05：默认4行x16列，保留完整参考及缺失/额外项检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-09：检查Medm4输出的bank1业务写地址/数据，末笔写接受作为完成端点。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes as ct
import datetime as dt
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
U32 = ct.c_uint32
WORDS = ct.POINTER(U32)
SENTINEL = 0x7FC00001
FIXTURES = ("regular", "equal", "negative", "lastpeak", "signed-zero", "rounding", "random")


def f32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def bits(number):
    return struct.unpack("<I", struct.pack("<f", number))[0]


def ordered(word):
    return word ^ (0xFFFFFFFF if word >> 31 else 0x80000000)


def fixture_words(tag, n, requests, kind, folder, name):
    if kind == 6:
        words = hexwords(folder / (name + "_inputs.txt"))
        if len(words) != 2*requests*n:
            raise ValueError("wrong length for external FP32 input")
        return words
    result = []
    width = 16 if tag == 18 else 8
    for s in range(2*requests):
        for i in range(n):
            if kind == 1:
                v = -2.5
            elif kind == 2:
                v = -(1+(7*i+5*s)%37)*0.125 - (i//16 if tag == 18 else 0)
            elif kind == 3:
                k = 16 if tag == 18 else 32
                v = 6.25+s if i%k == k-1 else -0.25*(1+(11*i+s)%23)
            elif kind == 4:
                v = -0.0 if (i+s)%4 in (0,3) else 0.0
            elif kind == 5:
                v = 0.0 if i%width == 0 else -17.0-0.125*((i+s)%3)
            elif tag == 18:
                v = ((i+5*s)%17-8)*0.125
            else:
                v = (i if s == 0 else (i*(2*s+1)+s)%37)*0.125
            result.append(bits(v))
    return result


def hexwords(path):
    return [int(x, 16) for x in path.read_text(encoding="ascii").split()]


class Word(ct.Structure):
    _fields_ = [("y", U32), ("status", U32)]


class Reference:
    def __init__(self, case_dir, name, tag, model, build):
        if not case_dir.is_dir():
            case_dir = case_dir.with_name(case_dir.name.replace("ah", "aih", 1))
        if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
            raise ValueError("expected cbb_alul_ops_r0p4")
        so = build / "reference.so"
        sources = [model / "src" / n for n in ("alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c")]
        argv = ["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-fno-fast-math",
                "-ffp-contract=off", "-DAIHOT_NO_MAIN", "-I", str(model / "include"),
                str(case_dir / (name + ".c")), str(case_dir / (name + "_cmodel.c")),
                *map(str, sources), "-lm", "-o", str(so)]
        with (build / "reference-build.log").open("w", encoding="utf-8") as log:
            print(" ".join(argv), file=log, flush=True)
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        self.lib = ct.CDLL(str(so))
        for key in ("fadd", "fsub", "fmul", "fdiv"):
            func = getattr(self.lib, "alu_" + key)
            func.argtypes = [U32, U32, ct.c_int]
            func.restype = Word
        self.lib.alu_sfu_alg.argtypes = [ct.c_int, U32, ct.c_int]
        self.lib.alu_sfu_alg.restype = Word
        self.lib.alu_fp_ulp.argtypes = [U32, U32]
        self.lib.alu_fp_ulp.restype = U32
        self.name = name.split("_", 1)[1] + "_fp32"
        self.trace = getattr(self.lib, self.name + "_cmodel_trace")
        self.trace.argtypes = [WORDS, WORDS, ct.c_int, ct.c_int] + [WORDS] * (2 if tag == 18 else 3)
        self.trace.restype = None
        self.standard = getattr(self.lib, self.name)
        fp = ct.POINTER(ct.c_float)
        self.standard.argtypes = [fp, fp, ct.c_int, ct.c_int]
        self.standard.restype = None

    def add(self, a, b):
        return self.lib.alu_fadd(a, b, 0).y

    def mul(self, a, b):
        return self.lib.alu_fmul(a, b, 0).y

    def inv(self, a):
        return self.lib.alu_fdiv(0x3F800000, a, 0).y

    def exponent(self, x, maximum):
        delta = self.lib.alu_fsub(x, maximum, 0).y
        return self.lib.alu_sfu_alg(3, delta, 0).y

    def frame(self, words, dims, stages):
        n = len(words)
        x, y, std = (U32*n)(*words), (U32*n)(), (U32*n)()
        snapshots = [(U32*4)() for _ in range(stages)]
        self.trace(x, y, *dims, *snapshots)
        fp = ct.POINTER(ct.c_float)
        self.standard(ct.cast(x, fp), ct.cast(std, fp), *dims)
        return list(y), list(std), [list(a) for a in snapshots]


class Expected:
    def __init__(self):
        self.cells = defaultdict(list)
        self.out = []
        self.standard = []

    def add(self, bank, offset, value):
        self.cells[bank, offset].append(value)


def expected18(ref, raw, banks):
    exp = Expected()
    lanes = len(raw)//16
    for s in range(lanes//4):
        values = raw[s*64:(s+1)*64]
        yy, cc, (peaks, sums) = ref.frame(values, (4, 16), 2)
        exp.out.extend(yy)
        exp.standard.extend(cc)
        for r in range(4):
            lane = s*4+r
            best = ordered(0xFF800000)
            for col in range(16):
                i = r*16+col
                best = max(best, ordered(values[i]))
                exp.add(banks["m"], lane, best)
                exp.add(banks["e"], lanes*col+lane, ref.exponent(values[i], peaks[r]))
                exp.add(banks["out"], s*64+i, yy[i])
            exp.add(banks["m"], lane, peaks[r]^0x80000000)
            exp.add(banks["m"], 8+lane, sums[r])
            exp.add(banks["m"], 40+lane, ref.inv(sums[r]))
    return exp


AH18 = (18, "ah18_safety_softmax", 64,
        (dict(raw=0, out=1, m=3, e=7), dict(raw=2, out=4, m=5, e=6)), expected18)


class Audit:
    def __init__(self):
        self.count = 0
        self.messages = []

    def require(self, condition, message):
        if not condition:
            self.count += 1
            if len(self.messages) < 24:
                self.messages.append(message)


def streams(out, prefix):
    ticks = defaultdict(dict)
    for di in range(38):
        f = out / f"{prefix}dsw_di{di}.log"
        with f.open(encoding="ascii") as log:
            for line in log:
                if not line or line.startswith("#"):
                    continue
                cycle, valid, word, ready = line.split()
                if valid == "1":
                    if ready != "1":
                        raise ValueError(f"{f.name} backpressure at {cycle}")
                    ticks[int(cycle)][di] = int(word, 16)
    return ticks


def route_updates(path):
    changes = defaultdict(list)
    end = 0
    with path.open(encoding="ascii") as f:
        for line in f:
            if line.startswith("#"):
                continue
            t, _, instr = line.split()
            end, v = int(t), int(instr, 16)
            dst, src = (v >> 32) & 31, (v >> 37) & 31
            if v >> 63 == 0 and 16 <= dst < 30:
                if src:
                    raise ValueError("unsupported non-immediate DSW routing")
                changes[end+2].append((dst-16, v & 0xffffffff))
    return changes, end


def image_audit(root, layout, audit):
    result = {}
    expected_cores = {(0, j) for j in range(2)} | {(1, j) for j in range(4)}
    if set(layout) != expected_cores:
        raise ValueError("wrong live UPT/core set")
    for (u, core), (nc, nd, nr) in layout.items():
        prefix = ("" if u == 0 else "upt1_") + f"upu{core}_"
        folder = root / "run/in"
        cp = hexwords(folder / (prefix+"cp_iram_init.hex"))
        dp = hexwords(folder / (prefix+"dp_iram_init.hex"))
        ram = hexwords(folder / (prefix+"dp_Dram_init.hex"))
        msg = f"UPT{u}.H{core}"
        for values, span in ((cp, nc), (dp, nd), (ram, nr)):
            audit.require(0 < span <= 1024 and span <= len(values) <= 1024 and not any(values[span:]),
                          f"{msg} invalid image span {span}/{len(values)}")
        for i, v in enumerate(cp[:nc]):
            audit.require((v & 1023) < nd, f"{msg} CP{i} DP target out of range")
            if v>>31 and ((v>>22)&7 == 0 or (v>>25)&7 == 0):
                audit.require(((v>>12)&1023) < nc, f"{msg} CP{i} jump out of range")
        result[msg] = dict(cp=nc, dp=nd, local_words=nr)
    return result


def decode(word, port, write):
    mode, mask, offset = (word>>26)&3, (word>>10)&65535, word&1023
    selected = [j for j in range(16) if mask & (1<<j)]
    if mode == 0 and len(selected) == 1:
        return [(selected[0], offset, port)]
    if mode == 1 and selected == [port]:
        return [(port, offset, port)]
    if mode == 2 and selected and not write:
        return [(port, offset, j) for j in selected]
    if mode == 3 and selected:
        return [(j, offset, j) for j in selected]
    raise ValueError(f"invalid {'write' if write else 'read'} p{port} address {word:08x}")


def read_bus(work, upt, audit):
    prefix = "" if upt == 0 else "upt1_"
    out = work/"run/out"
    mem = [hexwords(work/"run/in"/f"{prefix}udm_mb{b}_init.hex") for b in range(16)]
    if any(len(x)!=1024 for x in mem):
        raise ValueError("expected full 1024-word UDM initialization")
    initial = [a.copy() for a in mem]
    ticks = streams(out, prefix)
    changes, end = route_updates(out/f"{prefix}dsw_inst.log")
    with (out/f"{prefix}uctl_inst.log").open(encoding="ascii") as f:
        start = int(next(l for l in f if not l.startswith("#")).split()[0])
    writes, reads, writers = defaultdict(list), defaultdict(list), {}
    returns = set()
    route, ports = 0, []
    valid_cores = 2 if upt == 0 else 4
    for t in range(start, end+1):
        if t in changes:
            for j, v in changes[t]:
                route = (route & ~(0xffffffff<<(32*j))) | (v<<(32*j))
            def di(n):
                return ((route>>(6*n))&63)-1
            ports = [(p, di(24+3*p), di(25+3*p), di(26+3*p)) for p in range(16)
                     if any(di(24+3*p+k)>=0 for k in (0,1,2))]
        src, mrd = ticks.get(t, {}), ticks.get(t+1, {})
        if any(valid_cores*2 <= j < 16 for j in src):
            audit.require(False, f"UPT{upt} C{t} inactive compute core transmitted")
        busy = set()
        for p, wa, wd, ra in ports:
            # In this noVCD monitor a UDM MRD word is stamped one tick later than
            # a Heavy TX word delivered at the same destination edge. The command,
            # returned address, paired write and subsequent real readback are all checked.
            aw = (mrd if 20<=wa<36 else src).get(wa)
            dw = (mrd if 20<=wd<36 else src).get(wd)
            ar = src.get(ra)
            if aw is not None or dw is not None:
                if aw is None or dw is None:
                    audit.require(False, f"UPT{upt} C{t} p{p} unpaired MWA/MWD {aw}/{dw}")
                else:
                    for b, i, _ in decode(aw, p, True):
                        audit.require(b not in busy,f"UPT{upt} C{t} bank {b} write collision")
                        busy.add(b)
                        writes[b].append((t+1, i, dw))
                        writers[b,t+1] = wd
                        mem[b][i] = dw
            if ar is not None:
                selected = decode(ar, p, False)
                for b in {x[0] for x in selected}:
                    audit.require(b not in busy, f"UPT{upt} C{t} bank {b} read collision")
                    busy.add(b)
                for b, i, ret in selected:
                    ident = (t+2,20+ret)
                    v = ticks.get(t+2,{}).get(20+ret)
                    audit.require(ident not in returns,f"UPT{upt} C{t} MRD{ret} conflict")
                    returns.add(ident)
                    audit.require(v==mem[b][i],f"UPT{upt} C{t} p{p} MB{b}[{i}] MRD={v} expected={mem[b][i]:08x}")
                    reads[b].append((t+2,i,v))
    actual = {(t,j) for t,dd in ticks.items() for j in dd if 20<=j<36}
    audit.require(returns==actual, f"UPT{upt} unexpected or missing UDM returns ({len(returns^actual)})")
    return initial, mem, writes, reads, start, end, writers


def check_engine(ref, calc, banks, data, nreq, n, rounds, audit, label):
    initial, memory, writes, reads, start, end, writers = data
    size = nreq*n
    x = initial[banks["raw"]][:size]
    expected = calc(ref,x,banks)
    actual = defaultdict(list)
    for b in banks.values():
        for t,i,v in writes[b]:
            actual[b,i].append(v)
    audit.require(set(actual)==set(expected.cells),f"{label} unexpected/missing cells {list(set(actual)^set(expected.cells))[:8]}")
    for k,words in expected.cells.items():
        observed = actual.get(k,[])
        audit.require(observed==words*rounds,
                      f"{label} MB{k[0]}[{k[1]}] events {len(observed)}/{len(words)*rounds}: "
                      f"{[f'{v:08x}' for v in observed[:3]]} vs {[f'{v:08x}' for v in words[:3]]}")
    ob, ib = banks["out"], banks["raw"]
    audit.require(all(w==SENTINEL for w in initial[ob]),f"{label} output sentinel initialization")
    y = writes[ob]
    audit.require(len(y)==size*rounds, f"{label} final writes {len(y)}/{size*rounds}")
    completions=[]
    lanes=4*nreq
    e_gaps=set()
    y_gaps=set()
    src0=1 if banks["raw"]==0 else 5
    for j in range(rounds):
        frame=y[j*size:(j+1)*size]
        audit.require(sorted(i for _,i,_ in frame)==list(range(size)),f"{label} batch {j} final address coverage")
        if frame: completions.append(frame[-1][0])
        y_gaps.update(b[0]-a[0] for a,b in zip(frame,frame[1:]))
        ee=writes[banks["e"]][j*size:(j+1)*size]
        e_gaps.update(b[0]-a[0] for a,b in zip(ee,ee[1:]))
        parities=defaultdict(set)
        for tick,index,_ in frame:
            owner=0 if "pre" not in banks else index//32 if nreq==2 else index%2
            audit.require(writers[ob,tick]==src0+2*owner,f"{label} C{tick} wrong final producer")
            parities[owner].add(tick%2)
        if "pre" in banks:
            audit.require(len(parities[0])==len(parities[1])==1 and parities[0]!=parities[1],
                          f"{label} same-bank Heavy pair lost its odd/even phases")
    audit.require(e_gaps=={1 if nreq==2 else 2},f"{label} E issue gaps {sorted(e_gaps)}")
    if "pre" not in banks:
        audit.require(y_gaps=={1},f"{label} final FMUL issue gaps {sorted(y_gaps)}")
    last = completions[-1] if completions else start
    readback=[(i,v) for t,i,v in reads[ob] if t>last]
    audit.require(readback==list(enumerate(expected.out+[SENTINEL]*(1024-size))),
                  f"{label} physical output or guard readback differs ({len(readback)}/1024)")
    back_in=[(i,v) for t,i,v in reads[ib] if t>last]
    audit.require(back_in==list(enumerate(x)),f"{label} physical input readback differs")
    audit.require(not writes[ib] and memory[ib]==initial[ib],f"{label} input modified")
    audit.require(end>last+4,f"{label} missing quiet observation window")
    abs_err=max(abs(f32(v)-f32(c)) for v,c in zip(expected.out,expected.standard))
    ulp=max(ref.lib.alu_fp_ulp(v,c) for v,c in zip(expected.out,expected.standard))
    std_diff=sum(v!=c for v,c in zip(expected.out,expected.standard))
    by_index=defaultdict(list)
    for bank in banks.values():
        for tick,index,_ in writes[bank]:
            by_index[bank,index].append(tick)
    stages={}
    max_gaps=set()
    if audit.count==0:
        m=banks["m"]
        def last_at(indices,ordinals):
            return max(by_index[m,i][k] for i,k in zip(indices,ordinals))
        cols=n//4
        stages["local_max"]=last_at(range(lanes),[cols-1]*lanes)
        for i in range(lanes):
            events=by_index[m,i][:cols]
            max_gaps.update(b-a for a,b in zip(events,events[1:]))
        stages["peaks"]=last_at(range(lanes),[cols+int("pre" in banks and i%4!=0) for i in range(lanes)])
        stages["last_E"]=writes[banks["e"]][size-1][0]
        stages["sums"]=last_at(range(8,8+lanes),[0]*lanes)
        if "pre" in banks:
            stages["alphas"]=max(by_index[banks["alpha"],i][1] for i in range(lanes))
            for j in range(rounds):
                alpha_times=[by_index[banks["alpha"],i][2*j+1] for i in range(lanes)]
                exp_times=[t for t,_,_ in writes[banks["e"]][j*size:(j+1)*size]]
                joined=alpha_times+exp_times
                audit.require({b-a for a,b in zip(joined,joined[1:])}=={1 if nreq==2 else 2},
                              f"{label} alpha/E input frame has a bubble or an extra beat")
            stages["L3"]=max(by_index[m,51+4*s][0] for s in range(nreq))
            stages["premultiplied"]=max(by_index[banks["pre"],i][0] for i in range(8*nreq))
            stages["inverses"]=last_at(range(64,64+nreq),[0]*nreq)
        else:
            stages["inverses"]=last_at(range(40,40+lanes),[0]*lanes)
        stages["last_Y"]=completions[0]
    return dict(words=size*rounds,first_write=y[0][0] if y else None,completions=completions,
                first_batch_stages=stages,MAX_round_gaps=sorted(max_gaps),E_gaps=sorted(e_gaps),Y_gaps=sorted(y_gaps),
                guard_reads=1024-size,input_readback=size,max_abs_err=abs_err,max_ulp=ulp,standard_differences=std_diff)


def verify(spec, directory, model, reference_choice="cmodel", destination=None):
    tag,name,n,layouts,calc=spec
    directory=directory.resolve()
    out=directory/"run/out"
    dest=destination or out
    rows=(out/(name+"_layout.txt")).read_text().splitlines()
    version,ctag,sreq,sround,sfix=rows[0].split()
    req,rounds,fixture=map(int,(sreq,sround,sfix))
    if (version,ctag)!=("pure_heavy_r1",str(tag)) or req not in (1,2) or not 1<=rounds<=8:
        raise ValueError("incompatible case image")
    audit=Audit()
    layout={}
    for line in rows[1:]:
        u,c,nc,nd,nr=map(int,line.split())
        layout[u,c]=(nc,nd,nr)
    images=image_audit(directory,layout,audit)
    case_dir=directory/"app/aihot_fp32"/name
    if not (case_dir/(name+".c")).exists():
        case_dir=HERE.parent/name
    ref=Reference(case_dir,name,tag,model,dest)
    sides={}
    inputs=fixture_words(tag,n,req,fixture,directory/"run/in",name)
    for u,neng in [(0,1),(1,2)]:
        data=read_bus(directory,u,audit)
        for i in range(neng):
            actual=data[0][layouts[i]["raw"]][:req*n]
            audit.require(actual==inputs[i*req*n:(i+1)*req*n],f"UPT{u} engine {i} input differs from fixture")
        allowed={b for layout in layouts[:neng] for b in layout.values()}
        audit.require(not any(events for b,events in data[2].items() if b not in allowed), f"UPT{u} write outside engine banks")
        stats=[check_engine(ref,calc,layouts[i],data,req,n,rounds,audit,f"UPT{u}.{'AB'[i]}") for i in range(neng)]
        C=2*neng; count=n*req*neng
        completion=[max(item) for item in zip(*(e["completions"] for e in stats))]
        gaps=[b-a for a,b in zip(completion,completion[1:])]
        t0=completion[0]-data[4] if completion else None
        sides[f"UPT{u}"]=dict(alu=C,batch_items=count,engines=stats,completions=completion,
                              T=t0,alu_ii=C*t0/count if t0 is not None else None,
                              batch_gaps=gaps,steady_alu_ii=(C*gaps[0]/count if len(gaps)>=2 and len(set(gaps))==1 else None))
        if rounds>=3:audit.require(len(gaps)==rounds-1, f"UPT{u} incomplete repeated batches")
        if reference_choice=="standard":
            audit.require(not sum(s["standard_differences"] for s in stats), "optional standard-C bit comparison differs")
    result=dict(case=name,tag=version,requests_per_engine=req,batches=rounds,fixture=FIXTURES[fixture],
                images=images,sides=sides,errors=audit.messages,error_count=audit.count,passed=not audit.count)
    (dest/(name+"_result.json")).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


def report(result):
    rows=[result["case"]+" 纯 Heavy","dtype          : fp32"]
    for side,s in result["sides"].items():
        a=max(e["max_abs_err"] for e in s["engines"]);u=max(e["max_ulp"] for e in s["engines"])
        rows.extend([f"{side}           : C={s['alu']} input={s['batch_items']} T={s['T']} "
                     f"ALU_II={s['alu_ii']} steady={s['steady_alu_ii']} max_abs_err={a:.9g} ULP={u}"])
    s=result["sides"]["UPT0"]
    tp=s['T']/s['batch_items'] if s['T'] is not None else None
    rows += ["=== PERFORMANCE (UPT0) ===","dtype          : fp32","core           : Heavy/UPT0",
             f"alu count      : {s['alu']} (UPT0)",f"input num      : {s['batch_items']}",
             f"net throughput : {tp:.6g} cyc/input" if tp is not None else "net throughput : N/A",
             f"per-alu ii     : {s['alu_ii']:.6g} alu*cyc/input" if s['alu_ii'] is not None else "per-alu ii     : N/A",
             f"e2e delay      : {s['T']} cycles",
             f"e2e throughput : {tp:.6g} cyc/input" if tp is not None else "e2e throughput : N/A",
             *result["errors"],"RESULT        : "+("PASS" if result["passed"] else "FAIL")]
    return "\n".join(rows)+"\n"

def isolated_run(spec, here, opt):
    tag,name,n,_,_=spec
    project=next(p for p in here.parents if (p / "run_all.py").is_file())
    binary=project/"upc_noVCD.vrl"
    if not binary.is_file():
        raise FileNotFoundError(binary)
    with binary.open("rb") as selected:
        native = selected.read(4) == b"\x7fELF"
    if not native:
        raise ValueError("the selected upc_noVCD.vrl is not a native Linux image")
    stamp=dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    evidence=(opt.run_dir or project/"run/compiler-ai/aihot_fp32"/name/stamp).resolve()
    evidence.mkdir(parents=True,exist_ok=False)
    temporary=Path("/tmp/codex_ah18_ah19_2h4h")
    temporary.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary,prefix=name+"_public_") as folder:
        run=Path(folder)
        for d in ("run/scripts","run/flists","run/in","run/out","sw/design","hw/test","app/aihot_fp32"):
            (run/d).mkdir(parents=True,exist_ok=True)
        for rel in ("run_all.py","run/scripts/run_sw_compile.py","run/scripts/run_sim.py"):
            shutil.copy2(project/rel,run/rel)
        for rel in ("run/flists/flist_upc_all.txt","sw/design/uasm","hw/test/u2chip"):
            (run/rel).symlink_to(project/rel,target_is_directory=(project/rel).is_dir())
        (run/"upc_noVCD.vrl").symlink_to(binary)
        (run/"app/c_model").symlink_to(opt.c_model_root.resolve(),target_is_directory=True)
        src=run/"app/aihot_fp32"/name
        src.mkdir()
        for ending in (".v",".c","_cmodel.c","_check.py"):
            shutil.copy2(here/(name+ending),src/(name+ending))
        if tag==19:
            common=here.parent/"ah18_safety_softmax/ah18_safety_softmax_check.py"
            destination=src.parent/common.parent.name/common.name
            destination.parent.mkdir();shutil.copy2(common,destination)
        (run/"run/in"/(name+"_profile.txt")).write_text(
            f"{opt.requests} {opt.batches} {FIXTURES.index(opt.distribution)}\n",encoding="ascii")
        if opt.distribution=="random":
            rng=random.Random(opt.seed)
            raw=[bits(rng.uniform(-16,16)) for _ in range(2*opt.requests*n)]
            (run/"run/in"/(name+"_inputs.txt")).write_text("".join(f"{x:08x}\n" for x in raw),encoding="ascii")
        cmd=[sys.executable,"-B","run_all.py","-sim","-case",name+"_fp32","-simulator","verilator",
             "-sw_only","-defineHW","WAVE_VCD_DISABLE","-log",str(run/"run/out/public.log")]
        env=os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1",U2CHIP_CMODEL_ROOT=str(opt.c_model_root.resolve()),
                   SOFTMAX_CHECK_REFERENCE=opt.reference)
        with (evidence/"formal.log").open("w",encoding="utf-8") as log:
            print("model =",binary.resolve(),"\ncommand ="," ".join(cmd),file=log,flush=True)
            status=subprocess.run(cmd,cwd=run,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
        # Keep exactly the sources, images, reference and port traces needed for independent replay.
        shutil.copytree(run/"app/aihot_fp32",evidence/"app/aihot_fp32")
        shutil.copytree(run/"run/in",evidence/"run/in")
        dest=evidence/"run/out";dest.mkdir()
        for f in (run/"run/out").iterdir():
            if f.is_file() and (f.name.startswith(name) or f.name in {"public.log","reference-build.log","bitmatch.txt"}
                or any(f.name.startswith(p+"dsw_di") or f.name in {p+"dsw_inst.log",p+"uctl_inst.log"} for p in ("","upt1_"))):
                shutil.copy2(f,dest/f.name)
        report_file=dest/"bitmatch.txt"
        if report_file.exists(): print(report_file.read_text(encoding="utf-8"),end="")
        print("case artifacts :",evidence)
        return status


def cli(spec, here):
    project=next(p for p in here.parents if (p / "run_all.py").is_file())
    tag,name,n,_,_=spec
    ap=argparse.ArgumentParser(description=name+" 2H/4H")
    ap.add_argument("root",nargs="?",type=Path,help="replay a saved run")
    ap.add_argument("--run",action="store_true",help="run the public runner in an isolated root")
    ap.add_argument("--run-dir",type=Path)
    ap.add_argument("--requests",type=int,choices=(1,2),default=2,help="requests per 2H engine")
    ap.add_argument("--batches",type=int,choices=range(1,9),default=1)
    ap.add_argument("--distribution",choices=FIXTURES,default="regular")
    ap.add_argument("--seed",type=int,default=20261203)
    ap.add_argument("--n",type=int,choices=[n],default=n)
    ap.add_argument("--c-model-root",type=Path,default=os.environ.get("U2CHIP_CMODEL_ROOT") or project/"app/c_model")
    ap.add_argument("-simulator","--simulator",choices=["verilator"],default="verilator")
    ap.add_argument("-defineHW",action="append",default=[])
    ap.add_argument("--no-perf",action="store_true")
    ap.add_argument("--reference",choices=("cmodel","standard"),default=os.environ.get("SOFTMAX_CHECK_REFERENCE","cmodel"))
    opt=ap.parse_args()
    if any(m!="WAVE_VCD_DISABLE" for m in opt.defineHW):
        ap.error("this case's verified simulation configuration is WAVE_VCD_DISABLE")
    if opt.run:
        return isolated_run(spec,here,opt)
    wd=(opt.root or Path.cwd()).resolve()
    out=wd/"run/out"
    try:
        logname=os.environ.get("PUT_CASE_LOG")
        if logname:
            public=Path(logname).read_text(encoding="utf-8")
            if not ((name in public or name.replace("ah", "aih", 1) in public) and any(m in public for m in ("upc_noVCD.vrl", "upc_rls_nw.vrl", "upc_rls.vrl")) and ">> Simulation Start" in public and ">> Simulation End" in public) or \
                    any(s in public for s in ("%Error","Reached max sim time","Assertion failed")):
                raise ValueError("incomplete or mismatched public noVCD run")
        if opt.root:
            with tempfile.TemporaryDirectory(prefix="softmax_replay_") as tmp:
                result=verify(spec,wd,opt.c_model_root.resolve(),opt.reference,Path(tmp))
        else:
            result=verify(spec,wd,opt.c_model_root.resolve(),opt.reference)
        msg=report(result)
        if not opt.root:(out/"bitmatch.txt").write_text(msg,encoding="utf-8")
        print(msg if not opt.no_perf else msg.splitlines()[-1],end="\n")
        return int(not result["passed"])
    except (OSError,ValueError,IndexError,KeyError,RuntimeError,subprocess.CalledProcessError) as exc:
        msg=f"{name} {exc}\nRESULT        : FAIL\n"
        if out.is_dir() and not opt.root:(out/"bitmatch.txt").write_text(msg,encoding="utf-8")
        print(msg);return 1


if __name__=="__main__":
    raise SystemExit(cli(AH18,HERE))
