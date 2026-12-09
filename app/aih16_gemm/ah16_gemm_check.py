#!/usr/bin/env python3
"""AH16 INT32, 8×8×16. 正式入口读取本次公共运行，--run 在专属目录装配并运行。
修订 2026-12-02，Codex：独立整数 C，四列最终写对与设备回读，分开统计稳态和冷启动。
标量 FP32 检查器、修订和原 bitmatch 保存在 bak。
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "run_all.py").is_file())
CASE = "ah16_gemm"
DEFINE = "ah16_gemm_fp32"
ARCH = "int32_tpu_four_row_feedback"
M, N, K = 8, 8, 16
OUTPUTS, MACS = M * N, M * N * K
MASK = 0xffffffff
MODEL_END = ">> Simulation End"


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats) -> dict:
    """检查本用例的 UDM 写路由、地址、数据、数量及握手相位。"""
    work = Path(work)
    if not specs or len(specs) != len(targets):
        raise ValueError("输出布局与独立参考组数不符")
    if any(len(target) != spec["count"]
           for spec, target in zip(specs, targets)):
        raise ValueError("输出布局与独立参考项数不符")
    errors, counts = [], {}
    route_words = [int(x, 16) for x in (work / "run/in/dsw_iram_init.hex").read_text(
        encoding="utf-8").split()][:14]
    route = 0
    if len(route_words) != 14:
        errors.append("DSW 静态路由镜像不足14字")
    for i, word in enumerate(route_words):
        if word >> 63 or (word >> 37) & 31 or ((word >> 32) & 31) != 0x10 + i:
            errors.append(f"DSW 配置字[{i}]格式不符")
        route |= (word & 0xffffffff) << (32 * i)

    def require_route(output, source_di):
        if (route >> (6 * output)) & 63 != source_di + 1:
            errors.append(f"DO{output}未连接要求的 DI{source_di}")

    observed = {}
    obligations = {}

    def stream(di, count):
        if di not in observed:
            observed[di] = read_beats(work / f"run/out/dsw_di{di}.log")
        if di in obligations and obligations[di] != count:
            errors.append(f"同一 DI{di} 被要求不同事务数量")
        obligations[di] = count
        return observed[di]

    groups, ordered, write_cycles, data_cycles = [], [], [], []
    required = sum(len(target) for target in targets)
    cursor = 0
    for k, (spec, target) in enumerate(zip(specs, targets)):
        count, bank = spec["count"], spec["bank"]
        base = 1 << (10 + bank)
        addresses = [base | i for i in range(count)]
        wa = stream(spec["address_di"], count)
        wd = stream(spec["data_di"], count)
        require_route(24 + 3 * spec["port"], spec["address_di"])
        require_route(25 + 3 * spec["port"], spec["data_di"])
        counts[f"output{k}/write_address"] = len(wa)
        counts[f"output{k}/write_data"] = len(wd)
        write_cycles.extend(c for c, _ in wa + wd)
        data_cycles.extend(c for c, _ in wd)
        if len(wa) != count or len(wd) != count:
            errors.append(f"输出{k}写地址/数据应各{count}项，实际{len(wa)}/{len(wd)}")
        for i, (_, address) in enumerate(wa):
            if i >= count or address != addresses[i]:
                errors.append(f"输出{k}写地址[{i}]不符：0x{address:08x}")
        for i, (cycle, value) in enumerate(wd):
            phase = 0
            if i < len(wa) and cycle != wa[i][0] + phase:
                errors.append(f"输出{k}写地址/数据[{i}]相位不符：{wa[i][0]}/{cycle}，要求数据偏移{phase}")
            if i < len(target) and value != target[i]:
                errors.append(f"输出{k}写数据[{i}]与独立参考不符")

        group = wd
        groups.append(group)
        indices = spec.get("indices", list(range(cursor, cursor + len(target))))
        for j, beat in enumerate(group):
            index = indices[j] if j < len(indices) else required + k * (count + 1) + j
            ordered.append((index, beat))
        cursor += len(target)

    ordered.sort(key=lambda item: item[0])
    # 同一 DI 兼作计算 TX 和写数据，或被多处引用，只统计一次额外/缺失拍。
    extra = sum(max(0, len(observed[di]) - count) for di, count in obligations.items())
    missing = sum(max(0, count - len(observed[di])) for di, count in obligations.items())
    return {
        "pass": not errors, "errors": errors, "counts": counts,
        "extra_beats": extra, "missing_beats": missing,
        "write_observation": "DSW DI valid/ready + actual assembled UDM MWA/MWD route",
        "output_layout": [{key: value for key, value in spec.items()
                           if key not in ("addresses", "indices")} for spec in specs],
        "writeback_verified": not errors,
        "write_first_cycle": min(write_cycles) if write_cycles else None,
        "write_last_cycle": max(write_cycles) if write_cycles else None,
        "write_data_first_cycle": min(data_cycles) if data_cycles else None,
        "write_data_last_cycle": max(data_cycles) if data_cycles else None,
        "mean_cycles_per_write_output": ((max(data_cycles) - min(data_cycles)) / (len(data_cycles) - 1)
                                         if len(data_cycles) > 1 else None),
        "write_groups": groups, "write_stream": [beat for _, beat in ordered],
    }


def need(condition, message):
    if not condition:
        raise ValueError(message)


def write_words(path, words):
    path.write_text("".join(f"{v & MASK:08x}\n" for v in words), encoding="ascii")


def read_words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def fixture(kind, seed):
    if kind == "regular":
        return [i % 17 - 8 for i in range(M*K)], [i % 7 - 3 for i in range(K*N)]
    if kind == "random":
        rng = random.Random(seed)
        return [rng.getrandbits(32) for _ in range(M*K)], [rng.getrandbits(32) for _ in range(K*N)]
    if kind == "last-k":
        a, b = [0]*(M*K), [0]*(K*N)
        for i in range(M):
            a[i*K+K-1] = (0, -1, 3, 0x80000000, 0, 7, -11, 19)[i]
        b[-N:] = [1, -1, 3, -7, 17, -31, 0x80000000, 0x7fffffff]
        return a, b
    edge = (0x80000000, 0xffffffff, 0x7fffffff, 0, 1, 0x80000001, 0x55555555)
    a = [edge[(i*3+i//K) % len(edge)] for i in range(M*K)]
    b = [edge[(i*5+i//N) % len(edge)] for i in range(K*N)]
    return a, b


def guard(bank, offset):
    return 0xa5000000 + 1024*bank + offset


def bank_images(a, b):
    banks = [[guard(bank, off) for off in range(1024)] for bank in range(12)]
    for i in range(M):
        for k in range(K):
            banks[k%4][16*(i//4)+4*(k//4)+i%4] = a[i*K+k] & MASK
    for k in range(K):
        for j in range(N):
            banks[4+k%4][16*(j//4)+4*(k//4)+j%4] = b[k*N+j] & MASK
    return banks


def independent_c(source, a, b):
    with tempfile.TemporaryDirectory(prefix="codex_ah16_c_") as tmp:
        lib_path = Path(tmp) / "gemm.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                        "-fPIC", "-shared", "-DAIHOT_NO_MAIN", str(source), "-o", str(lib_path)], check=True)
        fn = ctypes.CDLL(str(lib_path)).gemm_int32
        word = ctypes.c_int32
        fn.argtypes = [ctypes.c_int]*3 + [ctypes.POINTER(word)]*3
        fn.restype = None
        output = (word*OUTPUTS)()
        fn(M, N, K, (word*len(a))(*a), (word*len(b))(*b), output)
        return [value & MASK for value in output]


def beats(path):
    """保留本次监视器的绝对拍号。有效而不就绪属于本合同的供数/消费错误。"""
    rows = []
    length = 0
    for line in path.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        cyc, valid, data, ready = line.split()
        need(int(cyc) == length and valid in ("0","1") and ready in ("0","1"),
             f"{path.name} 记录不连续或握手不确定，拍 {cyc}")
        length += 1
        if valid == "1":
            need(ready == "1", f"{path.name} 在 C{cyc} 出现反压")
            rows.append((int(cyc), int(data, 16)))
    need(length, f"{path.name} 无采样")
    return rows


def equal(actual, expected, name):
    need(len(actual) == len(expected), f"{name} 数量 {len(actual)}，应为 {len(expected)}")
    for idx, (got, want) in enumerate(zip(actual, expected)):
        need(got == want, f"{name}[{idx}] 实际 {got}，期望 {want}")


def expected_inputs(a, b):
    addr_a, addr_b, av, bv, partial = [], [], [], [], []
    for q in range(2):
        for h in range(2):
            for t in range(4):
                for s in range(4):
                    i = 4*h+s
                    addr_a.append(0x0c003c00 + 16*h+4*t+s)
                    addr_b.append(0x0c03c000 + 16*q+4*t+s)
                    av.append([a[i*K+4*t+r] & MASK for r in range(4)])
                    bv.append([b[(4*t+r)*N+4*q+s] & MASK for r in range(4)])
                    partial.append([sum(a[i*K+4*t+r]*b[(4*t+r)*N+4*q+j] for r in range(4)) & MASK
                                    for j in range(4)])
    return addr_a, addr_b, av, bv, partial


def check_route(work):
    routes = {26:8, 38:9}
    for l in range(4):
        routes.update({16+l:20+l, 20+l:24+l, 2*l:16+l, 2*l+1:28+l,
                       48+3*l:2*l+1, 49+3*l:2*l})
    packed = sum((di+1) << (6*do) for do,di in routes.items())
    image = read_words(work/"run/in/dsw_iram_init.hex")
    expected = [(0x10+i)<<32 | ((packed>>(32*i)) & MASK) for i in range(14)]
    equal(image[:14], expected, "DSW 路由")
    trace = (work/"run/out/dsw_inst.log").read_text().splitlines()
    pcs = [int(line.split()[1]) for line in trace if line and line[0].isdigit()]
    need(pcs == list(range(14)) + [14]*(len(pcs)-14), "运行中 DSW 发生额外切路")


def evaluate(work, raw_a, raw_b, c_source):
    out = work/"run/out"
    need((out/"ah16_parameters.txt").read_text().split() == ["AH16_INT32_TPU","8","8","16"],
         "正式装配身份或工作量不符")
    console = (work/"simulation.log").read_text(encoding="utf-8")
    need(">> Simulation Start" in console and MODEL_END in console and
         not re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.I),
         "模型未正常自主结束或装载失败")
    for bank, expected in enumerate(bank_images(raw_a, raw_b)):
        equal(read_words(work/f"run/in/udm_mb{bank}_init.hex"), expected, f"初始MB{bank}")
    expected = independent_c(c_source, raw_a, raw_b)
    check_route(work)
    indices = [[i*N+4*q+l for q in range(2) for i in range(M)] for l in range(4)]
    targets = [[expected[i] for i in lane] for lane in indices]
    specs = [dict(count=16,bank=8+l,port=8+l,address_di=2*l+1,data_di=2*l,indices=indices[l])
             for l in range(4)]
    wb = inspect_output(work, specs, targets, beats)
    need(wb["pass"], " / ".join(wb["errors"][:8]))
    streams = {p:beats(out/f"dsw_di{p}.log") for p in range(32)}
    for p in range(10,16):
        need(not streams[p], f"未分配的 DI{p} 有有效数据")
    addr_a, addr_b, av, bv, partial = expected_inputs(raw_a, raw_b)
    def cycles(port):
        return [cyc for cyc,_ in streams[port]]
    def values(port):
        return [v for _,v in streams[port]]
    equal(values(8), addr_a, "A 读址")
    equal(values(9), addr_b+[0x0c3c0000+i for i in range(18)], "B 与末后回读地址")
    for l in range(4):
        for port, vectors in ((20+l,av),(24+l,bv),(16+l,partial)):
            equal(values(port), [row[l] for row in vectors], f"DI{port} 的原值或部分和")
            equal(cycles(port), cycles(port-l), f"DI{port} 四路同步")
        equal(cycles(20+l), [t+2 for t in cycles(8)], "A 地址→MRD")
        equal(cycles(24+l), [t+2 for t in cycles(9)[:64]], "B 地址→MRD")
        equal(cycles(16+l), [t+3 for t in cycles(20+l)], "A MRD→TPU部分和")
        equal(streams[2*l], beats(out/f"dsw_do{49+3*l}.log"), f"写数据源与目的{l}")
        equal(cycles(2*l), cycles(0), "四列终写同步")
        equal(values(28+l), targets[l]+[guard(8+l,16),guard(8+l,17)], f"MB{8+l}终态与保护字")
        equal(cycles(28+l), [t+2 for t in cycles(9)[64:]], "回读请求→返回")
    equal(streams[1], beats(out/"dsw_do48.log"), "p8写地址源与目的")
    cc = cycles(16)
    wa = cycles(0)
    final_pos = [n for n in range(64) if n%16>=12]
    delay = wa[0]-cc[final_pos[0]]
    equal(wa, [cc[n]+delay for n in final_pos], "各片仅末K提交")
    # DSW DI沿前和DO沿后的记录同号。无争用UNICAST由UDM在下一上升沿采样。
    end = wa[-1]+1
    need(cycles(9)[64] > end, "设备回读早于末笔有效写")
    trace = [line.split() for line in (out/"uctl_inst.log").read_text().splitlines()
             if line and line[0].isdigit()]
    need(trace[0][:2] == ["0","0"] and int(trace[-1][0]) >= cycles(28)[-1]+8,
         "UCTL 启动或末写后的静默观察不足")
    span = cc[-1]-cc[0]+1
    block_ii = [v-u for u,v in zip(cc[::4], cc[4::4])]
    frame_ii = [v-u for u,v in zip(wa[::4], wa[4::4])]
    result = dict(architecture=ARCH, dtype="int32", input_num=MACS, matches=OUTPUTS,
                  write_addresses=64, write_words=64, readback_results=64, guard_words=8,
                  column_writes=wa, tpu_partial_beats=len(cc), partial_span=span,
                  first_b=cycles(9)[0], first_a=cycles(8)[0], last_a=cycles(8)[-1],
                  first_partial=cc[0], last_partial=cc[-1], readback_interval=[cycles(28)[0],cycles(28)[-1]],
                  overlap_beats=len(set(cycles(8)) & set(cycles(9)[:64])), block_ii=block_ii,
                  frame_ii=frame_ii, first_write=wa[0]+1, source_end=wa[-1], e2e_delay=end,
                  net_throughput=span/MACS, alu_ii=6*span/MACS, e2e_throughput=end/MACS,
                  matrix_normalized=16*span/MACS, e2e_matrix_normalized=16*end/MACS,
                  functional_pass=True)
    result["performance_pass"] = (max(block_ii)<=4 and max(frame_ii)<=16 and span<=64 and end<=107)
    result["pass"] = result["performance_pass"]
    detail = []
    for i in range(M):
        for j in range(N):
            lane, offset = j%4, (j//4)*M+i
            tick, written = streams[2*lane][offset]
            detail.append((i, j, 8+lane, offset, tick, expected[i*N+j],
                           written, streams[28+lane][offset][1]))
    return result, detail


def archive_path():
    return ROOT/"run/compiler-ai/aihot"/CASE/datetime.now().strftime("int32-%Y%m%d-%H%M%S-%f")


def keep_outputs(source, work):
    dest = work/"run/out"
    dest.mkdir(parents=True, exist_ok=True)
    names = (["ah16_parameters.txt", "dsw_inst.log", "uctl_inst.log", "tpu_inst.log"]
             + [f"upu{i}_inst.log" for i in range(8)] + [f"dsw_di{i}.log" for i in range(32)]
             + [f"dsw_do{i}.log" for i in (48,49,52,55,58)])
    for name in names:
        shutil.copy2(source/name, dest/name)


def keep_images(source, work):
    dest = work/"run/in"
    dest.mkdir(parents=True)
    if (source / "prog.hex").is_file():
        shutil.copy2(source / "prog.hex", dest / "prog.hex")
    pattern = r"(?:udm_mb(?:[0-9]|1[01])|upu[0-4]_(?:cp|dp)_iram|(?:uctl|tpu|dsw)_iram)_init\.hex"
    for image in source.iterdir():
        if re.fullmatch(pattern, image.name):
            shutil.copy2(image, dest/image.name)


def save_sources(work):
    dest = work/"source"
    dest.mkdir()
    for file in (p for p in (HERE/f"{CASE}.c", HERE/f"{CASE}.v", Path(__file__)) if p.is_file()):
        shutil.copy2(file, dest/file.name)


def run_command(cmd, cwd, log):
    with log.open("w", encoding="utf-8") as f:
        subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=180)


def run_case(work, args, a, b):
    sys.path.insert(0, str(ROOT/"run/scripts"))
    import run_sim
    defines = args.define_hw if args.define_hw is not None else (
        ["WAVE_VCD_DISABLE"] if args.simulator == "verilator" else [])
    tag = run_sim.hw_artifact_tag(None, defines)
    if args.simulator == "verilator":
        model = run_sim.verilator_bin_path("upc", tag)
        need(model.is_file() and run_sim.native_sim_binary(model), f"所选 Verilator 模型不存在或架构不符 {model}")
        sim = [str(model)]
    else:
        model = run_sim.hw_vvp_path("upc", tag)
        need(model.is_file(), f"所选 Icarus 模型不存在 {model}")
        run_sim.check_vvp_host(model)
        sim = ["/usr/bin/vvp", str(model)]
    with tempfile.TemporaryDirectory(prefix="codex_ah16_",dir="/tmp") as temp:
        runtime = Path(temp)
        inp, out = runtime/"run/in", runtime/"run/out"
        inp.mkdir(parents=True)
        out.mkdir()
        for name in run_sim.HEX_NAMES:
            (inp/name).write_text("0\n"*run_sim.HEX_DEPTH, encoding="ascii")
        flags = []
        if args.distribution != "regular":
            flags = ["-DAIHOT_EXTERNAL_INPUTS"]
            for bank, words in enumerate(bank_images(a,b)):
                write_words(inp/f"udm_mb{bank}_init.hex", words)
        asm = ["/usr/bin/iverilog","-g2012","-I",str(ROOT),"-D"+DEFINE,*flags,
               "-s","UASM_run","-o",str(runtime/"uasm.vvp"),str(ROOT/"sw/design/uasm/UASM_run.v")]
        run_command(asm, runtime, work/"assemble-build.log")
        run_command(["/usr/bin/vvp",str(runtime/"uasm.vvp")], runtime, work/"assemble.log")
        keep_images(inp, work)
        run_command(sim, runtime, work/"simulation.log")
        keep_outputs(out, work)
    return {"entry":DEFINE, "simulator":args.simulator, "model":str(model),
            "model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(), "defines":defines}


def public_case(work):
    base = Path.cwd()
    need((base/"run/out/ah16_parameters.txt").is_file(), "当前目录缺少本次正式装配产物")
    log = Path(os.environ.get("PUT_CASE_LOG") or base/"run/out/run_sim.log").resolve()
    need(log.is_relative_to(base.resolve()), "公共模型日志不属于本次工作区")
    shutil.copy2(log, work/"simulation.log")
    keep_images(base/"run/in", work)
    keep_outputs(base/"run/out",work)
    binding = {"entry":DEFINE, "public_log":str(log)}
    # 公共 runner 的第4步保留了实际执行的二进制路径，独立复核时可与归档日志对照。
    console = (work/"simulation.log").read_text(encoding="utf-8")
    for line in console.partition("[4/5] run_sim")[2].splitlines():
        if not line.startswith("+ ") or not line.endswith((".vrl",".vvp")):
            continue
        command = line[2:]
        model_name = command.split("vvp ",1)[-1] if command.endswith(".vvp") else command
        model = (base/model_name).resolve()
        if model.is_file():
            binding.update(model=str(model),model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
            break
    return binding


def report(work, result, detail, show_perf, publish, replay):
    ok = result["pass"]
    if result.get("functional_pass"):
        summary = [f"{CASE}：INT32 8×8×16 GEMM", f"run            : {work}",
                   "=== integer C vs UPU ===", "bit_match     : 64", "bit_mismatch  : 0",
                   "extra_beats   : 0", "missing_beats : 0",
                   "writeback     : 64 个最终写对，64 个设备回读结果，8 个相邻保护字",
                   f"write source   : C{result['source_end']}, UDM next edge C{result['e2e_delay']}"]
        if show_perf:
            summary += ["=== PERFORMANCE (TPU / UPT0) ===", "dtype          : int32",
                        "alu count      : 6 + 1 TPU (4 Heavy + 1 Medm)", f"input num      : {MACS} MAC",
                        f"net throughput : {result['net_throughput']:.6g} cyc/MAC",
                        f"per-alu ii     : {result['alu_ii']:.6g} alu*cyc/MAC",
                        f"e2e delay      : {result['e2e_delay']} cycles",
                        f"e2e throughput : {result['e2e_throughput']:.8g} cyc/MAC",
                        f"matrix normalized : {result['matrix_normalized']:.6g}"]
    else:
        summary = [f"{CASE}：INT32 验收失败",f"run            : {work}",result["error"]]
    summary += ["=== SUMMARY ===", "RESULT        : " + ("PASS" if ok else "FAIL")]
    message = "\n".join(summary)+"\n"
    print(message,end="")
    if replay:
        return
    table = ["", "i\tj\tbank\toffset\twrite_DI_cycle\tinteger_C\tdevice_write\tdevice_readback"]
    for i,j,bank,offset,tick,expected,written,readback in detail:
        table.append(f"{i}\t{j}\t{bank}\t{offset}\t{tick}\t{expected:08x}\t{written:08x}\t{readback:08x}")
    if detail:
        message += "\n".join(table)+"\n"
        write_words(work/"integer_c.hex", (row[5] for row in detail))
    (work/"bitmatch.txt").write_text(message,encoding="utf-8")
    (work/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    if publish:
        # 同时运行的公共检查只原子替换最新摘要，完整结果始终留在各自的work。
        with tempfile.NamedTemporaryFile("w",dir=HERE,prefix=".ah16_",delete=False,encoding="utf-8") as f:
            f.write(message)
        os.replace(f.name,HERE/"bitmatch.txt")


def main():
    ap = argparse.ArgumentParser(description="AH16 单 UPT 整数 GEMM")
    ap.add_argument("root",nargs="?",type=Path,help="重放归档")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--run-dir",type=Path)
    ap.add_argument("--distribution",choices=("regular","random","last-k","overflow"),default="regular")
    ap.add_argument("--seed",type=int,default=20261202)
    ap.add_argument("--n",type=int,choices=(OUTPUTS,),default=OUTPUTS)
    ap.add_argument("-simulator","--simulator",choices=("verilator","iverilog"),default="verilator")
    ap.add_argument("-defineHW",dest="define_hw",action="append")
    ap.add_argument("--reference",choices=("standard","cmodel"),help="整数版本两种拼写均调用同一独立 C")
    ap.add_argument("--c-model-root",type=Path,help="保留旧命令行兼容，整数参考由用例 C 提供")
    ap.add_argument("--no-perf",action="store_true")
    args=ap.parse_args()
    if args.root and (args.run or args.run_dir):
        ap.error("重放位置只指定一次")
    replay = not args.run and bool(args.run_dir or args.root)
    public = not args.run and not replay
    work=(args.run_dir or args.root or archive_path()).resolve()
    if not replay:
        work.mkdir(parents=True,exist_ok=False)
    publish=public or (args.run and args.distribution=="regular")
    detail=[]
    try:
        if replay:
            info=json.loads((work/"inputs.json").read_text())
            need(info.get("architecture")==ARCH, "该运行属于原标量或其它架构，请按其归档身份重放")
            a,b=(read_words(work/f"{name}.hex") for name in ("A","B"))
        else:
            save_sources(work)
            a,b=fixture(args.distribution if args.run else "regular",args.seed)
            write_words(work/"A.hex",a); write_words(work/"B.hex",b)
            binding=run_case(work,args,a,b) if args.run else public_case(work)
            info={"architecture":ARCH,"distribution":args.distribution if args.run else "regular",
                  "seed":args.seed, "shape":[M,N,K], **binding}
            (work/"inputs.json").write_text(json.dumps(info,indent=2)+"\n")
        result,detail=evaluate(work,a,b,work/"source"/f"{CASE}.c")
        result["source_run"]=str(work)
    except (OSError, ValueError, subprocess.SubprocessError) as ex:
        result={"pass":False,"functional_pass":False,"error":str(ex),"source_run":str(work)}
    report(work,result,detail,not args.no_perf,publish,replay)
    return 0 if result["pass"] else 1


if __name__=="__main__":
    sys.exit(main())
