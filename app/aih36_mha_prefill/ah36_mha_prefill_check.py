"""File: ah36_mha_prefill_check.py

Description: 因果整数MHA Prefill的装配、独立C参考和目标软件模型检查。

Revision: r0p0 / 2026-10-28 / ym+gpt-6-astra：8-query TPU 实现与验证。
Revision: r0p1 / 2026-10-29 / ym+gpt-6-astra：单次装载整链、计数条件循环、ID/CALL两层复用及全部RAM对照。
Revision: r0p2 / 2026-10-29 / ym+gpt-6-astra：CNT2外层循环与Native根程序ID回跳复用，保留原逐拍数据操作。
Revision: r0p3 / 2026-11-02 / ym+gpt-6-astra：QK/max与三核ES/P按query/head行重叠，复用空闲G3及CP供址。
Revision: r0p4 / 2026-11-02 / ym+gpt-6-astra：QK只计算因果有效key，Native显式写屏蔽score零并重排行日历。
Revision: r0p5 / 2026-11-02 / ym+gpt-6-astra：V布局准备与ES/P接续，PV直读公开P，取消独立副本阶段。
Revision: r0p6 / 2026-11-02 / ym+gpt-6-astra：PV跳过因果全零块，按有效partial数量安排归约。
Revision: r0p7 / 2026-11-05 / ym+gpt-6-astra：完整检查统一打印性能与最终y逐位统计，新增只读存档重放。
Revision: r0p8 / 2026-11-06 / ym+gpt-6-astra：默认检查公共.vrl运行，保留原验收及未观测项；旧Icarus仅显式指定。
修订 2026-11-06 / ym+gpt-6-astra：公共regression按y/KV及写回协议判定，内部观测保留调试；公共性能以时钟0到末y写请求统计。
修订 2026-11-11 / ym+gpt-6-astra：开发阶段显式保存原始输入；正式装配只加载交付文件。
修订 2026-11-12：新增--cmodel-only，核对四核FP32重构的混合模型；历史整数入口保留。
复用 Decode 的 UASM 构造与只读观察器；不修改模型或 Decode 源码。
"""

from __future__ import annotations
import prog_hex

# ============================================================================
# 1. 环境与公共构造器
# ============================================================================

import atexit
import argparse
import ctypes
import math
import struct
import importlib.util
import json
import os
import random
import re
import shutil
import shlex
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_decode_py = None
for _folder in ("aih33_mha_decode", "ah33_mha_decode"):
    _candidate = HERE.parent / _folder / "ah33_mha_decode_check.py"
    if _candidate.is_file():
        _decode_py = _candidate
        break
if _decode_py is None:
    raise FileNotFoundError("ah33_mha_decode_check.py")
spec = importlib.util.spec_from_file_location("ah33_build", _decode_py)
decode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decode)
HP, NP, dop = decode.HP, decode.NP, decode.dop
write, execute = decode.write, decode.execute
sha = decode.sha
MASK = 0xFFFFFFFF
MODEL = ROOT / "run/compiler-ai/aihot/ah31_mha_decode/model-upu7-load-45811735/upc_upu7_load.vvp"


# ============================================================================
# 2. 数据布局、输入与独立C参考
# ============================================================================


def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def bank_col(j, rot=0):
    return 8 + 4 * ((j // 8) % 2) + ((j + rot) % 4)


def location(name, *indices):
    if name in ("x", "attn_out"):
        m, i = indices
        return i % 4, (64 if name == "attn_out" else 0) + 8 * (i // 4) + m
    if name in ("wq", "wk", "wv", "wo"):
        i, j = indices
        p = ("wq", "wk", "wv", "wo").index(name)
        return 4 + i % 4, 256 * p + 64 * (j // 8) + 8 * (i // 4) + j % 8
    if name in ("q", "y"):
        m, j = indices
        return bank_col(j), (320 if name == "y" else 0) + 4 * m + 2 * (j // 16) + (j % 8) // 4
    if name in ("k_cache", "v_cache"):
        h, n, d = indices
        return (
            bank_col(16 * h + d, 1 if name == "k_cache" else 2),
            (32 if name == "k_cache" else 160) + 64 * h + 2 * n + (d % 8) // 4,
        )
    if name in ("scaled_score", "score_work", "normalized_score"):
        m, h, n = indices
        i = 8 * (2 * m + h) + n
        return (
            (8 + i % 4, 416 + i // 4)
            if name == "normalized_score"
            else (0, (192 if name == "scaled_score" else 320) + i)
        )
    if name in ("max_score", "sum"):
        m, h = indices
        return 0, (448 if name == "max_score" else 464) + 2 * m + h
    raise ValueError(name)


def qk_row_calendar(rows=16):
    """有效dot按16拍推进；屏蔽位置只发布零，不发起Q/K读或MAC。"""
    calendar, start = [], 50
    for row in range(rows):
        length = row // 2 + 1
        score_ops = [52 + 16 * n for n in range(length)]
        last_valid = score_ops[-1]
        score_ops += [last_valid + 2 * n for n in range(1, 9 - length)]
        last = score_ops[-1]
        period = last + 36
        calendar.append(
            {
                "row": row, "start": start, "length": length, "count": 16 * length,
                "score_ops": score_ops, "max_setup": last + 6,
                "max_op": last + 12, "period": period,
            }
        )
        start += period
    return calendar


@lru_cache(maxsize=1)
def attention_schedule():
    """固定布局的行日历；服务相位绑定本例既有模型，不含业务数值。"""
    reads, writes = {}, {}

    def add(calendar, at, bank):
        calendar.setdefault(at, set()).add(bank)

    # QK地址表返回后再读Q/K；Native在既有相位写score/max。
    qk_rows = qk_row_calendar()
    qk_starts = [r["start"] for r in qk_rows]
    for frame in qk_rows:
        row, start = frame["row"], frame["start"]
        m, h = divmod(row, 2)
        for i in range(frame["count"]):
            n, d = divmod(i, 16)
            for bank in (
                location("q", m, 16 * h + d)[0],
                location("k_cache", h, n, d)[0],
            ):
                add(reads, start + 55 + i, bank)
        for at in frame["score_ops"]:
            add(writes, start + at + 52, 0)
        add(writes, start + frame["max_op"] + 52, 0)

    rows, requests = [], []
    available = [0, 0, 0]
    for row in range(16):
        batch, e = divmod(row, 4)
        candidates = []
        for worker in range(3):
            frame = qk_rows[row]
            base = max(frame["start"] + frame["period"], available[worker])
            base += base % 2
            rr, ww, req = set(), set(), []

            def free(new_reads, new_writes):
                return not any(
                    bank in reads.get(at, set())
                    or bank in writes.get(at, set())
                    or (at, bank) in rr
                    or (at, bank) in ww
                    for at, bank in new_reads + new_writes
                ) and not set(new_reads) & set(new_writes)

            def request(first, table, output_bank=None):
                at = first
                for _ in range(512):
                    if worker < 2 and any(at == start - 7 for start in qk_starts):
                        at += 2
                        continue
                    configs = None
                    # 起点常量与公共run段留开已有空槽，便于CALL复用配置段。
                    for start_lead, run_lead in ((16, 9), (14, 9), (16, 11), (14, 11), (12, 9)):
                        pair = (at - start_lead, at - run_lead)
                        if worker < 2 and any(
                            t in (start - 8, start - 7, start - 6)
                            for t in pair
                            for start in qk_starts
                        ):
                            continue
                        configs = pair
                        break
                    new_reads = [(at + 53, 0), (at + 54, 0)]
                    new_writes = [] if output_bank is None else [(at + 68, output_bank)]
                    if configs and free(new_reads, new_writes):
                        rr.update(new_reads)
                        ww.update(new_writes)
                        req.append(
                            {"at": at, "worker": worker, "table": (0, table), "configs": configs}
                        )
                        return at
                    at += 2
                raise AssertionError(("attention request", row, worker, first))

            maximum = request(base + 3 + 2 * e, 756 + 68 * e + batch)
            base = maximum - 3 - 2 * e
            es = []
            for n in range(8):
                first = base + 47 + 2 * e if not es else es[-1] + 22
                es.append(request(first, 692 + 68 * e + 8 * batch + n, 0))
            esend = es[-1] + 27 - 2 * e
            while True:
                sum_slot = next(
                    (slot for slot in (5, 7) if free([], [(esend + slot + 52, 0)])), None
                )
                if sum_slot is not None:
                    ww.add((esend + sum_slot + 52, 0))
                    break
                esend += 2
            pp = []
            for n in range(8):
                first = esend + 53 + 2 * e if not pp else pp[-1] + 22
                pp.append(request(first, 724 + 68 * e + 8 * batch + n, 8 + n % 4))
            end = pp[-1] + 51 - 2 * e
            row_plan = {
                "row": row, "worker": worker, "base": base, "es": es,
                "esend": esend, "P": pp, "sum_slot": sum_slot, "end": end,
            }
            candidates.append((end, worker, row_plan, req, rr, ww))
        assert candidates, ("no attention row schedule", row)
        # 同时完成时优先用没有QK供数职责的Heavy3，减少Heavy1的CP压力。
        end, worker, row_plan, req, rr, ww = min(candidates, key=lambda q: (q[0], -q[1]))
        available[worker] = end
        rows.append(row_plan)
        for at, bank in rr:
            add(reads, at, bank)
        for at, bank in ww:
            add(writes, at, bank)
        requests.extend(req)
    return {
        "rows": rows,
        "requests": sorted(requests, key=lambda q: q["at"]),
        "end": max(qk_rows[-1]["start"] + qk_rows[-1]["period"], *available),
    }


@lru_cache(maxsize=1)
def v_copy_schedule():
    """按已释放的核提前准备V；只移动原四字复制段，不改变段内操作。"""
    plan = attention_schedule()
    frames = qk_row_calendar()
    qk_end = frames[-1]["start"] + frames[-1]["period"]
    reads, writes = set(), set()
    for request in plan["requests"]:
        reads.update((request["at"] + delay, 0) for delay in (53, 54))
    for row in plan["rows"]:
        writes.update((at + 68, 0) for at in row["es"])
        writes.add((row["esend"] + row["sum_slot"] + 52, 0))
        writes.update((at + 68, 8 + n % 4) for n, at in enumerate(row["P"]))
    available = [qk_end] + [
        max(r["end"] for r in plan["rows"] if r["worker"] == worker)
        for worker in range(3)
    ]
    jobs = []
    for lane in range(4):
        candidates = []
        for worker in range(4):
            base, groups, rr, ww = available[worker], [], set(), set()
            for group in range(16):
                h, rem = divmod(group, 8)
                n, d0 = 4 * (rem // 4) + lane, 4 * (rem % 4)
                at = base + 20 + lane if not groups else groups[-1] + 18
                for _ in range(512):
                    new_reads = [
                        (at + 57 + 4 * d, location("v_cache", h, n, d0 + d)[0])
                        for d in range(4)
                    ]
                    new_writes = [(at + 65 + 4 * d, lane) for d in range(4)]
                    if not any(
                        p in reads or p in writes or p in rr or p in ww
                        for p in new_reads + new_writes
                    ):
                        rr.update(new_reads)
                        ww.update(new_writes)
                        groups.append(at)
                        break
                    at += 1
                else:
                    raise AssertionError(("V copy group", lane, worker, group))
            end = groups[-1] + 46
            candidates.append((end, worker, base, groups, rr, ww))
        end, worker, base, groups, rr, ww = min(candidates)
        available[worker] = end
        jobs.append({"lane": lane, "worker": worker, "base": base, "groups": groups, "end": end})
        reads.update(rr)
        writes.update(ww)
    return {"jobs": jobs, "end": max(plan["end"], *(j["end"] for j in jobs))}


def fixture(scenario):
    rng = random.Random(20261028)
    banks = [[(0x91370000 + 2048 * b + a) & MASK for a in range(1024)] for b in range(16)]
    x = [[1 + (3 * m + i) % 7 for i in range(32)] for m in range(8)]
    matrices = [
        [[1 + (7 * p + 3 * i + 5 * j) % 11 for j in range(32)] for i in range(32)] for p in range(4)
    ]
    if scenario == "random":
        x = [[rng.randrange(4) for _ in range(32)] for _ in range(8)]
        matrices = [[[rng.randrange(4) for _ in range(32)] for _ in range(32)] for _ in range(4)]
    elif scenario in ("ties", "all_equal", "unsigned_wrap", "signed_v", "qk_wrap"):
        pattern = [1, 3, 2, 3, 1, 3, 2, 3] if scenario == "ties" else [1] * 8
        x = [[pattern[m] if i == 0 else 0 for i in range(32)] for m in range(8)]
        matrices = [[[0] * 32 for _ in range(32)] for _ in range(4)]
        for j in range(32):
            matrices[0][0][j] = 1
            matrices[1][0][j] = 4
            matrices[2][0][j] = j + 1
            matrices[3][j][j] = 1
        if scenario == "unsigned_wrap":
            x = [[MASK if i == 0 else 0 for i in range(32)] for _ in range(8)]
            for p in range(3):
                matrices[p][0] = [(-v) & MASK for v in matrices[p][0]]
        if scenario == "signed_v":
            matrices[2][0] = [(-v) & MASK if j % 2 else v for j, v in enumerate(matrices[2][0])]
        if scenario == "qk_wrap":
            matrices[0][0] = [0x7FFFFFFF] * 32
            matrices[1][0] = [0x7FFFFFFE] * 32
    elif scenario == "zero":
        x = [[0] * 32 for _ in range(8)]
    elif scenario != "regular":
        raise ValueError(scenario)
    for m in range(8):
        for i in range(32):
            b, a = location("x", m, i)
            banks[b][a] = x[m][i]
    for p, name in enumerate(("wq", "wk", "wv", "wo")):
        for i in range(32):
            for j in range(32):
                b, a = location(name, i, j)
                banks[b][a] = matrices[p][i][j]
    for i in range(8):
        banks[0][480 + i] = 0
    # 只存布局地址，不包含输入相关的中间值。mode10 返回后经 DSW 作第二级 MRA。
    for m in range(8):
        for j in range(32):
            b, a = location("q", m, j)
            banks[1][512 + 32 * m + j] = (1 << (10 + b)) + a
            if m >= 6:
                banks[2][960 + 32 * (m - 6) + j] = (1 << (10 + b)) + a
    for b in range(8, 16):
        banks[b][1023] = 0
    for row in range(16):
        m, h = divmod(row, 2)
        tb, ta = k_descriptor(row)
        for n in range(8):
            for d in range(16):
                b, a = location("k_cache", h, n, d)
                banks[tb][ta + 16 * n + d] = (1 << (10 + b)) + (a if n <= m else 1023)
    banks[0][488] = MASK
    for e in range(4):
        for batch in range(4):
            m, h = divmod(4 * batch + e, 2)
            for n in range(8):
                banks[0][692 + 68 * e + 8 * batch + n] = (1 << 10) + (
                    192 + 16 * m + 8 * h + n if n <= m else 488
                )
                banks[0][724 + 68 * e + 8 * batch + n] = (1 << 10) + 320 + 16 * m + 8 * h + n
            banks[0][756 + 68 * e + batch] = (1 << 10) + 448 + 2 * m + h
    for output, panels, start in (("qkv", 12, 512), ("wo", 4, 642)):
        for panel in range(panels + 1):
            previous = panel - 1
            stride = 4 if output == "wo" or previous < 4 else 2
            words = []
            for lane in range(4):
                raw = (1 << (18 + 4 * (panel % 2) + lane)) + 504
                public = 0
                if panel:
                    j = 8 * (previous % 4) + lane
                    name = "y" if output == "wo" else ("q", "k_cache", "v_cache")[previous // 4]
                    b, a = (
                        location(name, 0, j)
                        if name in ("q", "y")
                        else location(name, j // 16, 0, j % 16)
                    )
                    public = (1 << (10 + b)) + a - stride
                words.extend((raw, public))
            words.extend((stride, 8 * stride - 1))
            banks[0][start + 10 * panel : start + 10 * panel + 10] = words
    return banks


def k_descriptor(row):
    if row < 6:
        return 2, 192 + 128 * row
    if row < 12:
        return 3, 192 + 128 * (row - 6)
    return (1, 192 + 128 * (row - 12)) if row < 14 else (1, 768 + 128 * (row - 14))


SHAPES = {
    "x": (8, 32),
    "wq": (32, 32),
    "wk": (32, 32),
    "wv": (32, 32),
    "wo": (32, 32),
    "k_cache": (2, 32, 16),
    "v_cache": (2, 32, 16),
    "q": (8, 32),
    "scaled_score": (8, 2, 8),
    "max_score": (8, 2),
    "score_work": (8, 2, 8),
    "sum": (8, 2),
    "normalized_score": (8, 2, 8),
    "attn_out": (8, 32),
    "y": (8, 32),
}


def coordinates(shape):
    import itertools

    return itertools.product(*(range(n) for n in shape))


def signed(v):
    return v - (1 << 32) if v & (1 << 31) else v


def cref(folder, banks):
    vals = {
        name: [banks[b][a] for b, a in (location(name, *index) for index in coordinates(shape))]
        for name, shape in SHAPES.items()
    }
    # 独立原始 C 保持不变；UBSan 拒绝超出当前 signed 合同的测试输入。
    lib = folder / "reference.so"
    execute(
        [
            "gcc",
            "-std=c11",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            HERE / "ah36_mha_prefill.c",
            "-o",
            lib,
        ],
        folder,
        folder / "reference_build.log",
    )
    bufs = {n: (ctypes.c_uint32 * len(v))(*v) for n, v in vals.items()}
    f = ctypes.CDLL(str(lib)).mha_prefill
    f.argtypes = [ctypes.c_void_p] * len(bufs)
    f.restype = None
    f(*(ctypes.cast(bufs[n], ctypes.c_void_p) for n in SHAPES))
    ref = {n: list(bufs[n]) for n in SHAPES}
    write(folder / "reference.json", json.dumps(ref, indent=2) + "\n")
    return ref


# ============================================================================
# 3. TPU生产、后台归约及投影日历
# ============================================================================


def stream_reader(base, first, count):
    p = HP()
    for r, v in ((11, base - 1), (9, 1), (10, 0)):
        p.reg(r, v)
    p.pad(first)
    # CP 停止字的采用会截断末次 TX；多保留一拍，然后以实际请求数检查。
    for _ in range(count + 1):
        p.issue(dop(tx0=4, g3=(3, 5, 5)))
    return p.stop()


def routes_program(routes):
    p = NP("dsw")
    for i, v in enumerate(decode.route_words(routes)):
        p.emit("dsw_medm_reg", 0, 16 + i, f"32'h{v:08x}")
    p.emit("dsw_medm_opr", 0, 0, 1, 0, 0, 63, 63, *([7] * 12))
    return p


def build_probe():
    # 两槽各八个不同输入，直接检查所有实际输出运输项，禁止按值去重。
    heavy = [
        decode.parked(),
        stream_reader(0x0C003C00, 40, 16),
        decode.parked(),
        stream_reader(0x0C03C000, 20, 8),
    ]
    native = []
    for lane in range(4):
        p = NP(f"drain{lane}")
        p.boot()
        p.reg(13, 0x0E)
        p.ins(wr2=0, halt=True)
        native.append(p)
    tpu = NP("tpu")
    tpu.boot()
    tpu.reg(16, 0xBF80)
    tpu.pad(25)
    for slot in range(2):
        for j in range(4):
            tpu.reg(16, 0xFFB0 + 4 * slot + j)
    tpu.reg(16, 0xFF80)
    tpu.pad(43)
    tpu.reg(16, 0xFFC0)
    for _ in range(10):
        tpu.reg(16, 0xFF90)
    for _ in range(16):
        tpu.reg(16, 0xBF90)
    tpu.reg(16, 0xBF80)
    tpu.ins(halt=True)
    routes = [("upu1.tx0", "udm.p0.mra"), ("upu3.tx0", "udm.p4.mra")]
    for lane in range(4):
        routes += [
            (f"udm.p{lane}.mrd", f"tpu.ia{lane}"),
            (f"udm.p{4+lane}.mrd", f"tpu.ib{lane}"),
            (f"tpu.oc{lane}", f"upu{4+lane}.rx0"),
        ]
    return decode.render(
        heavy, native, tpu, routes_program(routes), decode.control(180), "prefill-tpu-probe"
    )


def counter_reader(is_a, frames=8, first=50):
    p = HP()
    common = dict(hi=(5, 3, 2, 3), g0=(0, 5, 4), g1=(0, 5, 3))
    p.dp[0] = dop(**common)
    p.reg(3, 7 if is_a else 0xFFFF)
    p.reg(0, 0x0C003C00 if is_a else 0x0C03C000)
    events = {}
    tx_slots = set()
    for k in range(frames):
        start = first + 24 * k + (8 if is_a else 0)
        for t, reg, value in (
            (start - 8, "START", 0 if is_a else 8 * k),
            (start - 7, "ENDXX", 15 if is_a else 8 * k + 7),
            (start - 6, "MISCX", 0x169),
        ):
            dp = (
                p.data(f"dpi_reg(32'h1,32'h{0x0c003c00+8*k:08x});")
                if is_a and reg == "ENDXX"
                else 0
            )
            events[t] = ("cpreg", reg, value, dp)
        for t in range(start + 1, start + 1 + (16 if is_a else 8)):
            tx_slots.add(t)
    last = first + frames * 24 + 8
    for t in range(len(p.cp), last):
        event = events.get(t)
        if event and event[0] == "reg":
            p.reg(*event[1:])
        elif event and event[0] == "cpreg":
            dp = p.data(dop(tx0=1, **common)) if t in tx_slots else event[3]
            p.cp.append(f"cpi_reg(`RADR_CNT1_{event[1]},{event[2]},{dp});")
        else:
            p.issue(dop(tx0=1 if t in tx_slots else 0, **common))
    return p.stop()


def add_reducer(heavy, native, routes, first=300, period=12):
    p = HP()
    p.reg(0, 0x0C3C0200)
    p.reg(3, 0xFFFF)
    heavy[0] = p
    for lane, p in enumerate(heavy):
        if lane:
            p.cp.pop()  # 生产地址流已停止；接上同次调用的后台归约。
        p.reg(11, 0)
        p.reg(10, 0)
        common = (
            dict(g3=(3, 3, 5), hi=(5, 3, 2, 1), g0=(0, 5, 4), g1=(0, 5, 3))
            if lane == 0
            else dict(g3=(3, 3, 5), hi=(3, 3, 3, 1))
        )
        cp_events = {}
        tx_slots = set()
        for a in range(16):
            start = first + period * a
            if lane == 0:
                for t, reg, v in (
                    (start - 8, "START", 8 * a),
                    (start - 7, "ENDXX", 8 * a + 7),
                    (start - 6, "MISCX", 0x169),
                ):
                    cp_events[t] = (reg, v)
                tx_slots.update(range(start + 1, start + 9))
        for t in range(len(p.cp), first + period * 16 + 32):
            kw = dict(common)
            kw["tx0"] = int(t in tx_slots)
            if any(t == first + period * a + 17 for a in range(16)):
                kw["g3"] = (0, 0, 5)
                kw["hi"] = (kw["hi"][0], 7, kw["hi"][2], 1)
            if any(t == first + period * a + 18 for a in range(16)):
                kw["g3"] = (0, 3, 5)
            if any(t == first + period * a + 20 for a in range(16)):
                kw["tx1"] = 7
            dp = p.data(dop(**kw))
            if t in cp_events:
                reg, v = cp_events[t]
                p.cp.append(f"cpi_reg(`RADR_CNT1_{reg},{v},{dp});")
            else:
                p.cp.append(decode.cstep(dp))
        p.stop()
    for p in native:
        p.rows.pop()
        p.reg(13, 0x0E)
        p.ins(wr2=0, halt=True)
    routes.append(("upu0.tx0", "udm.p5.mra"))
    for lane in range(4):
        routes += [(f"udm.p{8+lane}.mrd", f"upu{lane}.rx0"), (f"upu{lane}.tx1", f"upu{4+lane}.rx0")]


def build_partial(frames=8, reduce=False):
    first = 50
    heavy = [
        decode.parked(),
        counter_reader(True, frames, first),
        decode.parked(),
        counter_reader(False, frames, first),
    ]
    native = []
    for lane in range(4):
        p = NP(f"raw{lane}")
        p.boot()
        p.reg(6, 8)
        p.reg(13, 0xE65)
        p.ins(wr5=1)
        p.ins()
        for k in range(frames):
            start = first + 24 * k + 15
            p.pad(start - 6)
            p.reg(5, (1 << (18 + lane)) + 512 + k - 8)
            p.ins(wr2=0)
            p.ins()
            p.pad(start)
            for _ in range(16):
                p.ins(alu0=0, wr0=0, rd0=0, rd1=1)
            p.ins()
        p.ins(halt=True)
        native.append(p)
    tpu = NP("tpu")
    tpu.boot()
    tpu.reg(16, 0xBFC0)
    tpu.reg(16, 0xBF80)
    for k in range(frames):
        start = first + 24 * k
        tpu.pad(start + 5)
        for j in range(8):
            tpu.reg(16, (0xBFB0 if j == 0 else 0xFFB0) + j)
        for _ in range(9):
            tpu.reg(16, 0xFF90)
        tpu.reg(16, 0xBF90)
    tpu.pad(first + 24 * frames + 18)
    tpu.reg(16, 0xBF80)
    tpu.ins(halt=True)
    routes = [("upu1.tx0", "udm.p0.mra"), ("upu3.tx0", "udm.p4.mra")]
    for lane in range(4):
        routes += [
            (f"udm.p{lane}.mrd", f"tpu.ia{lane}"),
            (f"udm.p{4+lane}.mrd", f"tpu.ib{lane}"),
            (f"tpu.oc{lane}", f"udm.p{8+lane}.mwd"),
            (f"upu{4+lane}.tx0", f"udm.p{8+lane}.mwa"),
        ]
    if reduce:
        add_reducer(heavy, native, routes)
    return decode.render(
        heavy,
        native,
        tpu,
        routes_program(routes),
        decode.control(570 if reduce else first + 24 * frames + 60),
        "prefill-panel" if reduce else "prefill-partial",
    )


def check_partial(folder, tr, banks, reduce=False):
    ports = {p: [(r[0], r[2]) for r in tr["D"] if r[1] == p and r[3] == 1] for p in range(74)}
    expected = []
    for k in range(8):
        for t in range(2):
            for m in range(8):
                for lane in range(4):
                    v = (
                        sum(
                            banks[r][8 * k + m] * banks[4 + r][8 * k + 4 * t + lane]
                            for r in range(4)
                        )
                        & MASK
                    )
                    expected.append((8 + lane, 512 + 8 * (8 * t + m) + k, v))
    actual = [(r[1], r[2], r[3]) for r in tr["W"]]
    aa = [r[0] for r in tr["T"] if r[1] == 1]
    bb = [(r[0], r[6], r[7]) for r in tr["T"] if r[2] == 1]
    diff = next(((i, a, b) for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
    report = {
        "result": "PASS" if actual == expected and len(aa) == 128 and len(bb) == 64 else "FAIL",
        "A": aa,
        "B": bb,
        "actual_count": len(actual),
        "expected_count": len(expected),
        "first_difference": diff,
        "A_requests": ports[26],
        "B_requests": ports[38],
        "raw_address": ports[48],
        "raw_data": ports[49],
        "known": tr["END"][-1][1] == 0,
        "hardware_verified": False,
    }
    if reduce:
        ref = cref(folder, banks)
        report["reduced_expected"] = [
            [ref["q"][32 * m + 4 * t + l] for t in range(2) for m in range(8)] for l in range(4)
        ]
        report["reduced_actual"] = [[v for _, v in ports[8 + 2 * l]] for l in range(4)]
        report["reduced_cycles"] = [[t for t, _ in ports[8 + 2 * l]] for l in range(4)]
        if report["reduced_actual"] != report["reduced_expected"]:
            report["result"] = "FAIL"
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("A_requests", "B_requests", "raw_address", "raw_data")
            }
        ),
        flush=True,
    )
    return int(report["result"] != "PASS")


def build_projection(panels=2, period=208, output="qkv", return_parts=False):
    """当前 panel 生产与上一 panel 归约共存；公开写与 raw 写分属两组 bank。"""
    first = 50
    starts = [first + period * j for j in range(panels)]
    descriptor_starts = starts + [first + period * panels]
    reductions = [s + 198 for s in starts]
    end = reductions[-1] + 16 * 12 + 32
    heavy = []
    for u in range(4):
        p = HP()
        common = dict(g3=(3, 3, 5), hi=(5, 3, 2, 1), g0=(0, 5, 4), g1=(0, 5, 3))
        p.dp[0] = dop(**common)
        for reg, val in (
            (11, 0),
            (10, 0),
            (3, 0xFFFF),
            (
                0,
                (
                    (0x0C003C40 if output == "wo" else 0x0C003C00)
                    if u == 1
                    else (
                        0x0C03C000
                        if u == 3
                        else (1 << 10) + (642 if output == "wo" else 512) if u == 2 else 0x0C3C0200
                    )
                ),
            ),
        ):
            p.reg(reg, val)
        configs, loads, tx = {}, {}, set()
        if u in (1, 3):
            for panel, start in enumerate(starts):
                for k in range(8):
                    t = start + 24 * k + (8 if u == 1 else 0)
                    for at, reg, v in (
                        (t - 8, "START", 8 * k),
                        (t - 7, "ENDXX", 8 * k + 7),
                        (t - 6, "MISCX", 0x16D if u == 1 else 0x169),
                    ):
                        configs[at] = (reg, v)
                    if u == 3 and k == 0:
                        loads[t - 7] = (0, 0x0C03C000 + (768 if output == "wo" else 0) + 64 * panel)
                    tx.update(range(t + 1, t + 1 + (16 if u == 1 else 8)))
        elif u == 0:
            for panel, start in enumerate(reductions):
                loads[start - 8] = (0, 0x0C000200 + ((0x0F00 << (4 * (panel % 2))) << 10))
                for a in range(16):
                    t = start + 12 * a
                    for at, reg, v in (
                        (t - 8, "START", 8 * a),
                        (t - 7, "ENDXX", 8 * a + 7),
                        (t - 6, "MISCX", 0x169),
                    ):
                        configs[at] = (reg, v)
                    tx.update(range(t + 1, t + 9))
        elif u == 2:
            for panel, start in enumerate(descriptor_starts):
                t = start - 16
                for at, reg, value in (
                    (t - 8, "START", 10 * panel),
                    (t - 7, "ENDXX", 10 * panel + 9),
                    (t - 6, "MISCX", 0x169),
                ):
                    configs[at] = (reg, value)
                tx.update(range(t + 1, t + 11))
        captures = {s + 12 * a + 17 for s in reductions for a in range(16)}
        clears = {t + 1 for t in captures}
        publishes = {t + 4 for t in captures}
        for t in range(len(p.cp), end):
            kw = dict(common, tx0=int(t in tx), tx1=7 if t in publishes else 0)
            if t in captures:
                kw["g3"] = (0, 0, 5)
                kw["hi"] = (kw["hi"][0], 7, kw["hi"][2], 1)
            elif t in clears:
                kw["g3"] = (0, 3, 5)
            dp = p.data(dop(**kw))
            if t in loads:
                assert not (t in captures or t in clears or t in publishes), (
                    u,
                    t,
                    "REG conflicts with reduction boundary",
                )
                r, v = loads[t]
                dp = p.data(f"dpi_reg(32'h{1<<r:x},32'h{v:08x});")
            if t in configs:
                r, v = configs[t]
                p.cp.append(f"cpi_reg(`RADR_CNT1_{r},{v},{dp});")
            else:
                p.cp.append(decode.cstep(dp))
        p.stop()
        heavy.append(p)
    native = []
    for lane in range(4):
        calendar = decode.NativeCalendar(f"address{lane}")
        calendar.reg(2, 6, 8)
        calendar.reg(3, 13, 0xFE65)
        calendar.ins(4, wr5=1)
        calendar.reg(6, 9, 127)
        calendar.reg(7, 13, 0xFE95)
        calendar.ins(8, wr5=4)
        calendar.reg(10, 13, 0xFEF5)
        for start in descriptor_starts:
            for index in range(10):
                target = (
                    0
                    if index == 2 * lane
                    else 2 if index == 2 * lane + 1 else 3 if index == 8 else 5 if index == 9 else 6
                )
                calendar.ins(start - 8 + index, wr5=target)
        raw_slots = set()
        for panel, start in enumerate(starts):
            for k in range(8):
                t = start + 24 * k + 15
                for at in range(t, t + 16):
                    calendar.ins(at, alu0=0, wr0=0, rd0=0, rd1=1)
                    raw_slots.add(at)
                if k < 7:
                    calendar.reg(t + 17, 13, 0xF0F5)
                    calendar.ins(t + 18, alu0=1, wr0=0, rd0=0, rd1=4)
                    calendar.reg(t + 20, 13, 0xFEF5)
        for panel, start in enumerate(reductions):
            for a in range(16):
                t = start + 12 * a + 22
                m, col = a % 8, 8 * (panel % 4) + 4 * (a // 8) + lane
                name = "y" if output == "wo" else ("q", "k_cache", "v_cache")[panel // 4]
                b, offset = (
                    location(name, m, col)
                    if name in ("q", "y")
                    else location(name, col // 16, m, col % 16)
                )
                # 配置窗口可继承已经处于稳定期的 raw ADD；切换点不复用 REG。
                calendar.ins(t, alu1=0, wr3=2, rd3=2, rd4=3)
                if a == 7:
                    calendar.events.pop(t + 2, None)
                    calendar.reg(t + 2, 13, 0x0EF5)
                    calendar.ins(t + 3, alu1=1, wr3=2, rd3=2, rd4=5)
                    calendar.events.pop(t + 5, None)
                    calendar.reg(t + 5, 13, 0xFEF5)
        native.append(calendar.program(end))
    tpu = NP("tpu")
    tpu.boot()
    tpu.reg(16, 0xBFC0)
    tpu.reg(16, 0xBF80)
    for start in starts:
        for k in range(8):
            t = start + 24 * k
            tpu.pad(t + 5)
            for j in range(8):
                tpu.reg(16, (0xBFB0 if j == 0 else 0xFFB0) + j)
            for _ in range(9):
                tpu.reg(16, 0xFF90)
            tpu.reg(16, 0xBF90)
    tpu.pad(starts[-1] + 192 + 18)
    tpu.reg(16, 0xBF80)
    tpu.ins(halt=True)
    base_routes = [
        ("upu1.tx0", "udm.p0.mra"),
        ("upu3.tx0", "udm.p4.mra"),
        ("upu0.tx0", "udm.p5.mra"),
        ("upu2.tx0", "udm.p1.mra"),
    ]
    for lane in range(4):
        base_routes += [
            (f"udm.p{lane}.mrd", f"tpu.ia{lane}"),
            (f"udm.p{4+lane}.mrd", f"tpu.ib{lane}"),
            (f"tpu.oc{lane}", f"udm.p{8+lane}.mwd"),
            (f"upu{4+lane}.tx0", f"udm.p{8+lane}.mwa"),
            (f"upu{lane}.tx1", f"udm.p{12+lane}.mwd"),
            (f"upu{4+lane}.tx1", f"udm.p{12+lane}.mwa"),
        ]
    ds = decode.NativeTimeline("dsw")
    previous = [0] * 14
    route_events = []
    changes = [(0, "buffer", 0)]
    changes += [
        (start + 49, "buffer", panel % 2) for panel, start in enumerate(reductions) if panel
    ]
    changes += [(start + 35, "meta", True) for start in descriptor_starts]
    changes += [(start + 49, "meta", False) for start in descriptor_starts]
    buffer, meta = 0, False
    for when, change, value in sorted(changes):
        if change == "buffer":
            buffer = value
        else:
            meta = value
        ds.at(when)
        routes = [r for r in base_routes if not (meta and r[1] == "tpu.ia1")]
        routes += [(f"udm.p{8+4*buffer+l}.mrd", f"upu{l}.rx0") for l in range(4)]
        if meta:
            routes += [("udm.p1.mrd", f"upu{4+l}.rx1") for l in range(4)]
        route_events.append((when, routes))
        words = decode.route_words(routes)
        for i, v in enumerate(words):
            if v != previous[i]:
                ds.p.emit("dsw_medm_reg", 0, 16 + i, f"32'h{v:08x}")
                ds.time += 1
        previous = words
    ds.p.ins(halt=True)
    if return_parts:
        return {
            "heavy": heavy,
            "native": native,
            "tpu": tpu,
            "routes": route_events,
            "end": end,
            "kind": output,
            "panels": panels,
            "starts": starts,
            "reductions": reductions,
        }
    heavy = [compact_heavy(p) for p in heavy]
    native = [compact_native(p) for p in native]
    tpu = compact_native(tpu)
    source, budget = decode.render(
        heavy, native, tpu, ds.p, decode.control(end + 50), "prefill-projection"
    )
    budget.update(
        {
            "panels": panels,
            "panel_period": period,
            "production_start": starts,
            "reduction_start": reductions,
            "output": output,
        }
    )
    return source, budget


def check_projection(folder, tr, banks, budget):
    ref = cref(folder, banks)
    panels = budget["panels"]
    raw_expected, public_expected = [], []
    for panel in range(panels):
        p, s = divmod(panel, 4)
        is_wo = budget.get("output") == "wo"
        wname, outname = (
            ("wo", "y") if is_wo else (("wq", "wk", "wv")[p], ("q", "k_cache", "v_cache")[p])
        )
        for k in range(8):
            for t in range(2):
                for m in range(8):
                    for lane in range(4):
                        j = 8 * s + 4 * t + lane
                        v = (
                            sum(
                                ref["attn_out" if is_wo else "x"][32 * m + 4 * k + r]
                                * ref[wname][32 * (4 * k + r) + j]
                                for r in range(4)
                            )
                            & MASK
                        )
                        raw_expected.append(
                            (8 + 4 * (panel % 2) + lane, 512 + 8 * (8 * t + m) + k, v)
                        )
        for a in range(16):
            for lane in range(4):
                m, j = a % 8, 8 * s + 4 * (a // 8) + lane
                index = (m, j) if p == 0 or is_wo else (j // 16, m, j % 16)
                b, at = location(outname, *index)
                v = ref[outname][
                    32 * m + j if p == 0 or is_wo else 512 * (j // 16) + 16 * m + j % 16
                ]
                public_expected.append((b, at, v))
    raw = [(r[1], r[2], r[3]) for r in tr["W"] if r[2] is not None and 512 <= r[2] < 640]
    public = [(r[1], r[2], r[3]) for r in tr["W"] if r[2] is not None and r[2] < 512]
    # 同拍四路 bank 按物理 bank 编号排列，K/V 的 lane 旋转不改变业务身份。
    gates = {
        "raw_order": raw == raw_expected,
        "public_values": Counter(public) == Counter(public_expected),
        "A_count": sum(r[1] == 1 for r in tr["T"]) == 128 * panels,
        "B_count": sum(r[2] == 1 for r in tr["T"]) == 64 * panels,
        "known": tr["END"][-1][1] == 0,
        "all_ports_ready": all(r[3] == 1 for r in tr["D"]),
    }
    differences = {}
    for name, actual, expected in (
        ("raw", raw, raw_expected),
        ("public", sorted(public), sorted(public_expected)),
    ):
        if actual != expected:
            differences[name] = {
                "counts": [len(actual), len(expected)],
                "first": next(
                    ((i, a, b) for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None
                ),
            }
    report = {
        "result": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "differences": differences,
        "public_clocks": [r[0] for r in tr["W"] if r[2] is not None and r[2] < 512],
        "budget": budget,
        "hardware_verified": False,
    }
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "public_clocks"}), flush=True)
    return int(report["result"] != "PASS")


# ============================================================================
# 4. 控制程序压缩：计数循环与共享体
# ============================================================================


def shared_straight_blocks(
    tokens, eligible, max_body=900, power=1, cost=None, sizes=None, need_second=False
):
    """只提取无分支直线段；CALL 的第一拍和 RET 的最后一拍保留原数据通路。"""
    main, bodies = list(tokens), []
    while True:
        best = None
        remaining = max_body - sum(cost(b) if cost else len(b) - 1 for b in bodies)
        if remaining < 3:
            break
        valid = [eligible(t) for t in main]
        for size in sizes or (
            208,
            207,
            200,
            199,
            192,
            191,
            176,
            175,
            160,
            159,
            136,
            135,
            128,
            127,
            104,
            103,
            96,
            95,
            64,
            63,
            48,
            47,
            *range(40, 3, -1),
        ):
            if (cost is None and size > remaining + 1) or size > len(main) // 2:
                continue
            seen = {}
            for i in range(len(main) - size + 1):
                if (
                    not valid[i]
                    or not valid[i + size - 1]
                    or any(
                        isinstance(x, tuple) and x[0].startswith("__") for x in main[i : i + size]
                    )
                ):
                    continue
                key = tuple(main[i : i + size])
                if need_second and not eligible(key[1]):
                    continue
                positions = seen.setdefault(key, [])
                if not positions or i >= positions[-1] + size:
                    positions.append(i)
            for key, positions in seen.items():
                if (
                    key[0] == ("upu_medm_opr", (0, 0, 0, 0, 0, 63, 63, *([7] * 12)))
                    and len(set(key)) == 1
                ):
                    continue
                # 优先保留完整循环体；先抽取四拍碎片会破坏更长公共体，
                # 单层返回栈不能再把那些 CALL 嵌进另一层 CALL。
                saving = (len(positions) - 1) * (size - 1) * (size**power)
                if (
                    len(positions) >= 2
                    and (best is None or saving > best[0])
                    and (cost is None or cost(key) <= remaining)
                ):
                    best = (saving, key, positions)
        if best is None:
            break
        _, body, positions = best
        body_id = len(bodies)
        bodies.append(body)
        for pos in reversed(positions):
            main[pos : pos + len(body)] = [("__call__", body_id)]
    return main, bodies


def heavy_step(line):
    """可在同一拍替换CP控制、并保留原DP操作的顺序PCS。"""
    return isinstance(line, str) and line.startswith("cpi_pcs(0,0,`M01_PLS1,`M00_PLS1,")


def heavy_dp_index(line):
    return int(line.rsplit(",", 1)[1][:-2])


def fold_heavy_periods(p, periods, counter=2):
    """用空闲计数器复用多拍日历；配置和BF占原有槽，不加拍。"""
    raw = p.cp
    assert not any(f"CNT{counter}" in line for line in raw), "计数器已被CP使用"
    assert not any(
        line.startswith("dpi_opr(") and line[8:-2].split(",")[9 - counter] == "2"
        for line in p.dp
    ), "DP正在读取计数器，不能复用"

    candidates = []
    # 两个乒乓panel、单panel、QK行及较长生产/归约段。
    for start in range(32, len(raw) - 80):
        if not all(heavy_step(line) for line in raw[start - 3 : start + 1]):
            continue
        for size in periods:
            if start + 2 * size >= len(raw):
                continue
            body = raw[start : start + size]
            if len(set(body)) == 1 or not all(heavy_step(line) for line in body[-3:]):
                continue
            count = 1
            while raw[start + count * size : start + (count + 1) * size] == body:
                count += 1
            if count >= 2 and heavy_step(raw[start + count * size]):
                candidates.append(((count - 1) * size, start, size, count))

    selected = []
    for candidate in sorted(candidates, reverse=True):
        _, start, size, count = candidate
        stop = start + size * count
        if all(
            stop + 1 <= old_start - 3 or start - 3 >= old_start + old_size * old_count + 1
            for _, old_start, old_size, old_count in selected
        ):
            selected.append(candidate)

    rows, cursor, loops = [], 0, []
    for identity, (_, start, size, count) in enumerate(sorted(selected, key=lambda x: x[1])):
        rows.extend(raw[cursor : start - 3])
        for line, register, value in zip(
            raw[start - 3 : start],
            (f"CNT{counter}_START", f"CNT{counter}_ENDXX", f"CNT{counter}_MISCX"),
            (0, count * size - 3, 0x161 + 8 * counter),
        ):
            rows.append(f"cpi_reg(`RADR_{register},{value},{heavy_dp_index(line)});")
        body = raw[start : start + size]
        rows.append(("__label__", identity))
        rows.append(f"cpi_reg(`RADR_STAT1_MASK1,1,{heavy_dp_index(body[0])});")
        rows.extend(body[1:-3])
        rows.append(f"cpi_reg(`RADR_STAT1_MASK1,{1 << counter},{heavy_dp_index(body[-3])});")
        rows.append(body[-2])
        rows.append(("__counted_bf__", identity, heavy_dp_index(body[-1])))
        stop = start + count * size
        rows.append(f"cpi_reg(`RADR_STAT1_MASK1,1,{heavy_dp_index(raw[stop])});")
        loops.append({"start": start, "period": size, "count": count, "counter": counter})
        cursor = stop + 1
    rows.extend(raw[cursor:])
    p.cp = rows
    p.outer_loops = loops
    return p


def _compact_heavy(p, power=1, fold=True):
    if len(p.cp) <= 900 and all(isinstance(line, str) for line in p.cp):
        return p
    if fold:
        for at in range(8, min(30, len(p.cp))):
            line = p.cp[at]
            if heavy_step(line):
                dp = int(line.rsplit(",", 1)[1][:-2])
                if p.dp[dp].startswith("dpi_opr(0,0,"):
                    p.cp[at] = f"cpi_reg(`RADR_STAT1_MASK1,1,{dp});"
                    break
    raw = p.cp[2:-1]
    folded = []
    i = 0
    step_prefix = "cpi_pcs(0,0,`M01_PLS1,`M00_PLS1,"
    while i < len(raw):
        best = None
        if (
            fold
            and i >= 5
            and len(folded) >= 5
            and len(set(raw[i - 5 : i])) == 1
            and folded[-5:] == raw[i - 5 : i]
            and heavy_step(raw[i - 1])
        ):
            idle = int(raw[i - 1].rsplit(",", 1)[1][:-2])
            if p.dp[idle].startswith("dpi_opr(0,0,"):
                for size in (24, 22, 20, 16, 12, 8, 6, 4):
                    body = raw[i : i + size]
                    if len(body) != size or not all(heavy_step(s) for s in body):
                        continue
                    if len(set(body)) == 1:
                        continue
                    # cnt0只作本循环控制，不能同时被数据通路当输入。
                    if any(
                        p.dp[int(s.rsplit(",", 1)[1][:-2])].startswith("dpi_opr(")
                        and p.dp[int(s.rsplit(",", 1)[1][:-2])][8:-2].split(",")[9] == "2"
                        for s in body
                    ):
                        continue
                    count = 1
                    while raw[i + count * size : i + (count + 1) * size] == body:
                        count += 1
                    if count >= 3 and (best is None or (count - 1) * size > best[0]):
                        best = ((count - 1) * size, tuple(body), count, idle)
        if best:
            _, body, count, idle = best
            del folded[-5:]
            folded.append(("__loop__", body, count, idle))
            i += len(body) * count
        else:
            folded.append(raw[i])
            i += 1
    original = []
    raw = folded
    i = 0
    while i < len(raw):
        j = i + 1
        while j < len(raw) and raw[j] == raw[i]:
            j += 1
        line = raw[i]
        if j - i >= 12 and isinstance(line, str) and line.startswith(step_prefix):
            dp = int(line.rsplit(",", 1)[1][:-2])
            original.append(("__wait__", j - i, dp))
        else:
            original.extend(raw[i:j])
        i = j
    main, bodies = shared_straight_blocks(original, heavy_step, power=power)
    wait_dp = sorted({t[2] for t in main if isinstance(t, tuple) and t[0] == "__wait__"})
    loops = list(dict.fromkeys(t for t in main if isinstance(t, tuple) and t[0] == "__loop__"))

    def words(t):
        if isinstance(t, tuple) and t[0] == "__label__":
            return 0
        return 2 if isinstance(t, tuple) and t[0] == "__wait__" else 1

    labels, address = {}, 2
    for token in main:
        if isinstance(token, tuple) and token[0] == "__label__":
            labels[token[1]] = address
        address += words(token)
    offsets, pos = [], 3 + sum(words(t) for t in main)
    for b in bodies:
        offsets.append(pos)
        pos += len(b) - 1
    wait_offsets = {dp: pos + 5 * i for i, dp in enumerate(wait_dp)}
    pos += 5 * len(wait_dp)
    loop_offsets = {}
    for t in loops:
        loop_offsets[t] = pos
        pos += 4 + len(t[1])
    rows = p.cp[:2]
    for t in main:
        if isinstance(t, tuple) and t[0] == "__label__":
            assert len(rows) == labels[t[1]]
        elif isinstance(t, tuple) and t[0] == "__counted_bf__":
            rows.append(f"cpi_pcs(0,`M10_BF,`M01_ADDR,`M00_PLS1,{labels[t[1]]},{t[2]});")
        elif isinstance(t, tuple) and t[0] == "__loop__":
            _, body, count, dp = t
            rows.append(f"cpi_pcs(`PCS_YES,`M10_BA,`M01_ADDR,`M00_ADDR,{loop_offsets[t]},{dp});")
        elif isinstance(t, tuple) and t[0] == "__wait__":
            _, cycles, dp = t
            rows.append(f"cpi_reg(`RADR_CNT0_ENDXX,{cycles-9},{dp});")
            rows.append(f"cpi_pcs(`PCS_YES,`M10_BA,`M01_ADDR,`M00_ADDR,{wait_offsets[dp]},{dp});")
        elif isinstance(t, tuple):
            idx = t[1]
            dp = bodies[idx][0].rsplit(",", 1)[1][:-2]
            rows.append(f"cpi_pcs(`PCS_YES,`M10_BA,`M01_ADDR,`M00_ADDR,{offsets[idx]},{dp});")
        else:
            rows.append(t)
    rows.append(decode.cjump(len(rows), 0))
    for b in bodies:
        rows.extend(b[1:-1])
        dp = b[-1].rsplit(",", 1)[1][:-2]
        rows.append(f"cpi_pcs(0,`M10_BA,`M01_RETN,`M00_RETN,0,{dp});")
    for dp in wait_dp:
        for reg, value in (
            ("CNT0_MISCX", 0x160),
            ("STAT1_MASK1", 1),
            ("CNT0_START", 0),
            ("CNT0_MISCX", 0x161),
        ):
            rows.append(f"cpi_reg(`RADR_{reg},{value},{dp});")
        rows.append(f"cpi_pcs(0,`M10_BF,`M01_ADDR,`M00_RETN,{len(rows)},{dp});")
    for t in loops:
        _, body, count, dp = t
        rows.append(f"cpi_reg(`RADR_CNT0_START,0,{dp});")
        rows.append(f"cpi_reg(`RADR_CNT0_ENDXX,{count*len(body)-3},{dp});")
        rows.append(decode.cstep(dp))
        rows.append(f"cpi_reg(`RADR_CNT0_MISCX,16'h0161,{dp});")
        loop = len(rows)
        rows.extend(body[:-1])
        last = int(body[-1].rsplit(",", 1)[1][:-2])
        rows.append(f"cpi_pcs(0,`M10_BF,`M01_ADDR,`M00_RETN,{loop},{last});")
    p.cp = rows
    return p


def compact_heavy(p, use_counted=False):
    candidates = []
    originals = [p]
    if use_counted:
        counter = next(
            (
                c for c in (2, 3)
                if not any(f"CNT{c}" in line for line in p.cp)
                and not any(
                    line.startswith("dpi_opr(")
                    and line[8:-2].split(",")[9 - c] == "2"
                    for line in p.dp
                )
            ), None
        )
        if counter is not None:
            row_periods = tuple(r["period"] for r in qk_row_calendar())
            for base_periods in ((416, 208, 200, 192, 176, 168), (416, 208, 200, 192, 176, 168, 128, 88, 48)):
                periods = tuple(dict.fromkeys(base_periods + row_periods))
                counted = HP()
                counted.cp, counted.dp = p.cp.copy(), p.dp.copy()
                originals.append(fold_heavy_periods(counted, periods, counter))
    for original in originals:
        for power in (0, 0.5, 1, 1.5):
            for fold in (False, True):
                q = HP()
                q.cp, q.dp = original.cp.copy(), original.dp.copy()
                q.outer_loops = getattr(original, "outer_loops", [])
                q = _compact_heavy(q, power, fold)
                candidates.append(q)
    best = min(candidates, key=lambda q: len(q.cp))
    assert len(best.cp) <= 1024, (
        "Heavy CP candidates",
        [len(q.cp) for q in candidates],
        "original",
        len(p.cp),
    )
    return best


def _compact_native(p, power=1, body_limit=448):
    if len(p.rows) <= 900:
        return p
    original = [(n, tuple(a)) for n, a in p.rows[2:-1]]
    nop = ("upu_medm_opr", (0, 0, 0, 0, 0, 63, 63, *([7] * 12)))
    # 入口跳转占一拍，消耗启动配置后的一个原有空拍，活动区时刻保持。
    pad = next(i for i in range(20, min(40, len(original))) if original[i] == nop)
    original.pop(pad)
    folded = []
    i = 0
    while i < len(original):
        j = i + 1
        while j < len(original) and original[j] == original[i]:
            j += 1
        if original[i] == nop and j - i > 64:
            folded.extend([nop, nop])
            folded.append(("__nwait__", j - i - 2))
        else:
            folded.extend(original[i:j])
        i = j

    def eligible(t):
        return t[0] == "upu_medm_opr" and t[1][:5] == (0, 0, 0, 0, 0)

    helper_cache = {}

    def helper(body):
        if body in helper_cache:
            return helper_cache[body]
        h = NP("helper")
        middle = body[1:-1]
        i = 0
        while i < len(middle):
            j = i + 1
            while j < len(middle) and middle[j] == middle[i]:
                j += 1
            if middle[i] == nop and j - i >= 12:
                h.ins()
                decode.native_wait(h, j - i - 2)
                h.reg(3, 0x4000)
            else:
                h.rows.extend((n, list(a)) for n, a in middle[i:j])
            i = j
        n, args = body[-1]
        a = list(args)
        a[:5] = [0, 1, 3, 0, 0]
        h.rows.append((n, a))
        helper_cache[body] = h.rows
        return h.rows

    main, bodies = shared_straight_blocks(
        folded, eligible, max_body=body_limit, power=power, cost=lambda b: len(helper(b))
    )
    delayed = []
    i = 0
    while i < len(main):
        j = i + 1
        while j < len(main) and main[j] == main[i]:
            j += 1
        if main[i] == nop and j - i >= 2:
            delayed.append(("__ndelay__" if j - i <= 16 else "__nwait__", j - i))
        else:
            delayed.extend(main[i:j])
        i = j
    main = delayed
    offsets, pos = [], 3
    for b in bodies:
        offsets.append(pos)
        pos += len(helper(b))
    max_delay = max((t[1] for t in main if t[0] == "__ndelay__"), default=0)
    delay_start = pos
    pos += max(0, max_delay - 1)
    wait_counts = Counter(t[1] for t in main if t[0] == "__nwait__")
    waits = sorted(
        (n for n, count in wait_counts.items() if count >= 2),
        key=lambda n: wait_counts[n],
        reverse=True,
    )
    wait_offsets = {}
    for n in waits:
        if pos + 8 >= 512:
            break
        wait_offsets[n] = pos
        pos += 8
    assert pos < 512, (p.name, "subroutine address", pos)
    q = NP(p.name)
    q.rows = p.rows[:2]
    q.op(b0=2, target=pos)
    for b in bodies:
        q.rows.extend(helper(b))
    if max_delay:
        for _ in range(max_delay - 2):
            q.ins()
        q.op(st=1, b0=3)
    for cycles in wait_offsets:
        decode.native_wait(q, cycles - 3)
        q.reg(3, 0x4000)
        q.op(st=1, b0=3)
    for t in main:
        if t[0] == "__ndelay__":
            q.emit("upu_medm_opr", 1, 0, 2, 0, delay_start + max_delay - t[1], 63, 63, *([7] * 12))
        elif t[0] == "__nwait__":
            if t[1] in wait_offsets:
                q.emit("upu_medm_opr", 1, 0, 2, 0, wait_offsets[t[1]], 63, 63, *([7] * 12))
            else:
                q.ins()
                decode.native_wait(q, t[1] - 2)
                q.reg(3, 0x4000)
        elif t[0] == "__call__":
            idx = t[1]
            n, args = bodies[idx][0]
            a = list(args)
            a[:5] = [1, 0, 2, 0, offsets[idx]]
            q.rows.append((n, a))
        else:
            n, a = t
            q.rows.append((n, list(a)))
    q.ins(halt=True)
    q.compact_profile = {
        "main": Counter(t[0] for t in main),
        "body_words": pos - 3,
        "blocks": [(len(b), sum(t == ("__call__", i) for t in main)) for i, b in enumerate(bodies)],
        "shared_waits": wait_offsets,
        "words": len(q.rows),
    }
    return q


def compact_native(p):
    if "tpu" in p.name:
        previous = None
        for i, (name, a) in enumerate(p.rows):
            if name == "upu_medm_reg" and a[1] == 16:
                if a == previous:
                    p.rows[i] = ("upu_medm_opr", [0, 0, 0, 0, 0, 63, 63, *([7] * 12)])
                else:
                    previous = a.copy()
    candidates = [_compact_native(p, power) for power in (0, 0.5, 1)]
    best = min(candidates, key=lambda q: len(q.rows))
    assert len(best.rows) <= 1024, (
        p.name,
        "native candidates",
        [len(q.rows) for q in candidates],
        "original",
        len(p.rows),
    )
    return best


def fold_native_root(original):
    """在ID返回边界复用相同根段，允许逻辑上不相邻，保持原执行拍数。"""
    root, positions, reused = [], [], []
    entries = {}
    start = 0
    while start < len(original):
        stop = next(
            (i + 1 for i in range(start, len(original)) if original[i][0] == "__outer__"),
            len(original),
        )
        body = tuple(original[start:stop])
        shareable = body[-1][0] == "__outer__"
        if shareable and body in entries:
            entry = entries[body]
            reused.append({"logical_start": start, "words": len(body), "entry": entry})
        else:
            entry = len(root)
            root.extend(body)
            if shareable:
                entries[body] = entry
        positions.extend(range(entry, entry + len(body)))
        start = stop
    positions.append(len(root))  # 最后一次返回进入根程序的halt。
    return root, positions, reused


def compact_native_two_level(p, outer_power=0.5):
    """外层用实时ID返回，内层用唯一CALL返回槽；不依赖嵌套硬件栈。"""
    nop = ("upu_medm_opr", (0, 0, 0, 0, 0, 63, 63, *([7] * 12)))
    raw = [(n, tuple(a)) for n, a in p.rows[2:-1]]
    if "tpu" in p.name:
        previous = None
        for i, (name, a) in enumerate(raw):
            if name == "upu_medm_reg" and a[1] == 16:
                if a == previous:
                    raw[i] = nop
                previous = a

    def eligible(t):
        return t[0] == "upu_medm_opr" and t[1][:5] == (0, 0, 0, 0, 0)

    prefix, tail = raw[:14], raw[14:]
    outer_main, outer_bodies = shared_straight_blocks(
        tail,
        eligible,
        max_body=20000,
        power=outer_power,
        need_second=True,
        sizes=(
            512,
            486,
            480,
            400,
            320,
            208,
            200,
            192,
            176,
            160,
            128,
            104,
            96,
            88,
            64,
            48,
            40,
            36,
            32,
            24,
            22,
            20,
            18,
            16,
        ),
    )
    outer_main = [("__outer__", t[1]) if t[0] == "__call__" else t for t in outer_main]

    def fold_delay(items):
        out = []
        i = 0
        while i < len(items):
            j = i + 1
            while j < len(items) and items[j] == items[i]:
                j += 1
            out.extend([("__delay__", j - i)] if items[i] == nop and j - i >= 2 else items[i:j])
            i = j
        return out

    regions = [fold_delay(outer_main)] + [fold_delay(list(b[2:-1])) for b in outer_bodies]
    combined = []
    for i, region in enumerate(regions):
        combined.extend(region)
        combined.append(("__boundary__", i))
    packed, inner_bodies = shared_straight_blocks(
        combined, eligible, max_body=12000, power=0, need_second=True, sizes=tuple(range(64, 1, -1))
    )
    packed_regions, region = [], []
    for t in packed:
        if t[0] == "__boundary__":
            packed_regions.append(region)
            region = []
        else:
            region.append(("__inner__", t[1]) if t[0] == "__call__" else t)
    logical_root = prefix + packed_regions[0]
    root, root_positions, root_loops = fold_native_root(logical_root)
    assert len(root) + 2 < 256, (p.name, "root IDs exceed 8 bits", len(root) + 3)
    functions = []

    def repeat_rest(token, count, kind):
        h = NP("repeat")
        h.reg(0, (count - 10) << 16)
        h.reg(3, 1)
        h.reg(2, 0x161)
        a = list(token[1])
        a[:5] = [0, 1, 1, 0, 0]
        h.rows.append(("upu_medm_opr", a))
        h.reg(3, 0x4000)
        a = list(token[1])
        a[:5] = [0, 0, 3, 0, 0] if kind == "outer" else [0, 1, 3, 0, 0]
        h.rows.append(("upu_medm_opr", a))
        return [(n, tuple(a)) for n, a in h.rows]

    def add(kind, first, second, rest, duration):
        index = len(functions)
        functions.append(
            {"kind": kind, "first": first, "second": second, "rest": rest, "duration": duration}
        )
        return index

    inner_map = {}
    for i, body in enumerate(inner_bodies):
        last = list(body[-1][1])
        last[:5] = [0, 1, 3, 0, 0]
        rest = list(body[2:-1]) + [("upu_medm_opr", tuple(last))]
        if len(body) == 2:
            second, rest = ("upu_medm_opr", tuple(last)), []
        else:
            second = body[1]
        if len(body) >= 10 and len(set(body)) == 1:
            rest = repeat_rest(body[0], len(body), "inner")
        inner_map[i] = add("inner", body[0], second, rest, len(body))
    outer_map = {}
    for i, body in enumerate(outer_bodies):
        last = list(body[-1][1])
        last[:5] = [0, 0, 3, 0, 0]
        rest = packed_regions[i + 1] + [("upu_medm_opr", tuple(last))]
        if len(body) >= 10 and len(set(body)) == 1:
            rest = repeat_rest(body[0], len(body), "outer")
        outer_map[i] = add("outer", body[0], body[1], rest, len(body))
    delays = sorted(
        {
            t[1]
            for seq in [root, *[f["rest"] for f in functions]]
            for t in seq
            if t[0] == "__delay__"
        }
    )
    short_delay = max((n for n in delays if n <= 16), default=0)
    delay_map = {}
    for cycles in delays:
        if cycles <= 16:
            continue
        delay_map[cycles] = add("delay", nop, nop, repeat_rest(nop, cycles, "inner"), cycles)
    root_end = 2 + len(root) + 1
    ladder_start = root_end
    low_start = ladder_start + max(0, short_delay - 1)
    stub_start = 512 - len(functions)
    assert low_start <= stub_start, (p.name, "root and entry stubs overlap", low_start, stub_start)
    # 填满低地址空隙；所有入口桩都留在9位绝对跳转可达范围。
    capacity = stub_start - low_start
    choices = {0: []}
    for i, f in enumerate(functions):
        size = len(f["rest"])
        if not size:
            continue
        for used, selected in list(choices.items())[::-1]:
            if used + size <= capacity and used + size not in choices:
                choices[used + size] = selected + [i]
    selected = set(choices[max(choices)])
    cursor = low_start
    for i in selected:
        functions[i]["entry"] = cursor
        cursor += len(functions[i]["rest"])
    cursor = 512
    for i, f in enumerate(functions):
        if i not in selected and f["rest"]:
            f["entry"] = cursor
            cursor += len(f["rest"])
    assert cursor <= 1024, (
        p.name,
        "two-level words",
        cursor,
        "root",
        len(root),
        "functions",
        len(functions),
    )
    order = sorted(range(len(functions)), key=lambda i: functions[i].get("entry", 0))
    for rank, i in enumerate(order):
        functions[i]["stub"] = stub_start + rank
    image = [None] * cursor

    def put(at, token):
        assert image[at] is None, (p.name, "overlap", at)
        image[at] = token

    for i, (n, a) in enumerate(p.rows[:2]):
        put(i, (n, tuple(a)))

    def fun_for(t):
        return (
            inner_map[t[1]]
            if t[0] == "__inner__"
            else outer_map[t[1]] if t[0] == "__outer__" else delay_map[t[1]]
        )

    def lower(t):
        if not t[0].startswith("__"):
            return t
        if t[0] == "__delay__" and t[1] <= 16:
            a = list(nop[1])
            a[:5] = [1, 0, 2, 0, ladder_start + short_delay - t[1]]
            return ("upu_medm_opr", tuple(a))
        f = functions[fun_for(t)]
        a = list(f["first"][1])
        a[:5] = [0 if t[0] == "__outer__" else 1, 0, 2, 0, f["stub"]]
        return ("upu_medm_opr", tuple(a))

    for index, t in enumerate(root):
        put(2 + index, lower(t))
    elapsed, returns = 2, []
    for index, t in enumerate(logical_root):
        if t[0] == "__outer__":
            duration = len(outer_bodies[t[1]])
            returns.append(
                {
                    "start": elapsed + 49,
                    "end": elapsed + duration - 1 + 49,
                    "return_id": root_positions[index + 1] + 2,
                }
            )
        elif t[0] == "__inner__":
            duration = len(inner_bodies[t[1]])
        elif t[0] == "__delay__":
            duration = t[1]
        else:
            duration = 1
        elapsed += duration
    halt = NP("halt")
    halt.ins(halt=True)
    put(2 + len(root), (halt.rows[0][0], tuple(halt.rows[0][1])))
    if short_delay:
        for i in range(short_delay - 2):
            put(ladder_start + i, nop)
        a = list(nop[1])
        a[:5] = [0, 1, 3, 0, 0]
        put(ladder_start + short_delay - 2, ("upu_medm_opr", tuple(a)))
    for f in functions:
        at = f["stub"]
        if f["rest"]:
            a = list(f["second"][1])
            entry = f["entry"]
            if entry < 512:
                a[:5] = [0, 0, 2, 0, entry]
            else:
                delta = entry - at
                assert 0 <= delta < 512, (p.name, "relative entry", at, entry)
                a[:5] = [0, 1, 2, 0, delta]
            put(at, ("upu_medm_opr", tuple(a)))
            for j, t in enumerate(f["rest"]):
                put(entry + j, lower(t))
        else:
            put(at, f["second"])
    q = NP(p.name)
    q.rows = [(n, list(a)) for n, a in (t if t is not None else nop for t in image)]
    assert elapsed == len(p.rows) - 1, (p.name, "logical duration", elapsed, len(p.rows) - 1)
    q.return_id_events = returns
    q.compact_profile = {
        "kind": "UCTL ID / CALL two-level",
        "root_words": len(root) + 3,
        "root_words_saved": len(logical_root) - len(root),
        "root_reuse": root_loops,
        "outer_functions": len(outer_bodies),
        "inner_functions": len(inner_bodies),
        "id_returns": len(returns),
        "words": len(q.rows),
    }
    return q


# ============================================================================
# 5. QK、ES/P、设备复制与PV
# ============================================================================


def seed_qkv(banks, ref):
    for name in ("q", "k_cache", "v_cache"):
        for i, index in enumerate(coordinates(SHAPES[name])):
            b, a = location(name, *index)
            banks[b][a] = ref[name][i]


def check_attention(folder, tr, banks, ref, budget):
    expected = []
    names = (
        ("score_work", "sum", "normalized_score")
        if budget.get("post_only")
        else ("scaled_score", "max_score", "score_work", "sum", "normalized_score")
    )
    for name in names:
        for i, index in enumerate(coordinates(SHAPES[name])):
            if index[0] >= 2 * budget["batch_count"]:
                continue
            b, a = location(name, *index)
            expected.append((b, a, ref[name][i]))
    extra_v = private_copies(ref, include_p=False) if budget.get("v_copy_jobs") else {}
    expected += [(b, a, value) for (b, a), value in extra_v.items()]
    actual = [(r[1], r[2], r[3]) for r in tr["W"]]
    by_address = {(b, a): v for b, a, v in actual}
    differences = [
        {"bank": b, "address": a, "actual": by_address.get((b, a)), "expected": v}
        for b, a, v in expected
        if by_address.get((b, a)) != v
    ]
    gates = {
        "all_public_writes": Counter(actual) == Counter(expected),
        "known": tr["END"][-1][1] == 0,
        "all_ports_ready": all(r[3] == 1 for r in tr["D"]),
        "expected_count": len(actual)
        == (68 if budget.get("post_only") else 104) * budget["batch_count"] + len(extra_v),
    }
    report = {
        "result": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "differences": differences[:20],
        "difference_count": len(differences),
        "writes": len(actual),
        "budget": budget,
        "hardware_verified": False,
    }
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return int(report["result"] != "PASS")


def build_post(batch_count=4, return_parts=False):
    """固定八项行体：未来项读 -1 哨兵，EQU 自然为零，公开 score 仍为零。"""
    events = [dict() for _ in range(4)]
    streams = [[] for _ in range(4)]
    cal = [decode.NativeCalendar(f"post{e}") for e in range(4)]

    def row_stream(e, first, offset):
        events[e][first - 19] = ("reg", 0, (1 << 10) + 692 + 68 * e + offset)
        events[e][first - 18] = ("reg", 3, 0xFFFF)
        for at, r, v in (
            (first - 17, "CNT1_START", 0),
            (first - 16, "CNT1_ENDXX", 7),
            (first - 15, "CNT1_MISCX", 0x179),
            (first - 14, "CNT3_START", 0),
            (first - 13, "CNT3_ENDXX", 21),
            (first - 12, "CNT3_MISCX", 0x17D),
        ):
            events[e][at] = ("cpreg", r, v)
        streams[e].append((first - 17, first + 176))
        for n in range(8):
            events[e][first + 22 * n + 3] = ("tx",)

    for c in cal:
        c.reg(2, 6, 2)
        c.reg(3, 13, 0xFE6E)
        c.ins(4, wr5=3)
        c.reg(6, 13, 0xFE5E)
    base, batches = 50, []
    for batch in range(batch_count):
        qend, es = base + 20, base + 44
        for e, c in enumerate(cal):
            row = 4 * batch + e
            events[e][base - 4] = ("reg", 1, 0)
            events[e][base + 2 * e] = ("reg", 0, (1 << 10) + 756 + 68 * e + batch)
            events[e][base + 2 * e + 3] = ("tx",)
            c.ins(base + 11 + 2 * e, wr2=4)
            c.reg(qend + 9, 6, 1)
            c.reg(qend + 10, 13, 0xFE6E)
            c.ins(qend + 11, alu0=1, wr0=3, rd0=3, rd1=3, wr5=2)
            c.reg(qend + 13, 13, 0xFE5E)
            c.ins(qend + 15, alu0=1, wr0=5, rd0=2, rd1=2)
            c.reg(qend + 17, 5, (1 << 10) + 320 + 8 * row - 1)
            c.ins(qend + 19, wr5=6)
            row_stream(e, es + 2 * e, 8 * batch)
            for n in range(8):
                t = es + 22 * n + 2 * e
                c.ins(t + 11, wr2=0)
                c.ins(t + 13, alu0=1, wr0=0, rd0=0, rd1=4)
                c.ins(t + 15, alu0=2, wr0=1, rd0=0, rd1=5)
                c.ins(t + 17, alu0=0, wr0=3, rd0=3, rd1=1)
                c.ins(t + 19, alu0=9, wr0=1, rd0=1, rd1=1, alu1=0, wr3=6, rd3=6, rd4=2)
        esend = es + 184
        for e, c in enumerate(cal):
            row = 4 * batch + e
            c.reg(esend, 5, (1 << 10) + 464 + row)
            c.ins(esend + 2, wr5=6)
            c.ins(esend + 4 + e, alu0=9, wr0=3, rd0=3, rd1=3, alu1=9, wr3=6, rd3=6, rd4=6)
            c.ins(esend + 8, alu0=1, wr0=4, rd0=2, rd1=2)
            c.reg(esend + 10, 6, 8)
            c.reg(esend + 11, 13, 0xFE6E)
            c.ins(esend + 12, wr5=2)
            c.reg(esend + 14, 13, 0xFE5E)
            c.ins(esend + 16, alu0=36, wr0=5, rd0=2, rd1=3)
            for at in range(esend + 17, esend + 34):
                c.ins(at, wr0=5)
        for e, c in enumerate(cal):
            m, h = divmod(4 * batch + e, 2)
            c.reg(esend + 35, 5, 1 << 21)
            c.reg(esend + 36, 6, 416 + 4 * m + 2 * h - 1)
            c.reg(esend + 37, 13, 0xFE65)
            c.ins(esend + 38, wr2=3, wr5=4)
            c.reg(esend + 40, 5, 1)
            c.reg(esend + 41, 6, 3)
            c.ins(esend + 43, wr2=2, wr5=6)
            c.reg(esend + 45, 13, 0xFE5E)
        pp = esend + 50
        for e, c in enumerate(cal):
            m, h = divmod(4 * batch + e, 2)
            row_stream(e, pp + 2 * e, 32 + 8 * batch)
            for n in range(8):
                t = pp + 22 * n + 2 * e
                if n % 4 == 0:
                    c.ins(t, alu0=17, wr0=3, rd0=3, rd1=6)
                    c.ins(t + 2, alu0=0, wr0=4, rd0=4, rd1=2)
                else:
                    c.ins(t, alu0=16, wr0=3, rd0=3, rd1=2)
                c.ins(t + 11, wr2=0)
                c.ins(t + 13, alu0=32, wr0=1, rd0=0, rd1=5)
                for at in range(t + 14, t + 18):
                    c.ins(at, wr0=1)
                c.ins(t + 19, alu0=9, wr0=1, rd0=1, rd1=1, alu1=9, wr3=0, rd3=3, rd4=4)
        batches.append(
            {"first_dot": base, "QK_end": qend, "ES": es, "P": pp, "length": 2 * batch + 2}
        )
        base = pp + 208
    heavy = []
    for e in range(4):
        p = HP()
        p.dp[0] = dop(g0=(0, 5, 5))
        for t in range(3, base):
            event = events[e].get(t)
            if event and event[0] == "reg":
                p.reg(event[1], event[2])
                continue
            kw = dict(g0=(0, 5, 5))
            if any(lo <= t < hi for lo, hi in streams[e]):
                kw.update(hi=(5, 3, 2, 3), g0=(0, 5, 4), g1=(0, 5, 3))
            if event and event[0] == "tx":
                kw["tx0"] = 1
            dp = p.data(dop(**kw))
            if event and event[0] == "cpreg":
                p.cp.append(f"cpi_reg(`RADR_{event[1]},{event[2]},{dp});")
            else:
                p.cp.append(decode.cstep(dp))
        heavy.append(p.stop())
    native = [c.program(base) for c in cal]
    routes = []
    for e in range(4):
        routes += [
            (f"upu{e}.tx0", f"udm.p{12+e}.mra"),
            (f"udm.p{12+e}.mrd", f"udm.p{4+e}.mra"),
            (f"udm.p{4+e}.mrd", f"upu{4+e}.rx0"),
            (f"upu{4+e}.tx0", f"udm.p{8+e}.mwd"),
            (f"upu{4+e}.tx1", f"udm.p{8+e}.mwa"),
        ]
    if return_parts:
        return {
            "heavy": heavy,
            "native": native,
            "tpu": decode.np_park(),
            "routes": [(0, routes)],
            "end": base,
            "kind": "post",
            "batches": batches,
        }
    source, budget = decode.render(
        [compact_heavy(p) for p in heavy],
        [compact_native(p) for p in native],
        decode.np_park(),
        routes_program(routes),
        decode.control(base + 80),
        "prefill-post",
    )
    budget.update({"batch_count": batch_count, "post_only": True, "batches": batches})
    return source, budget


def build_qk(rows=16, return_parts=False):
    calendar = qk_row_calendar(rows)
    starts = [r["start"] for r in calendar]
    end = starts[-1] + calendar[-1]["period"]
    heavy = []
    for u in range(4):
        p = HP()
        events, configs, loads = {}, {}, {}
        common_reader = dict(hi=(5, 3, 2, 3), g0=(0, 5, 4), g1=(0, 5, 3))
        if u in (1, 2):
            p.dp[0] = dop(**common_reader)
            p.reg(3, 0xFFFF)
            for row, s in enumerate(starts):
                m, h = divmod(row, 2)
                count = calendar[row]["count"]
                qb, qa = (
                    (1, 512 + 32 * m + 16 * h) if row < 12 else (2, 960 + 32 * (m - 6) + 16 * h)
                )
                kb, ka = k_descriptor(row)
                loads[s - 7] = (0, (1 << (10 + qb)) + qa if u == 1 else (1 << (10 + kb)) + ka)
                for t, r, v in (
                    (s - 8, "CNT1_START", 0),
                    (s - 7, "CNT1_ENDXX", 15 if u == 1 else count - 1),
                    (s - 6, "CNT1_MISCX", 0x16D if u == 1 else 0x169),
                ):
                    configs[t] = (r, v)
                for t in range(s + 1, s + count + 1):
                    events[t] = dict(tx0=1)
        elif u == 0:
            p.dp[0] = dop(g0=(1, 5, 5), g1=(1, 5, 5), g2=(1, 5, 5), g3=(3, 0, 0))
            p.reg(3, 0)
            p.reg(4, 0)
            for row, s in enumerate(starts):
                count = calendar[row]["count"]
                for k, (r, v) in enumerate(((11, 0), (9, 0), (10, 0), (1, 0), (7, 2))):
                    loads[s - 12 + k] = (r, v)
                for t in range(s + 5, s + count + 12):
                    events.setdefault(t, {})["hi"] = (3, 3, 1, 1)
                events[s + 9] = dict(hi=(3, 3, 1, 1), g3=(3, 3, 3))
                for t in range(s + 10, s + count + 10):
                    events.setdefault(t, {})["g3"] = (2, 3, 3)
                events[s + count + 9]["g3"] = (2, 0, 0)

                def merge(t, **kw):
                    old = events.setdefault(t, {})
                    if "hi" in kw and "hi" in old:
                        kw["hi"] = tuple(b if b != 3 else a for a, b in zip(old["hi"], kw["hi"]))
                    old.update(kw)

                for n in range(calendar[row]["length"]):
                    c = s + 26 + 16 * n
                    merge(c, hi=(3, 7, 3, 3))
                    merge(c + 1, g0=(1, 4, 5))
                    merge(c + 3, hi=(3, 4, 3, 3))
                    merge(c + 4, g0=(1, 5, 1), g2=(1, 4, 5))
                for n in range(calendar[row]["length"]):
                    merge(s + 34 + 16 * n, tx0=3)
        for t in range(len(p.cp), end):
            if u in (1, 2):
                kw = dict(common_reader)
            elif u == 0:
                kw = dict(g0=(1, 5, 5), g1=(1, 5, 5), g2=(1, 5, 5), g3=(3, 0, 0))
            else:
                kw = {}
            kw.update(events.get(t, {}))
            dp = p.data(dop(**kw))
            if t in loads:
                r, v = loads[t]
                dp = p.data(f"dpi_reg(32'h{1<<r:x},32'h{v:08x});")
            if t in configs:
                r, v = configs[t]
                p.cp.append(f"cpi_reg(`RADR_{r},{v},{dp});")
            else:
                p.cp.append(decode.cstep(dp))
        heavy.append(p.stop())
    c = decode.NativeCalendar("qk_max_writer")
    c.reg(2, 5, 0)
    c.reg(3, 6, 1)
    c.reg(4, 13, 0xFE65)
    c.ins(5, wr2=2, wr5=3)
    c.reg(7, 5, (1 << 10) + 191)
    c.ins(9, wr2=6)
    c.reg(11, 5, (1 << 10) + 447)
    c.reg(12, 13, 0xFE5E)
    for row, s in enumerate(starts):
        frame = calendar[row]
        c.ins(s - 10, alu0=1, wr0=4, rd0=3, rd1=3)
        for n in range(frame["length"]):
            t = s + 40 + 16 * n
            c.ins(t, wr2=0)
            c.ins(t + 2, alu0=5, wr0=1, rd0=4, rd1=0)
            c.ins(t + 4, alu0=1, wr0=1, rd0=2, rd1=1)
            c.ins(t + 6, alu0=1, wr0=5, rd0=0, rd1=4)
            c.ins(t + 8, alu0=8, wr0=5, rd0=5, rd1=1)
            c.ins(t + 10, alu0=0, wr0=4, rd0=4, rd1=5)
            c.ins(t + 12, alu0=9, wr0=0, rd0=0, rd1=0, alu1=0, wr3=6, rd3=6, rd4=3)
        for n in range(frame["length"], 8):
            c.ins(
                s + frame["score_ops"][n],
                alu0=9, wr0=2, rd0=2, rd1=2,
                alu1=0, wr3=6, rd3=6, rd4=3,
            )
        finish = s + frame["max_setup"]
        c.reg(finish, 13, 0xFE55)
        c.ins(finish + 2, wr2=0)
        c.reg(finish + 4, 13, 0xFE5E)
        c.ins(finish + 6, alu0=9, wr0=4, rd0=4, rd1=4, alu1=0, wr3=0, rd3=0, rd4=3)
        c.ins(finish + 7, rd2=0)
        c.ins(finish + 8, rd2=0)
        c.reg(finish + 9, 5, 0, 5)
    native = [c.program(end), *[decode.np_park() for _ in range(3)]]
    routes = [
        ("upu1.tx0", "udm.p12.mra"),
        ("upu2.tx0", "udm.p13.mra"),
        ("udm.p12.mrd", "udm.p0.mra"),
        ("udm.p13.mrd", "udm.p1.mra"),
        ("udm.p0.mrd", "upu0.rx0"),
        ("udm.p1.mrd", "upu0.rx1"),
        ("upu0.tx0", "upu4.rx0"),
        ("upu4.tx0", "udm.p8.mwd"),
        ("upu4.tx1", "udm.p8.mwa"),
    ]
    if return_parts:
        return {
            "heavy": heavy,
            "native": native,
            "tpu": decode.np_park(),
            "routes": [(0, routes)],
            "end": end,
            "kind": "qk",
            "rows": rows,
            "qk_rows": calendar,
        }
    source, budget = decode.render(
        [compact_heavy(p) for p in heavy],
        [compact_native(p) for p in native],
        decode.np_park(),
        routes_program(routes),
        decode.control(end + 80),
        "prefill-qk",
    )
    budget["rows"] = rows
    budget["qk_rows"] = calendar
    return source, budget


def build_attention():
    """复用原QK和单行Native体，按实际bank服务约束合成重叠日历。"""
    plan = attention_schedule()
    vplan = v_copy_schedule()
    qk, post = build_qk(return_parts=True), build_post(return_parts=True)
    end = vplan["end"]
    heavy = qk["heavy"]
    for u, p in enumerate(heavy):
        p.cp.pop()
        p.cp.extend([decode.cstep(0)] * (end - len(p.cp)))
        if u:
            configs, sends = {}, set()
            for request in plan["requests"]:
                if request["worker"] != u - 1:
                    continue
                at = request["at"]
                bank, address = request["table"]
                start, run = request["configs"]
                configs[start] = ("START", (1 << (10 + bank)) + address)
                # en_reg=0：run装起点后保持，DP读取完整低16位地址。
                configs[run] = ("MISCX", 0x151)
                sends.add(at)
            for at in range(2, end):
                line = p.cp[at]
                head, tail = line.rsplit(",", 1)
                original = p.dp[int(tail[:-2])]
                if at == 4:
                    data = "dpi_reg(32'h400,32'h00000000);"
                elif original.startswith("dpi_opr("):
                    fields = original[8:-2].split(",")
                    fields[0] = str(4 if at in sends else 0)
                    fields[7] = "2"  # r30取CNT2，原QK未使用此high寄存器。
                    fields[13:16] = ["0", "4", "5"]
                    data = "dpi_opr(" + ",".join(fields) + ");"
                else:
                    data = original
                dp = p.data(data)
                if at == 6:
                    p.cp[at] = f"cpi_reg(`RADR_CNT2_ENDXX,65535,{dp});"
                elif at in configs:
                    assert line.startswith("cpi_pcs("), (u, at, line)
                    reg, value = configs[at]
                    p.cp[at] = f"cpi_reg(`RADR_CNT2_{reg},{value},{dp});"
                else:
                    p.cp[at] = head + "," + str(dp) + ");"
        p.stop()

    max_writer = qk["native"][0]
    max_writer.rows.pop()
    while len(max_writer.rows) < end:
        max_writer.ins()
    max_writer.ins(halt=True)
    native = [max_writer]
    for worker in range(3):
        p = NP(f"attention_post{worker}")
        p.rows = [(n, a.copy()) for n, a in post["native"][0].rows[:8]]
        while len(p.rows) < end:
            p.ins()
        nop = p.rows[-1]
        for row_plan in plan["rows"]:
            if row_plan["worker"] != worker:
                continue
            row, base = row_plan["row"], row_plan["base"]
            batch, e = divmod(row, 4)
            old_base = 50 + 486 * batch
            original = post["native"][e].rows

            def copy(lo, hi, first):
                for delta in range(lo, hi):
                    n, a = original[old_base + delta]
                    p.rows[first + delta - lo] = (n, a.copy())

            copy(0, 44 + 2 * e, base)
            for n, source in enumerate(row_plan["es"]):
                lo = 44 + 2 * e + 22 * n
                hi = lo + 22 if n < 7 else 228
                copy(lo, hi, source - 3)
            copy(228, 278 + 2 * e, row_plan["esend"])
            for n, source in enumerate(row_plan["P"]):
                lo = 278 + 2 * e + 22 * n
                hi = lo + 22 if n < 7 else 486
                copy(lo, hi, source - 3)
            # sum写在同一行的独立空槽；运算、DIV和结果捕获保持原行体。
            esend = row_plan["esend"]
            p.rows[esend + 4 + e] = (nop[0], nop[1].copy())
            n, a = original[old_base + 232 + e]
            p.rows[esend + row_plan["sum_slot"]] = (n, a.copy())
        p.ins(halt=True)
        native.append(p)
    copy_events = [dict() for _ in range(4)]
    copy_calendars = [decode.NativeCalendar(f"v_copy{u}") for u in range(4)]
    for job in vplan["jobs"]:
        u = job["worker"]
        add_v_copy_lane(job["lane"], job["base"], job["groups"], copy_events[u], copy_calendars[u])
        p = heavy[u]
        for at in range(job["base"] + 2, job["end"]):
            assert p.cp[at].startswith("cpi_pcs("), (u, at, p.cp[at])
            event = copy_events[u].get(at)
            if event and event[0] in ("reg", "mask"):
                reg = 0 if event[0] == "reg" else 1
                data = f"dpi_reg(32'h{1<<reg:x},32'h{event[1]:08x});"
            else:
                data = dop(tx0=int(bool(event)), g0=(0, 5, 5), g3=(3, 0, 0))
            p.cp[at] = decode.cstep(p.data(data))
    nop = ("upu_medm_opr", [0, 0, 0, 0, 0, 63, 63, *([7] * 12)])
    for u, c in enumerate(copy_calendars):
        if not c.events:
            continue
        generated = c.program(end)
        for at in c.events:
            assert native[u].rows[at] == nop, (u, at, native[u].rows[at])
            n, a = generated.rows[at]
            native[u].rows[at] = (n, a.copy())
    routes = [
        ("upu1.tx0", "udm.p12.mra"),
        ("upu2.tx0", "udm.p13.mra"),
        ("udm.p12.mrd", "udm.p0.mra"),
        ("udm.p13.mrd", "udm.p1.mra"),
        ("udm.p0.mrd", "upu0.rx0"),
        ("udm.p1.mrd", "upu0.rx1"),
        ("upu0.tx0", "upu4.rx0"),
        ("upu4.tx0", "udm.p8.mwd"),
        ("upu4.tx1", "udm.p8.mwa"),
    ]
    for worker in range(3):
        routes += [
            (f"upu{1+worker}.tx1", f"udm.p{9+worker}.mra"),
            (f"udm.p{9+worker}.mrd", f"udm.p{3+worker}.mra"),
            (f"udm.p{3+worker}.mrd", f"upu{5+worker}.rx0"),
            (f"upu{5+worker}.tx0", f"udm.p{9+worker}.mwd"),
            (f"upu{5+worker}.tx1", f"udm.p{9+worker}.mwa"),
        ]
    route_events = [(0, routes.copy())]
    current = routes.copy()
    qk_only = set(qk["routes"][0][1]) - {
        ("upu4.tx0", "udm.p8.mwd"), ("upu4.tx1", "udm.p8.mwa")
    }
    current = [r for r in current if r not in qk_only]
    read_ports = (2, 6, 7, 8)
    for job in sorted(vplan["jobs"], key=lambda j: j["base"]):
        u, port = job["worker"], read_ports[job["worker"]]
        current = [
            r for r in current
            if r[0] != f"upu{u}.tx0" and r[1] != f"upu{4+u}.rx0"
            and not (u and r[0] in (f"upu{u}.tx1", f"udm.p{8+u}.mrd"))
        ]
        current += [(f"upu{u}.tx0", f"udm.p{port}.mra"),
                    (f"udm.p{port}.mrd", f"upu{4+u}.rx0")]
        # DSW日历按模型clock，Heavy/Native原始槽在本例晚49拍执行。
        # 必须等前一行最后输入被Native采用后再切换RX路由。
        route_events.append((job["base"] + 49, current.copy()))
    return {
        "heavy": heavy,
        "native": native,
        "tpu": decode.np_park(),
        "routes": route_events,
        "end": end,
        "kind": "attention",
        "rows": plan["rows"],
        "v_copy_jobs": vplan["jobs"],
    }


def qk_execution_checks(tr, budget):
    """核对真实Q/K请求、MAC有效条件和屏蔽零写，不以纸面计数替代省算。"""
    frames = budget["qk_rows"]
    stage = next(
        (s for s in budget.get("stages", []) if s["name"] == "attention"),
        {"offset": 0, "end": frames[-1]["start"] + frames[-1]["period"]},
    )
    offset, end = stage["offset"], stage["end"]
    actual_reads = [
        (r[0], r[1], r[2]) for r in tr["D"]
        if offset + 49 <= r[0] < end + 49 and r[1] in (26, 29)
    ]
    expected_reads = []
    masked = set()
    for frame in frames:
        m, h = divmod(frame["row"], 2)
        for i in range(frame["count"]):
            n, d = divmod(i, 16)
            for port, name, indices in (
                (26, "q", (m, 16 * h + d)),
                (29, "k_cache", (h, n, d)),
            ):
                bank, address = location(name, *indices)
                expected_reads.append(
                    (offset + frame["start"] + 55 + i, port, (1 << (10 + bank)) + address)
                )
        masked.update(location("scaled_score", m, h, n) for n in range(m + 1, 8))
    mac = sum(
        offset + 49 <= r[0] < end + 49
        and r[17] == 2 and r[6] == 1 and r[8] == 1 and r[18] == 1
        for r in tr["G"]
    )
    zero_writes = [r for r in tr["W"] if (r[1], r[2]) in masked]
    gates = {
        "QK_only_valid_key_reads": actual_reads == expected_reads,
        "QK_MAC_count": mac == sum(f["count"] for f in frames),
        "QK_masked_score_zero_writes": len(zero_writes) == len(masked)
        and all(r[3] == 0 for r in zero_writes),
    }
    stats = {"MAC_valid_conditions": mac, "Q_reads": sum(r[1] == 26 for r in actual_reads),
             "K_reads": sum(r[1] == 29 for r in actual_reads), "masked_score_zero_writes": len(zero_writes)}
    if [(p, a) for _, p, a in actual_reads] == [(p, a) for _, p, a in expected_reads]:
        stats["request_cycle_offsets"] = sorted({a[0] - e[0] for a, e in zip(actual_reads, expected_reads)})
    return gates, stats


def check_qk(folder, tr, banks, ref, budget):
    expected = []
    for r in range(budget["rows"]):
        m, h = divmod(r, 2)
        expected += [(0, 192 + 8 * r + n, ref["scaled_score"][8 * r + n]) for n in range(8)]
        expected.append((0, 448 + r, ref["max_score"][r]))
    actual = [(r[1], r[2], r[3]) for r in tr["W"]]
    aa = {(b, a): v for b, a, v in actual}
    diff = [(b, a, aa.get((b, a)), v) for b, a, v in expected if aa.get((b, a)) != v]
    gates = {
        "all_results": Counter(actual) == Counter(expected),
        "known": tr["END"][-1][1] == 0,
        "all_ports_ready": all(r[3] == 1 for r in tr["D"]),
    }
    qk_gates, qk_stats = qk_execution_checks(tr, budget)
    gates.update(qk_gates)
    report = {
        "result": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "difference_count": len(diff),
        "differences": diff[:12],
        "counts": [len(actual), len(expected)],
        "qk_execution": qk_stats,
        "budget": budget,
        "hardware_verified": False,
    }
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "budget"}), flush=True)
    return int(report["result"] != "PASS")


def add_v_copy_lane(lane, base, groups, events, c):
    """复用原V复制体；lane是token余数类，实际执行核由调用者分配。"""
    events[base + 3] = ("mask", 0)
    c.reg(base + 2, 5, (1 << (10 + lane)) + 127)
    c.reg(base + 3, 6, 1)
    c.reg(base + 4, 13, 0xFE65)
    c.ins(base + 5, wr2=2, wr5=1)
    c.reg(base + 7, 13, 0xFE5E)
    for group, t in enumerate(groups):
        h, rem = divmod(group, 8)
        n, d0 = 4 * (rem // 4) + lane, 4 * (rem % 4)
        _, a = location("v_cache", h, n, d0)
        events[t] = ("reg", a)
        for d in range(4):
            b, _ = location("v_cache", h, n, d0 + d)
            at = t + 1 + 4 * d
            events[at] = ("mask", 1 << (10 + b))
            events[at + 3] = ("tx",)
            c.ins(at + 10, wr2=0)
            c.ins(at + 12, alu0=9, wr0=0, rd0=0, rd1=0,
                  alu1=0, wr3=2, rd3=2, rd4=1)


def build_copy(return_parts=False):
    first, pfirst, end = 50, 398, 518
    heavy, native = [], []
    for lane in range(4):
        p = HP()
        p.dp[0] = dop(g0=(0, 5, 5))
        ev = {}
        c = decode.NativeCalendar(f"copy{lane}")
        add_v_copy_lane(lane, 0, [first + 18 * g + lane for g in range(16)], ev, c)
        c.reg(366, 5, (1 << (18 + lane)) + 440)
        c.reg(367, 6, 8)
        c.reg(368, 13, 0xFE65)
        c.ins(369, wr2=2, wr5=1)
        c.ins(371, wr2=4)
        c.reg(373, 6, 1)
        c.reg(374, 13, 0xFE65)
        c.ins(375, wr5=3)
        c.reg(377, 13, 0xFE5E)
        if lane == 0:
            ev[pfirst - 14] = ("g3reg", 11, 0x0C3C019F)
            ev[pfirst - 13] = ("g3reg", 9, 1)
            ev[pfirst - 12] = ("g3reg", 10, 0)
            ev[pfirst - 10] = ("g3warm",)
        for m in range(8):
            t = pfirst + 12 * m
            if lane == 0:
                for j in range(4):
                    ev[t + j] = ("g3tx",)
            capture = t + 7
            for j in range(4):
                c.ins(capture + j, wr2=0 if j % 2 == 0 else 5)
                reg = 0 if j % 2 == 0 else 5
                c.ins(capture + j + 2, alu0=9, wr0=6, rd0=reg, rd1=reg, alu1=0, wr3=2, rd3=2, rd4=1)
            c.ins(capture + 6, alu0=0, wr0=4, rd0=4, rd1=3)
            c.ins(capture + 8, alu0=9, wr0=2, rd0=4, rd1=4)
        for t in range(len(p.cp), end):
            event = ev.get(t)
            if event and event[0] == "reg":
                p.reg(0, event[1])
            elif event and event[0] == "mask":
                p.reg(1, event[1])
            elif event and event[0] == "g3reg":
                p.reg(event[1], event[2])
            else:
                if event and event[0] in ("g3tx", "g3warm"):
                    p.issue(dop(tx0=4 if event[0] == "g3tx" else 0, g3=(3, 5, 5)))
                else:
                    p.issue(dop(tx0=1 if event else 0, g0=(0, 5, 5)))
        heavy.append(p.stop())
        native.append(c.program(end))
    routes = []
    for lane in range(4):
        routes += [
            (f"upu{lane}.tx0", f"udm.p{2*lane}.mra"),
            (f"udm.p{2*lane}.mrd", f"upu{4+lane}.rx0"),
            (f"upu{4+lane}.tx0", f"udm.p{8+lane}.mwd"),
            (f"upu{4+lane}.tx1", f"udm.p{8+lane}.mwa"),
        ]
    p_routes = [r for r in routes if not (r[0].startswith("udm.") and r[1].endswith(".rx0"))]
    p_routes += [(f"udm.p{8+l}.mrd", f"upu{4+l}.rx0") for l in range(4)]
    route_events = [(0, routes), (pfirst + 40, p_routes)]
    parts = {
        "heavy": heavy,
        "native": native,
        "tpu": decode.np_park(),
        "routes": route_events,
        "end": end,
        "kind": "copy",
    }
    if return_parts:
        return parts
    ds = decode.NativeTimeline("copy_dsw")
    old = [0] * 14
    for at, rr in route_events:
        ds.at(at)
        words = decode.route_words(rr)
        for i, value in enumerate(words):
            if value != old[i]:
                ds.p.emit("dsw_medm_reg", 0, 16 + i, f"32'h{value:08x}")
                ds.time += 1
        old = words
    ds.p.ins(halt=True)
    return decode.render(
        heavy, native, parts["tpu"], ds.p, decode.control(end + 80), "prefill-copy"
    )


def private_copies(ref, include_p=True):
    values = {}
    for h in range(2):
        for n in range(8):
            for d in range(16):
                values[n % 4, 128 + 32 * h + 16 * (n // 4) + d] = ref["v_cache"][
                    512 * h + 16 * n + d
                ]
        if include_p:
            for n in range(8):
                for m in range(8):
                    values[8 + n % 4, 448 + 16 * h + 8 * (n // 4) + m] = ref["normalized_score"][
                        16 * m + 8 * h + n
                    ]
    return values


def build_pv(return_parts=False):
    starts = [50 + 168 * j for j in range(4)]
    reductions = [s + 45 for s in starts]
    counts = [1 if a % 8 < 4 else 2 for a in range(16)]
    group_offsets = [6 * a for a in range(16)]
    end = reductions[-1] + 128
    heavy = []
    for u in range(4):
        p = HP()
        common = (
            dict(g3=(3, 3, 5), hi=(5, 3, 2, 1), g0=(0, 5, 4), g1=(0, 5, 3))
            if u != 2
            else dict(g3=(3, 3, 5), hi=(3, 3, 3, 1))
        )
        p.dp[0] = dop(**common)
        for r, v in ((11, 0), (10, 0), (3, 0xFFFF), (0, 0x0FC00200)):
            p.reg(r, v)
        configs, loads, tx = {}, {}, set()
        for panel, start in enumerate(starts):
            h, s = divmod(panel, 2)
            if u in (1, 3):
                for k in range(2):
                    t = start + 24 * k + (8 if u == 1 else 0)
                    for at, r, v in (
                        (t - 8, "START", 16 if u == 1 and k == 1 else 0),
                        (t - 7, "ENDXX", 28 if u == 1 else 7),
                        (t - 6, "MISCX", 0x46D if u == 1 else 0x169),
                    ):
                        configs[at] = (r, v)
                    loads[t - 7] = (
                        0,
                        (
                            0x0C3C01A0 + 2 * h + k
                            if u == 1
                            else 0x0C003C80 + 32 * h + 8 * s + 16 * k
                        ),
                    )
                    tx.update(range(t + 1, t + 1 + (16 if u == 1 and k == 0 else 8)))
            elif u == 0:
                for a in range(16):
                    t = reductions[panel] + group_offsets[a]
                    for at, r, v in (
                        (t - 8, "START", 2 * a),
                        (t - 7, "ENDXX", 2 * a + counts[a] - 1),
                        (t - 6, "MISCX", 0x169),
                    ):
                        configs[at] = (r, v)
                    # 一项组晚发一拍，保持末项和捕获/发布相位一致，复用原六槽控制体。
                    tx.update(range(t + 3 - counts[a], t + 3))
        capture = {r + group_offsets[a] + 11 for r in reductions for a in range(16)}
        clear = {t + 1 for t in capture}
        publish = {t + 4 for t in capture}
        for t in range(len(p.cp), end):
            kw = dict(common, tx0=int(t in tx), tx1=7 if t in publish else 0)
            if t in capture:
                kw["g3"] = (0, 0, 5)
                kw["hi"] = (kw["hi"][0], 7, kw["hi"][2], 1)
            elif t in clear:
                kw["g3"] = (0, 3, 5)
            dp = p.data(dop(**kw))
            if t in loads:
                assert t not in capture | clear | publish, (u, t)
                r, v = loads[t]
                dp = p.data(f"dpi_reg(32'h{1<<r:x},32'h{v:08x});")
            if t in configs:
                r, v = configs[t]
                p.cp.append(f"cpi_reg(`RADR_CNT1_{r},{v},{dp});")
            else:
                p.cp.append(decode.cstep(dp))
        heavy.append(p.stop())
    native = []
    for lane in range(4):
        c = decode.NativeCalendar(f"pv_address{lane}")
        c.reg(2, 6, 2)
        c.reg(3, 13, 0xFE65)
        c.ins(4, wr5=1)
        c.reg(6, 8, 1)
        c.reg(7, 13, 0xFE85)
        c.ins(8, wr5=3)
        c.reg(10, 13, 0xFE75)
        c.reg(11, 6, 10)
        c.reg(12, 13, 0xFE65)
        c.ins(13, wr5=4)
        c.reg(15, 13, 0xFE75)
        for panel, start in enumerate(starts):
            for k in range(2):
                t = start + 24 * k + 15
                c.reg(t - 6, 5, (1 << (22 + lane)) + 512 + k + (8 if k else 0) - 2)
                c.ins(t - 5, wr2=0)
                for i in range(8 if k else 16):
                    c.ins(t + i, alu0=0, wr0=0, rd0=0, rd1=4 if k and i == 4 else 1)
            first = reductions[panel] + 16
            c.reg(first - 6, 7, (1 << (10 + lane)) + 64 + 16 * panel - 1)
            c.ins(first - 4, wr5=2)
            for a in range(16):
                c.ins(reductions[panel] + group_offsets[a] + 16,
                      alu1=0, wr3=2, rd3=2, rd4=3)
        native.append(c.program(end))
    tpu = NP("pv_tpu")
    tpu.boot()
    tpu.reg(16, 0xBFC0)
    tpu.reg(16, 0xBF80)
    for start in starts:
        for k in range(2):
            t = start + 24 * k
            tpu.pad(t + 5)
            for j in range(8):
                tpu.reg(16, (0xBFB0 if j == 0 else 0xFFB0) + j)
            for _ in range(5 if k else 9):
                tpu.reg(16, 0xFF90)
            tpu.reg(16, 0xBF90)
        tpu.pad(start + 58)
        tpu.reg(16, 0xBF80)
    tpu.ins(halt=True)
    routes = [("upu1.tx0", "udm.p0.mra"), ("upu3.tx0", "udm.p4.mra"), ("upu0.tx0", "udm.p5.mra")]
    for lane in range(4):
        routes += [
            (f"udm.p{8+lane}.mrd", f"tpu.ia{lane}"),
            (f"udm.p{lane}.mrd", f"tpu.ib{lane}"),
            (f"tpu.oc{lane}", f"udm.p{8+lane}.mwd"),
            (f"upu{4+lane}.tx0", f"udm.p{8+lane}.mwa"),
            (f"udm.p{12+lane}.mrd", f"upu{lane}.rx0"),
            (f"upu{lane}.tx1", f"udm.p{12+lane}.mwd"),
            (f"upu{4+lane}.tx1", f"udm.p{12+lane}.mwa"),
        ]
    parts = {
        "heavy": heavy,
        "native": native,
        "tpu": tpu,
        "routes": [(0, routes)],
        "end": end,
        "kind": "pv",
        "starts": starts,
        "reductions": reductions,
    }
    if return_parts:
        return parts
    return decode.render(
        heavy, native, tpu, routes_program(routes), decode.control(end + 80), "prefill-pv"
    )


def check_copy_pv(folder, tr, banks, ref, mode, budget):
    if mode == "copy":
        expected = [(b, a, v) for (b, a), v in private_copies(ref).items()]
        actual = [(r[1], r[2], r[3]) for r in tr["W"]]
    else:
        expected = [
            (*location("attn_out", m, j), ref["attn_out"][32 * m + j])
            for m in range(8)
            for j in range(32)
        ]
        actual = [(r[1], r[2], r[3]) for r in tr["W"] if r[1] < 4]
    amap = {(b, a): v for b, a, v in actual}
    diff = [(b, a, amap.get((b, a)), v) for b, a, v in expected if amap.get((b, a)) != v]
    gates = {
        "all_results": Counter(actual) == Counter(expected),
        "known": tr["END"][-1][1] == 0,
        "all_ports_ready": all(r[3] == 1 for r in tr["D"]),
    }
    if mode == "pv":
        gates.update(
            {
                "A96": sum(r[1] == 1 for r in tr["T"]) == 96,
                "B64": sum(r[2] == 1 for r in tr["T"]) == 64,
            }
        )
    report = {
        "result": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "difference_count": len(diff),
        "first_differences": diff[:12],
        "counts": [len(actual), len(expected)],
        "budget": budget,
        "hardware_verified": False,
    }
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return int(report["result"] != "PASS")


# ============================================================================
# 6. 完整程序合成与UASM排版
# ============================================================================


def control_id_returns(programs, end):
    requests = {0x17: [], 0x18: []}
    for unit, p in zip(range(4, 9), programs):
        for event in p.return_id_events:
            requests[0x17 if unit < 6 else 0x18].append(
                {
                    "unit": unit,
                    "earliest": event["start"] + 2,
                    "deadline": event["end"] - 5,
                    "id": event["return_id"],
                }
            )
    jobs = []
    for register, pending in requests.items():
        while pending:
            deadline = min(r["deadline"] for r in pending)
            group = [r for r in pending if r["earliest"] <= deadline]
            assert len({r["unit"] for r in group}) == len(group), "同核两个外层调用的ID窗口不能重叠"
            jobs.append(
                {
                    "register": register,
                    "earliest": max(r["earliest"] for r in group),
                    "deadline": deadline,
                    "values": {r["unit"]: r["id"] for r in group},
                }
            )
            pending = [r for r in pending if r not in group]
    used = set()
    for job in sorted(jobs, key=lambda j: j["deadline"]):
        at = job["deadline"]
        while at in used:
            at -= 1
        assert at >= job["earliest"], ("UCTL ID update window", job, at)
        job["time"] = at
        used.add(at)
    p = decode.control(120)
    p.rows = p.rows[:55]
    p.rows[2] = ("upu_medm_reg", [0, 0x17, f"32'h{2+(2<<10)+(2<<20):08x}"])
    p.rows[6] = ("upu_medm_reg", [0, 0x18, f"32'h{2+(2<<10)+(2<<20):08x}"])
    short_delay, ladder_start = 11, 64
    main_start = ladder_start + short_delay - 1
    p.op(b0=2, target=main_start)
    p.reg(2, 0x162)
    p.reg(3, 1)
    p.reg(2, 0x161)
    p.op(st=1, b0=1)
    p.reg(0, 0xFFFF0000)
    p.reg(2, 0x161)
    p.ins()
    p.op(st=1, b0=3)
    assert len(p.rows) == 64
    # 与Native短等待相同：CALL占首拍，共享NOP/RETN阶梯补足余下拍数。
    # 长等待返回前已把CNT0终点设为FFFF；短等待保持该配置，返回时未进位。
    for _ in range(short_delay - 2):
        p.ins()
    p.ins(st=1, b0=3)
    assert len(p.rows) == main_start
    ids, elapsed, calls = {u: 2 for u in range(3, 9)}, 56, []

    def at(time):
        nonlocal elapsed
        gap = time - elapsed
        assert gap >= 0, (elapsed, time)
        if gap >= 12:
            p.reg(0, (gap - 12) << 16)
            calls.append(len(p.rows))
            p.emit("upu_medm_opr", 1, 0, 2, 0, 56, 63, 63, *([7] * 12))
        elif gap >= 2:
            p.emit(
                "upu_medm_opr", 1, 0, 2, 0,
                ladder_start + short_delay - gap, 63, 63, *([7] * 12),
            )
        else:
            for _ in range(gap):
                p.ins()
        elapsed = time

    schedule = []
    for job in sorted(jobs, key=lambda j: j["time"]):
        at(job["time"])
        ids.update(job["values"])
        units = (3, 4, 5) if job["register"] == 0x17 else (6, 7, 8)
        value = sum(ids[u] << (10 * i) for i, u in enumerate(units))
        p.reg(job["register"], value)
        elapsed += 1
        schedule.append({"cycle": job["time"], "ids": job["values"]})
    at(end)
    p.emit("upu_medm_reg", 15, 15, 0)
    p.ins(halt=True)
    return p, schedule


def format_uasm(source):
    """按UASM模板排版；只改变空白和注释，不改变指令参数。"""
    rule = "// " + "=" * 76
    lines = [rule, "// 1. 环境与变量", rule, ""]
    in_task, pc, section = False, 0, 0
    roles = {
        "upu0": "QK乘加、partial读取与结果归约",
        "upu1": "A/Q地址供给与结果归约",
        "upu2": "参数/K地址供给与结果归约",
        "upu3": "B地址供给与结果归约",
        "native0": "UPU4：流地址、在线max和ES/P",
        "native1": "UPU5：流地址和ES/P",
        "native2": "UPU6：流地址和ES/P",
        "native3": "UPU7：流地址和ES/P",
        "tpu": "TPU：双B装载、连续16拍计算及排空",
        "dsw": "DSW：按阶段切换数据路由",
        "uctl": "UCTL：启动、Native外层ID返回及结束",
    }
    for line in source.splitlines():
        if line.startswith("integer z;"):
            lines.extend(("integer z;", "integer A0_CntMisc_cfg0_loop = 16'h0161;", ""))
            lines.extend((rule, "// 2. 程序", rule))
        elif line.startswith("task "):
            name = line.split()[1].rstrip(";")
            section += 1
            role = roles.get(name, roles.get(name.split("_")[0], name))
            kind = "CP控制" if "_cp_" in name else "DP操作" if "_dp_" in name else "控制与数据操作"
            lines.extend(
                (
                    "",
                    "// " + "-" * 76,
                    f"// 2.{section} {name}：{role}；{kind}",
                    "// " + "-" * 76,
                    "",
                    f"task {name};",
                    "    begin",
                )
            )
            in_task, pc = True, 0
        elif line == "end endtask":
            lines.extend(("    end", "endtask"))
            in_task = False
        elif in_task:
            match = re.fullmatch(r"(\w+)\((.*)\);", line)
            assert match, line
            name, arguments = match.groups()
            args = [a.strip() for a in arguments.split(",")]
            comment = f"PC {pc:04d}"
            if "`M10_BF" in args:
                comment += "：计数条件回跳"
            elif "`PCS_YES" in args:
                comment += "：CALL共享体"
            elif "`M00_RETN" in args:
                comment += "：返回"
            if name == "dpi_opr":
                lines.append(f"        {name}( // {comment}")
                groups = (
                    (0, 6, "TX及控制"),
                    (6, 10, "r31/r30/r29/r28"),
                    (10, 13, "G4"),
                    (13, 16, "G3"),
                    (16, 19, "G2"),
                    (19, 22, "G1"),
                    (22, 25, "G0"),
                )
                for start, stop, label in groups:
                    suffix = "," if stop < len(args) else ""
                    lines.append(f"            {', '.join(args[start:stop])}{suffix} // {label}")
                lines.append("        );")
            else:
                lines.append(f"        {name}({', '.join(args)}); // {comment}")
            pc += 1
        elif line == "initial begin":
            lines.extend(("", rule, "// 3. 装配与镜像补零", rule, "", "initial begin"))
        elif line.startswith("for(z="):
            match = re.fullmatch(r"for\(z=(\d+);z<1024;z=z\+1\)(.*);", line)
            assert match, line
            count, statement = match.groups()
            lines.extend(
                (
                    f"    for (z = {count}; z < 1024; z = z + 1) begin",
                    "        " + statement.replace(",", ", ") + ";",
                    "    end",
                )
            )
        elif line == "end":
            lines.append("end")
        else:
            lines.append("    " + line.replace("=$fopen", " = $fopen").replace(",", ", "))
    lines.extend(("", rule, "// EoF", rule))
    return "\n".join(lines) + "\n"


def compact_native_full(p):
    """重排等待后，选择同时满足8位根ID和1024字容量的既有压缩候选。"""
    failures = []
    for power in (0.5, 1, 1.5, 0):
        try:
            q = compact_native_two_level(p, outer_power=power)
        except AssertionError as error:
            if not any(
                message in str(error)
                for message in ("root IDs exceed 8 bits", "two-level words", "root and entry stubs overlap")
            ):
                raise
            failures.append((power, str(error)))
            continue
        if len(q.rows) < 1024:
            q.compact_profile["outer_power"] = power
            return q
        failures.append((power, len(q.rows)))
    raise AssertionError((p.name, "Native压缩候选均超容量", failures))


def build_full(scenario="regular"):
    parts = [
        build_projection(12, return_parts=True),
        build_attention(),
        build_pv(return_parts=True),
        build_projection(4, output="wo", return_parts=True),
    ]
    heavy = [HP() for _ in range(4)]
    for p in heavy:
        p.cp = p.cp[:2]
        p.dp = []
    native = [NP(f"prefill{u}") for u in range(4, 8)]
    tpu = NP("prefill_tpu")
    for p in [*native, tpu]:
        p.boot()
    route_events, stages = [], []
    for part in parts:
        offset = len(heavy[0].cp) - 2
        stages.append({"name": part["kind"], "offset": offset, "end": offset + part["end"]})
        for u, p in enumerate(part["heavy"]):
            assert len(p.cp) - 1 == part["end"], (part["kind"], u, len(p.cp), part["end"])
            mapping = {i: heavy[u].data(s) for i, s in enumerate(p.dp)}
            for line in p.cp[2:-1]:
                head, tail = line.rsplit(",", 1)
                heavy[u].cp.append(head + "," + str(mapping[int(tail[:-2])]) + ");")
        for dst, src in zip([*native, tpu], [*part["native"], part["tpu"]]):
            dst.rows.extend((n, a.copy()) for n, a in src.rows[2:-1])
            for _ in range(part["end"] - (len(src.rows) - 1)):
                dst.ins()
            assert len(dst.rows) == len(heavy[0].cp), (
                part["kind"],
                dst.name,
                len(dst.rows),
                len(heavy[0].cp),
            )
        for at, routes in part["routes"]:
            route_events.append((offset + at if offset == 0 or at else offset + 50, routes))
    body_end = len(heavy[0].cp)
    # 固定规模持续 ready 的调用，在全部末写退休后发布唯一完成记录。
    # 最终 checker 另核对全 RAM、全部真实写、FIFO 和 DONE 之后的静默。
    p = heavy[0]
    idle = p.data(dop(g0=(0, 5, 5), g3=(0, 5, 5)))
    p.cp.extend([decode.cstep(idle)] * 32)
    for r, v in ((0, (1 << 10) + 487), (1, 0), (9, 1), (10, 0)):
        p.reg(r, v)
    for _ in range(4):
        p.issue(dop(g0=(0, 5, 5), g3=(0, 5, 5)))
    p.issue(dop(tx0=1, tx1=4, g0=(0, 5, 5), g3=(0, 5, 5)))
    p.issue(dop(g0=(0, 5, 5), g3=(0, 5, 5)))
    finish = len(p.cp)
    for p in heavy:
        p.cp.extend([decode.cstep(p.data(dop()))] * (finish - len(p.cp)))
        p.stop()
    for p in [*native, tpu]:
        p.ins(halt=True)
    route_events.append((body_end + 50, [("upu0.tx0", "udm.p0.mwa"), ("upu0.tx1", "udm.p0.mwd")]))
    ds = decode.NativeTimeline("prefill_dsw")
    previous = [0] * 14
    for at, routes in route_events:
        ds.at(at)
        words = decode.route_words(routes)
        for i, v in enumerate(words):
            if v != previous[i]:
                ds.p.emit("dsw_medm_reg", 0, 16 + i, f"32'h{v:08x}")
                ds.time += 1
        previous = words
    ds.p.ins(halt=True)
    compiled_native = [compact_native_full(p) for p in native]
    compiled_tpu = compact_native_full(tpu)
    ctl, id_schedule = control_id_returns([*compiled_native, compiled_tpu], finish + 130)
    compiled_heavy = [compact_heavy(p, use_counted=True) for p in heavy]
    source, budget = decode.render(
        compiled_heavy, compiled_native, compiled_tpu, ds.p, ctl, "prefill-full"
    )
    source = source[source.index("integer z;") :]
    header = """// ============================================================================
//
// File: ah36_mha_prefill.v
//
// Description:
//     单UPT因果整数MHA Prefill；8 token、D_MODEL=32、2 head、HEAD_DIM=16、KV_MAX=32。
//     QKV/Wo：8-query双B长流、UDM双缓冲、四Heavy后台归约。
//     QK/max -> SUB/EQU/sum -> 真实DIV(8,sum)及逐项门控 -> TPU PV -> Wo。
//     P的8倍尺度保留到A/y，PV不除8；业务语义以同目录r0p3 C为准。
//     当前目标为软件模型持续ready的固定调用；指令镜像只装载一次。
//
// Revision:
//     2026-11-11 / ym+gpt-6-astra：装配加载交付原始输入；生成器仅由开发阶段显式调用。
//     r0p0 / 2026-10-28 / ym+gpt-6-astra：因果Prefill设备程序。
//     r0p1 / 2026-10-29 / ym+gpt-6-astra：CNT2循环与Native根程序ID回跳复用，保留原时序。
//     r0p2 / 2026-11-02 / ym+gpt-6-astra：QK/max与三核ES/P按query/head行重叠。
//     r0p3 / 2026-11-02 / ym+gpt-6-astra：仅计算因果有效QK，显式写屏蔽score零。
//     r0p4 / 2026-11-02 / ym+gpt-6-astra：V准备与后处理重叠，PV直读公开P，取消独立副本阶段。
//     r0p5 / 2026-11-02 / ym+gpt-6-astra：PV跳过因果全零块，归约只读实际生成的partial。
//
//     由ah36_mha_prefill_check.py生成；阶段、bank及实际验证见mapping。
//     CNT2循环不占CALL返回槽；Native外层ID和内层CALL的日历保持原时序。
//
// ============================================================================

"""
    budget.update(
        {
            "stages": stages,
            "body_end": body_end,
            "finish": finish,
            "native_reuse": [p.compact_profile for p in [*compiled_native, compiled_tpu]],
            "id_schedule": id_schedule,
            "heavy_outer_loops": [p.outer_loops for p in compiled_heavy],
            "attention_overlap": attention_schedule()["rows"],
            "qk_rows": qk_row_calendar(),
            "v_copy_jobs": v_copy_schedule()["jobs"],
            "P_input_layout": "public",
        }
    )
    source = format_uasm(source).replace("initial begin\n",
                                        "initial begin\n" + public_input_block(scenario), 1)
    return header + source, budget


# ============================================================================
# 7. 完整结果检查与软件模型执行
# ============================================================================


def formal_program():
    """公共检查直接读取正式程序；只计算阶段日历，不重新搜索压缩方案。"""
    source = (HERE / "ah36_mha_prefill.v").read_text()
    lengths = [int(value) for value in re.findall(r"for \(z = (\d+); z < 1024;", source)]
    if len(lengths) != 15 or any(not 0 < value <= 1024 for value in lengths):
        raise ValueError("正式 Prefill 镜像长度或容量不符")
    parts = [build_projection(12, return_parts=True), build_attention(),
             build_pv(return_parts=True), build_projection(4, output="wo", return_parts=True)]
    offset, stages = 0, []
    for part in parts:
        stages.append({"name": part["kind"], "offset": offset, "end": offset + part["end"]})
        offset += part["end"] - 2
    budget = {"mode": "prefill-full", "cp": lengths[:8:2], "dp": lengths[1:8:2],
              "native": lengths[8:], "stages": stages,
              "attention_overlap": attention_schedule()["rows"], "qk_rows": qk_row_calendar(),
              "v_copy_jobs": v_copy_schedule()["jobs"], "P_input_layout": "public"}
    return source, budget


def regression_statistics(report, tr, ref, actual):
    """公共回归只判业务结果和必要写回协议；内部观测保留为调试诊断。"""
    addresses = [location("y", *index) for index in coordinates(SHAPES["y"])]
    expected = dict(zip(addresses, ref["y"]))
    outputs = [r for r in tr["W"] if (r[1], r[2]) in expected]
    counts = Counter((r[1], r[2]) for r in outputs)
    required = Counter(addresses)
    extra = sum((counts-required).values())
    missing = sum((required-counts).values())
    values = defaultdict(list)
    for cycle, bank, address, value in outputs:
        values[bank, address].append(value)
    matched = sum(bool(values[p]) and values[p][0] == expected[p] for p in addresses)
    mismatched = sum(bool(values[p]) and values[p][0] != expected[p] for p in addresses)
    checks = {
        "model_completed": bool(tr["END"]) and tr["END"][-1][1] == 0,
        "write_protocol": report["gates"]["public_route_and_pairing"] is True,
        "final_y_addresses_and_count": bool(addresses) and not extra and not missing,
        "final_y_values": matched == len(addresses) and not mismatched,
    }
    for name in ("k_cache", "v_cache"):
        positions = [location(name, *index) for index in coordinates(SHAPES[name])]
        checks[name] = len(positions) == len(ref[name]) and all(
            b*1024+a < len(actual) and actual[b*1024+a] == value
            for (b, a), value in zip(positions, ref[name]))
    passed = all(checks.values())
    report["regression_gates"] = checks
    debug = report["gates"]
    report["debug_acceptance_status"] = (
        "FAIL" if any(value is False for value in debug.values())
        else "INCOMPLETE" if any(value is None for value in debug.values()) else "PASS")
    report["result"] = report["acceptance_status"] = "PASS" if passed else "FAIL"
    report["summary"] = {"bit_match": matched, "bit_mismatch": mismatched,
                         "extra_beats": extra, "missing_beats": missing,
                         "RESULT": report["result"]}
    cycles = [r[0] for r in outputs]
    end = max(cycles) if passed and cycles else None
    report["performance"] = {
        "upu_count": 8, "input_num": len(ref["x"]),
        "net_throughput": (max(cycles)-min(cycles))/(len(cycles)-1)
        if passed and len(cycles)>1 else None,
        "net_unit": "cyc/result", "e2e_start_cycle": 0, "e2e_end_cycle": end,
        "e2e_delay": end, "e2e_throughput": end/len(ref["x"]) if end is not None else None,
        "e2e_unit": "cyc/input", "scope": "public_clock0_to_last_y_write_request",
    }


def full_statistics(report, tr, ref, actual):
    """原始x为工作量，最终y写流为net；保留首B至末y含两端的计时。"""
    if report.get("validation_profile") == "regression":
        regression_statistics(report, tr, ref, actual)
        return
    addresses = [location("y", *index) for index in coordinates(SHAPES["y"])]
    address_set = set(addresses)
    outputs = [r for r in tr["W"] if (r[1], r[2]) in address_set]
    counts = Counter((r[1], r[2]) for r in outputs)
    required = Counter(addresses)
    matched = sum(b * 1024 + a < len(actual) and actual[b * 1024 + a] == value
                  for (b, a), value in zip(addresses, ref["y"]))
    cycles = [r[0] for r in outputs]
    extra = sum((counts - required).values())
    missing = sum((required - counts).values())
    passed = (report["result"] == "PASS" and all(report["gates"].values())
              and matched == len(addresses) and not extra and not missing)
    start = report["first_B"]
    end = max(cycles) if passed and cycles else None
    delay = end - start + 1 if end is not None and start is not None else None
    report["summary"] = {
        "bit_match": matched, "bit_mismatch": len(addresses) - matched,
        "extra_beats": extra, "missing_beats": missing,
        "RESULT": "PASS" if passed else "FAIL",
    }
    report["performance"] = {
        "upu_count": 8, "input_num": len(ref["x"]),
        "net_throughput": (max(cycles) - min(cycles)) / (len(cycles) - 1)
        if passed and len(cycles) > 1 else None,
        "net_unit": "cyc/result", "e2e_start_cycle": start,
        "e2e_end_cycle": end, "e2e_delay": delay,
        "e2e_throughput": delay / len(ref["x"]) if delay is not None else None,
        "e2e_unit": "cyc/input",
    }


def print_regression_report(folder, report, *, replay=False):
    performance, summary = report["performance"], report["summary"]
    print("ah36_mha_prefill：冻结整数MHA Prefill，单UPT业务回归")
    print(f"root           : {folder}")
    print("运行方式       : 存档重放，保留原运行身份，未重新仿真" if replay
          else "运行方式       : 公共.vrl产物的业务回归检查，不另起仿真")
    print("reference      : 独立整数C；最终y和KV缓存结果、地址/数量/写回配对")
    failed = [name for name, value in report["regression_gates"].items() if not value]
    if failed:
        print("ERROR: 业务回归检查失败：" + ", ".join(failed))
    debug_failed = [name for name, value in report["gates"].items() if value is False]
    unobserved = report.get("unobserved_checks", [])
    print(f"调试诊断       : 未观测{len(unobserved)}项、已观测失败{len(debug_failed)}项；保留报告明细，不作为回归门槛")
    print("\n=== PERFORMANCE (Heavy / UPT0) ===")
    print(f"upu count      : {performance['upu_count']}")
    print("核型与分工     : 4 Heavy + 4 Native；另有1 TPU，不计入UPU数量")
    print(f"input num      : {performance['input_num']} (原始x，8 token × 32元素)")
    net = performance["net_throughput"]
    print(f"net throughput : {net:.4g} cyc/result (最终y写请求平均间隔)" if net is not None
          else "net throughput : N/A")
    end, delay = performance["e2e_end_cycle"], performance["e2e_delay"]
    print("e2e start      : 0 (公共模型时钟原点)")
    print(f"e2e end        : {end if end is not None else 'N/A'} (末次y业务写请求，公共cyc)")
    print(f"e2e delay      : {str(delay)+' cycles' if delay is not None else 'N/A'}")
    throughput = performance["e2e_throughput"]
    print(f"e2e throughput : {throughput:.4g} cyc/input (e2e delay / input num)" if throughput is not None
          else "e2e throughput : N/A")
    print("\n=== SUMMARY ===")
    for field in ("bit_match", "bit_mismatch", "extra_beats", "missing_beats", "RESULT"):
        print(f"{field:14}: {summary[field]}")


def print_full_report(folder, report, *, replay=False):
    if report.get("validation_profile") == "regression":
        print_regression_report(folder, report, replay=replay)
        return
    performance, summary = report["performance"], report["summary"]
    print("ah36_mha_prefill：冻结整数MHA Prefill，单UPT完整检查")
    print(f"root           : {folder}")
    print("运行方式       : 存档重放，保留原运行身份，未重新仿真" if replay else
          "运行方式       : 公共.vrl产物检查，不另起仿真" if report.get("entry") == "public_vrl"
          else "运行方式       : 本次独立软件模型运行")
    print("reference      : 独立整数C；bitmatch统计最终y写请求，原完整验收保留"
          if report.get("entry") == "public_vrl" else
          "reference      : 独立整数C；bitmatch统计最终y，原完整检查项全部保留")
    failed = [name for name, value in report["gates"].items() if value is False]
    unobserved = report.get("unobserved_checks", [])
    print(f"完整检查项     : {len(report['gates']) - len(failed) - len(unobserved)}/{len(report['gates'])}")
    if unobserved:
        print(f"未观测检查项   : {len(unobserved)}，原验收保留；完整验收未完成")
        print("公共请求比较   : " + report["request_result"])
        print("最终y写口周期  : " + str(report["request_last_y_port"]) + "（公共日志原始cyc，非RAM内部采样）")
    if failed:
        print("ERROR: full-chain validation failed")
        print("失败检查项     : " + ", ".join(failed[:8]))
    elif summary["RESULT"] == "FAIL" and not unobserved:
        print("ERROR: final y validation failed")
    print("\n=== PERFORMANCE (Heavy / UPT0) ===")
    print(f"upu count      : {performance['upu_count']}")
    print("核型与分工     : 4 Heavy + 4 Native；另有1 TPU，不计入UPU数量")
    print(f"input num      : {performance['input_num']} (原始x，8 token × 32元素)")
    net = performance["net_throughput"]
    print(f"net throughput : {net:.4g} cyc/result (最终y业务写回平均间隔)"
          if net is not None else "net throughput : N/A")
    start, end, delay = (performance[k] for k in ("e2e_start_cycle", "e2e_end_cycle", "e2e_delay"))
    print(f"e2e start      : {start if start is not None else 'N/A'} (首个TPU B接受，首尾均计入)")
    print(f"e2e end        : {end if end is not None else 'N/A'} (最后y业务写回)")
    print(f"e2e delay      : {str(delay) + ' cycles' if delay is not None else 'N/A'}")
    throughput = performance["e2e_throughput"]
    print(f"e2e throughput : {throughput:.4g} cyc/input (e2e delay / input num)"
          if throughput is not None else "e2e throughput : N/A")
    print("\n=== SUMMARY ===")
    for field in ("bit_match", "bit_mismatch", "extra_beats", "missing_beats", "RESULT"):
        print(f"{field:14}: {summary[field]}")


def replay_program(source):
    """旧存档比较保留计算程序，只忽略本轮增加的主机输入装载块。"""
    source = re.sub(rb"(?ms)^    // BEGIN DELIVERED_INPUTS\n.*?^    // END DELIVERED_INPUTS\n",
                    b"", source)
    source = source.replace("//     2026-11-11 / ym+gpt-6-astra：装配加载交付原始输入；生成器仅由开发阶段显式调用。\n".encode("utf-8"), b"")
    marker = b"// UASM_PREPARE: app/aihot/ah36_mha_prefill/ah36_mha_prefill_check.py\n"
    return source.replace(marker, b"")


def replay_full(folder):
    """只读重排已保存的完整报告和轨迹，不重判为本次模型验收。"""
    folder = folder.expanduser().resolve()
    report = json.loads((folder / "report.json").read_text())
    ref = json.loads((folder / "reference.json").read_text())
    if (replay_program((folder / "program.v").read_bytes()) !=
            replay_program((HERE / "ah36_mha_prefill.v").read_bytes())
            or len(ref["x"]) != 256 or len(ref["y"]) != 256
            or report["budget"]["mode"] != "prefill-full"):
        raise ValueError("存档的程序或规模与当前Prefill正式入口不符")
    if report.get("entry") == "public_vrl":
        print_full_report(folder, report, replay=True)
        return int(report["summary"]["RESULT"] != "PASS")
    actual = []
    for line in (folder / "run/out/mha_final_memory.txt").read_text().splitlines():
        word = line.split()[2]
        actual.append(None if re.search("[xz]", word, re.I) else int(word, 16))
    full_statistics(report, decode.parse_trace(folder), ref, actual)
    print_full_report(folder, report, replay=True)
    return int(report["summary"]["RESULT"] != "PASS")


def check_full(folder, tr, banks, ref, budget, *, actual=None, public_run=None):
    expected = [row.copy() for row in banks]
    public = []
    for name in (
        "q",
        "k_cache",
        "v_cache",
        "scaled_score",
        "max_score",
        "score_work",
        "sum",
        "normalized_score",
        "attn_out",
        "y",
    ):
        for i, index in enumerate(coordinates(SHAPES[name])):
            b, a = location(name, *index)
            expected[b][a] = ref[name][i]
            if name not in ("k_cache", "v_cache") or index[1] < 8:
                public.append((b, a, ref[name][i]))
    copies = private_copies(ref, include_p=False)
    for (b, a), v in copies.items():
        expected[b][a] = v
    raw = []
    for kind, panels, chunks in (("qkv", 12, 8), ("pv", 4, 2), ("wo", 4, 8)):
        for panel in range(panels):
            for k in range(chunks):
                for t in range(2):
                    for m in range(8):
                        for lane in range(4):
                            if kind == "pv" and k == 1 and m < 4:
                                continue
                            j = 8 * (panel % 4) + 4 * t + lane
                            if kind == "qkv":
                                w = ref[("wq", "wk", "wv")[panel // 4]]
                                value = (
                                    sum(
                                        ref["x"][32 * m + 4 * k + r] * w[32 * (4 * k + r) + j]
                                        for r in range(4)
                                    )
                                    & MASK
                                )
                            elif kind == "wo":
                                value = (
                                    sum(
                                        ref["attn_out"][32 * m + 4 * k + r]
                                        * ref["wo"][32 * (4 * k + r) + j]
                                        for r in range(4)
                                    )
                                    & MASK
                                )
                            else:
                                h, s = divmod(panel, 2)
                                d = 8 * s + 4 * t + lane
                                value = (
                                    sum(
                                        ref["normalized_score"][16 * m + 8 * h + 4 * k + r]
                                        * ref["v_cache"][512 * h + 16 * (4 * k + r) + d]
                                        for r in range(4)
                                    )
                                    & MASK
                                )
                            b = (12 if kind == "pv" else 8 + 4 * (panel % 2)) + lane
                            a = 512 + chunks * (8 * t + m) + k
                            raw.append((b, a, value))
                            expected[b][a] = value
    expected[0][487] = 1
    writes = [(r[1], r[2], r[3]) for r in tr["W"]]
    real_raw = [r for r in writes if r[0] >= 8 and r[1] is not None and 512 <= r[1] < 640]
    other = [r for r in writes if not (r[0] >= 8 and r[1] is not None and 512 <= r[1] < 640)]
    wanted_other = public + [(b, a, v) for (b, a), v in copies.items()] + [(0, 487, 1)]
    if actual is None:
        actual = []
        for line in (folder / "run/out/mha_final_memory.txt").read_text().splitlines():
            value = line.split()[2]
            actual.append(None if re.search("[xz]", value, re.I) else int(value, 16))
    flat = [v for row in expected for v in row]
    done = [r[0] for r in tr["W"] if r[1:4] == [0, 487, 1]]
    gates = {
        "all_RAM": actual == flat,
        "all_public_and_copy_writes": Counter(other) == Counter(wanted_other),
        "all_raw_partial_writes": real_raw == raw,
        "TPU_A2144": sum(r[1] == 1 for r in tr["T"]) == 2144,
        "TPU_B1088": sum(r[2] == 1 for r in tr["T"]) == 1088,
        "known": tr["END"][-1][1] == 0,
        "all_ports_ready": all(r[3] == 1 for r in tr["D"]),
        "unique_DONE": len(done) == 1,
        "final_FIFO_quiet": bool(tr["F"]) and all(v == 0 for v in tr["F"][-1][1:]),
    }
    if done:
        gates["quiet_after_DONE"] = all(r[0] <= done[0] for r in tr["R"] + tr["W"])
    attention_rows = []
    for row in range(16):
        max_times = [r[0] for r in tr["W"] if r[1:3] == [0, 448 + row]]
        max_reads = [r[0] for r in tr["R"] if r[1:3] == [0, 448 + row]]
        work_times = [
            r[0]
            for r in tr["W"]
            if r[1] == 0 and r[2] is not None and 320 + 8 * row <= r[2] < 328 + 8 * row
        ]
        p_addresses = {location("normalized_score", row // 2, row % 2, n) for n in range(8)}
        p_times = [r[0] for r in tr["W"] if (r[1], r[2]) in p_addresses]
        attention_rows.append(
            {
                "query": row // 2,
                "head": row % 2,
                "max_write": min(max_times) if max_times else None,
                "max_read": min(max_reads) if max_reads else None,
                "first_work": min(work_times) if work_times else None,
                "last_P": max(p_times) if p_times else None,
            }
        )
    last_max = max(
        (r["max_write"] for r in attention_rows if r["max_write"] is not None), default=-1
    )
    overlap_rows = sum(
        r["first_work"] is not None and r["first_work"] < last_max for r in attention_rows
    )
    gates["row_max_before_post_read"] = all(
        r["max_write"] is not None
        and r["max_read"] is not None
        and r["max_write"] < r["max_read"]
        for r in attention_rows
    )
    gates["QK_ES_overlap"] = overlap_rows > 0
    attn_offset = next(s["offset"] for s in budget["stages"] if s["name"] == "attention")
    post_inputs = []
    for row in budget["attention_overlap"]:
        r, port = row["row"], 2 * (5 + row["worker"])
        e = r % 4
        values = [(row["base"] + 3 + 2 * e, ref["max_score"][r])]
        values += [(at, ref["scaled_score"][8 * r + n] if n <= r // 2 else MASK)
                   for n, at in enumerate(row["es"])]
        values += [(at, ref["score_work"][8 * r + n]) for n, at in enumerate(row["P"])]
        post_inputs += [(attn_offset + at + 55, port, value & MASK) for at, value in values]
    post_ends = {port: max(t for t, p, _ in post_inputs if p == port) for port in (10, 12, 14)}
    received_post = [(r[0], r[1], r[2]) for r in tr["D"]
                     if r[1] in post_ends and attn_offset + 49 <= r[0] <= post_ends[r[1]]]
    gates["ES_P_input_stream"] = Counter(received_post) == Counter(post_inputs)
    expected_packets = sorted(post_inputs, key=lambda row: (row[1], row[0]))
    received_packets = sorted(received_post, key=lambda row: (row[1], row[0]))
    packet_offsets = (sorted({a[0] - e[0] for a, e in zip(received_packets, expected_packets)})
                      if [(p, v) for _, p, v in received_packets] == [(p, v) for _, p, v in expected_packets]
                      else None)
    qk_gates, qk_stats = qk_execution_checks(tr, budget)
    gates.update(qk_gates)
    v_times = [r[0] for r in tr["W"] if (r[1], r[2]) in copies]
    last_p = max((r["last_P"] for r in attention_rows if r["last_P"] is not None), default=-1)
    pv_stage = next(s for s in budget["stages"] if s["name"] == "pv")
    pv_b = [r[0] for r in tr["T"] if r[2] == 1 and pv_stage["offset"] + 49 <= r[0] < pv_stage["end"] + 49]
    gates["V_copy_ES_overlap"] = bool(v_times) and min(v_times) < last_p
    gates["PV_after_P_V_ready"] = bool(v_times) and bool(pv_b) and min(pv_b) > max(max(v_times), last_p)
    stamps = {}
    for name in ("q", "k_cache", "v_cache", "attn_out", "y"):
        addresses = {
            location(name, *index)
            for index in coordinates(SHAPES[name])
            if name not in ("k_cache", "v_cache") or index[1] < 8
        }
        tt = [r[0] for r in tr["W"] if (r[1], r[2]) in addresses]
        stamps[name] = [min(tt), max(tt)] if tt else []
    bfirst = next((r[0] for r in tr["T"] if r[2] == 1), None)
    if public_run is not None:
        for name in ("all_RAM", "TPU_A2144", "TPU_B1088", "known", "all_ports_ready",
                     "final_FIFO_quiet", "QK_MAC_count", "PV_after_P_V_ready", "quiet_after_DONE"):
            gates[name] = None
        gates["public_route_and_pairing"] = not public_run["observation"]["errors"]
        gates["request_memory_image"] = actual == flat
        gates["request_quiet_after_done"] = bool(done) and all(r[0] <= done[0] for r in tr["R"] + tr["W"])
    report = {
        "result": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "clocks": stamps,
        "first_B": bfirst,
        "DONE": done,
        "first_RAM_difference": next(
            ((i // 1024, i % 1024, a, e) for i, (a, e) in enumerate(zip(actual, flat)) if a != e),
            None,
        ),
        "write_counts": {"raw": len(real_raw), "other": len(other)},
        "attention_rows": attention_rows,
        "overlap_rows": overlap_rows,
        "qk_execution": qk_stats,
        "layout_ready": {"V_first": min(v_times) if v_times else None,
                         "V_last": max(v_times) if v_times else None,
                         "P_last": last_p, "PV_first_B": min(pv_b) if pv_b else None},
        "budget": budget,
        "hardware_verified": False,
    }
    if public_run is not None:
        report["entry"] = "public_vrl"
        report["validation_profile"] = "regression"
        report["model"] = public_run["model"]
        report["model_sha256"] = public_run["model_sha256"]
        report["observation"] = public_run["observation"]
        report["unobserved_checks"] = [name for name, value in gates.items() if value is None]
        report["request_result"] = "PASS" if all(value for value in gates.values() if value is not None) else "FAIL"
        report["acceptance_status"] = "INCOMPLETE" if report["request_result"] == "PASS" else "FAIL"
        report["request_last_y_port"] = max(stamps["y"]) if stamps["y"] else None
        report["request_memory_difference"] = report.pop("first_RAM_difference")
        report["ES_P_packet_cycle_offsets"] = packet_offsets
    full_statistics(report, tr, ref, actual)
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print_full_report(folder, report)
    return int(report["summary"]["RESULT"] != "PASS")


def watch_memory(banks, ref):
    expected = [row.copy() for row in banks]
    for name in (
        "q",
        "k_cache",
        "v_cache",
        "scaled_score",
        "max_score",
        "score_work",
        "sum",
        "normalized_score",
        "attn_out",
        "y",
    ):
        for i, index in enumerate(coordinates(SHAPES[name])):
            b, a = location(name, *index)
            expected[b][a] = ref[name][i]
    for (b, a), value in private_copies(ref, include_p=False).items():
        expected[b][a] = value
    expected[0][487] = 1
    return expected


def run_model(folder, source, banks, model, expected=None):
    write(folder / "program.v", source)
    with tempfile.TemporaryDirectory(prefix="codex_ah27_", dir="/tmp") as temp:
        work = Path(temp)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir()
        common = (ROOT / "hw/test/upc/upc_common.v").read_text()
        for name in set(re.findall(r'"(\./run/in/[^"]+)"', common)):
            write(work / name, "0\n" * 1024)
        wrapper = "module UASM_run;\ninteger i,j,k; reg [31:0] cp_instr; reg [75:0] dp_instr; reg [159:0] dsw_instr;\n"
        for path in (
            ROOT / "hw/test/u2chip/u2chip_configure.v",
            ROOT / "hw/test/u2chip/u2chip_common.v",
            ROOT / "sw/design/uasm/UASM_lib.v",
            folder / "program.v",
        ):
            wrapper += f'`include "{path}"\n'
        write(work / "wrapper.v", wrapper + "endmodule\n")
        execute(
            [
                "/usr/bin/iverilog",
                "-g2012",
                "-DAH27_EXTERNAL_INPUTS",
                "-I",
                ROOT,
                "-o",
                work / "uasm.vvp",
                work / "wrapper.v",
            ],
            work,
            folder / "assemble.log",
        )
        execute(["/usr/bin/vvp", work / "uasm.vvp"], work, folder / "uasm.log")
        for b in range(16):
            prog_hex.put(work, "udm", banks[b], upt=0, index=b)
        if expected is not None:
            write(
                work / "run/in/prefill_expected_writes.txt",
                "".join(
                    f"{b} {a} {expected[b][a]:08x}\n"
                    for b in range(16)
                    for a in range(1024)
                    if not (b >= 8 and 512 <= a < 640)
                ),
            )
        shutil.copytree(work / "run/in", folder / "run/in")
        observer = decode.OBSERVER_SOURCE
        if expected is not None:
            observer = observer.replace(
                "static int cycle=-1, failed=0;",
                "static int cycle=-1, failed=0;\nstatic unsigned expected_ram[16][1024]; static unsigned char watched[16][1024];",
            )
            observer = observer.replace(
                'clk=handle("tb_upc_top.DUT.clk");',
                'FILE *expected_file=fopen("run/in/prefill_expected_writes.txt","r"); if(!expected_file)exit(2);\n'
                'int eb,ea; unsigned ev; while(fscanf(expected_file,"%d %d %x",&eb,&ea,&ev)==3){expected_ram[eb][ea]=ev;watched[eb][ea]=1;} fclose(expected_file);\n'
                'clk=handle("tb_upc_top.DUT.clk");',
            )
            observer = observer.replace(
                'fprintf(trace,"W %d %d",cycle,b);',
                "unsigned aa=value(wa[b]),vv=value(wd[b]); if(aa<1024&&watched[b][aa]&&vv!=expected_ram[b][aa]){\n"
                'failed=1;fprintf(trace,"FAIL_WRITE %d %x %x %08x %08x\\n",cycle,b,aa,vv,expected_ram[b][aa]);\n'
                'vpi_printf("PREFILL_FAIL_WRITE cycle=%d bank=%d addr=%u actual=%08x expected=%08x\\n",cycle,b,aa,vv,expected_ram[b][aa]);vpi_control(vpiFinish,1);return 0;}\n'
                'fprintf(trace,"W %d %d",cycle,b);',
            )
        write(folder / "observer.c", observer)
        execute(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-misleading-indentation",
                "-shared",
                "-fPIC",
                "-I/usr/include/iverilog",
                folder / "observer.c",
                "-o",
                folder / "observer.vpi",
            ],
            folder,
            folder / "observer_build.log",
        )
        try:
            command = [str(x) for x in ["/usr/bin/vvp", "-M", folder, "-m", "observer", model]]
            process = subprocess.run(
                command,
                cwd=work,
                env=dict(os.environ, IVERILOG_DUMPER="none"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=3600,
            )
            (folder / "model.log").write_bytes(
                ("+ " + shlex.join(command) + "\ncwd: " + str(work) + "\n").encode()
                + process.stdout
            )
            if process.returncode:
                raise RuntimeError(f"model failed {process.returncode}: {folder/'model.log'}")
        finally:
            shutil.copytree(work / "run/out", folder / "run/out")
    return decode.parse_trace(folder)


def check_probe(folder, tr, banks):
    ports = {p: [(r[0], r[2]) for r in tr["D"] if r[1] == p and r[3] == 1] for p in range(74)}
    expected = []
    for lane in range(4):
        expected.append(
            [
                sum(banks[r][m] * banks[4 + r][4 * (m // 8) + lane] for r in range(4)) & MASK
                for m in range(16)
            ]
        )
    actual = [[v for _, v in ports[8 + 2 * l]] for l in range(4)]
    aa = [r[0] for r in tr["T"] if r[1] == 1]
    bb = [(r[0], r[6], r[7]) for r in tr["T"] if r[2] == 1]
    report = {
        "result": "PASS" if actual == expected and len(aa) == 16 and len(bb) == 8 else "FAIL",
        "A": aa,
        "B": bb,
        "expected": expected,
        "actual": actual,
        "output_cycles": [[t for t, _ in ports[8 + 2 * l]] for l in range(4)],
        "read_A": ports[26],
        "read_B": ports[38],
        "known": tr["END"][-1][1] == 0,
        "hardware_verified": False,
    }
    write(folder / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return int(report["result"] != "PASS")


# ============================================================================
# 8. 命令行入口
# ============================================================================


def public_input_block(scenario):
    return decode.render_public_inputs(HERE.name, scenario, fixture(scenario), "AH27_EXTERNAL_INPUTS")


def prepare_public(assembly_root, scenario):
    """开发阶段为所选场景生成自包含 .v。"""
    case_source = HERE / f"{HERE.name}.v"
    before, after = decode.public_program_parts(case_source.read_text(encoding="utf-8"))
    target = assembly_root.resolve() / "app/aihot" / HERE.name / case_source.name
    write(target, before + public_input_block(scenario) + after)


def public_artifacts():
    """公共入口已完成装配和仿真；检查器只读取同次输入及公共日志。"""
    public_root = Path.cwd().resolve()
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError("公共模型日志不属于本次运行目录")
    console = log.read_text(encoding="utf-8")
    if (">> Simulation Start" not in console or ">> Simulation End" not in console
            or re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                         console, re.I)):
        raise ValueError("公共模型没有正常完成，或输入装载失败")
    if not re.search(r"^\+ .*\.vrl\s*$", console, re.M):
        raise ValueError("本次日志没有公共 .vrl 执行记录")
    if not re.search(r"^-case\s*:\s*" + re.escape(HERE.name) + r"(?:_fp32)?\s*$", console, re.M):
        raise ValueError("公共仿真日志对应其他用例")
    metadata = json.loads((public_root / f"run/in/{HERE.name}_inputs.json").read_text())
    if metadata["case"] != HERE.name:
        raise ValueError("公共输入与用例不匹配")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder = _scratch(stamp + "-public-" + metadata["scenario"])
    folder.mkdir(parents=True)
    shutil.copytree(public_root / "run/in", folder / "run/in")
    (folder / "run/out").mkdir()
    for pattern in ("dsw_di*.log", "dsw_do*.log", "upu*_inst.log",
                    "dsw_inst.log", "tpu_inst.log", "uctl_inst.log", "uctl_port.log"):
        for path in (public_root / "run/out").glob(pattern):
            shutil.copy2(path, folder / "run/out" / path.name)
    shutil.copy2(log, folder / "simulation.log")
    for name in (HERE.name + ".v", HERE.name + ".c", HERE.name + "_check.py"):
        shutil.copy2(HERE / name, folder / name)
    banks = []
    for bank in range(16):
        words = prog_hex.words(folder, "udm", upt=0, index=bank)
        if len(words) != 1024 or any(re.search("[xz]", value, re.I) for value in words):
            raise ValueError(f"bank{bank} 原始输入不完整")
        banks.append([int(value, 16) for value in words])
    model = Path(re.findall(r"^\+ (.*\.vrl)\s*$", console, re.M)[-1])
    if not model.is_absolute():
        model = public_root / model
    metadata.update({"entry": "run_all.py -sim", "public_root": str(public_root),
                     "model": str(model.resolve()), "model_sha256": sha(model),
                     "hardware_verified": False})
    write(folder / "inputs.json", json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print("RUN_DIR:", folder, flush=True)
    return folder, banks, metadata


def public_trace(folder, banks):
    """按公共 DI、已执行路由和已记录 DO 检查请求；不冒充 RAM/FIFO 内部采样。"""
    errors = []
    def rows(name):
        path = folder / "run/out" / name
        result = []
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if any(re.search("[xz]", word, re.I) for word in fields):
                raise ValueError(f"公共日志含未知值：{name}")
            result.append(fields)
        if [int(row[0]) for row in result] != list(range(len(result))):
            raise ValueError(f"公共日志周期不连续：{name}")
        return result
    di = [[[int(f[1]), int(f[2], 16), int(f[3])] for f in rows(f"dsw_di{p}.log")]
          for p in range(38)]
    instructions = rows("dsw_inst.log")
    if any(len(values) != len(instructions) for values in di):
        raise ValueError("公共端口日志和指令日志不属于同一个完整运行")
    route, routes = 0, []
    for fields in instructions:
        cycle, word = int(fields[0]), int(fields[2], 16)
        destination = (word >> 32) & 31
        if not word >> 63 and (word >> 37) & 31 == 0 and 16 <= destination < 30:
            shift = 32 * (destination - 16)
            updated = (route & ~(MASK << shift)) | ((word & MASK) << shift)
            route = updated
        routes.append(route)
    observed = {}
    for path in (folder / "run/out").glob("dsw_do*.log"):
        port = int(path.stem[6:])
        observed[port] = [[int(f[1]), int(f[2], 16), int(f[3])] for f in rows(path.name)]
        if len(observed[port]) != len(routes):
            raise ValueError(f"{path.name} 未覆盖完整运行")
    tr = defaultdict(list)
    route_errors, blocked, zero_mask = [], [], []
    for cycle, route in enumerate(routes):
        for port in range(74):
            selection = (route >> (6 * port)) & 63
            valid, value, _ = di[selection - 1][cycle] if 1 <= selection <= 38 else (0, 0, 1)
            ready = None
            if port in observed:
                actual = observed[port][cycle]
                if (actual[0] != valid or (valid and actual[1] != value)):
                    route_errors.append([cycle, port, actual, [valid, value]])
                ready = actual[2]
            if not valid:
                continue
            if ready is not None and ready != 1:
                blocked.append([cycle, port])
            tr["D"].append([cycle, port, value, ready])
    if route_errors:
        errors.append("已记录 DO 与公共 DI/执行路由不一致")
    if blocked:
        errors.append("出现非持续就绪事务，不能使用本例持续 ready 的请求检查")
    ports = {port: {row[0]: row[2] for row in tr["D"] if row[1] == port} for port in range(74)}
    request_memory = [row.copy() for row in banks]
    for port in range(16):
        addresses, data = ports[24 + 3 * port], ports[25 + 3 * port]
        if not addresses.keys() <= data.keys():
            errors.append(f"UDM p{port} 存在没有同拍数据的写地址")
        for cycle in sorted(addresses.keys() & data.keys()):
            address = addresses[cycle]
            mask, mode, offset = (address >> 10) & 65535, (address >> 26) & 3, address & 1023
            if not mask:
                zero_mask.append([cycle, port, address, data[cycle]])
                continue
            if mode != 0 or mask & (mask - 1):
                errors.append(f"UDM p{port} 出现本例未约定的写地址 {address:08x}")
                continue
            bank = mask.bit_length() - 1
            tr["W"].append([cycle, bank, offset, data[cycle]])
        for cycle, address in ports[26 + 3 * port].items():
            mask, mode = (address >> 10) & 65535, (address >> 26) & 3
            if mode == 2:
                mask = 1 << port
            for bank in range(16):
                if mask & (1 << bank):
                    tr["R"].append([cycle, bank, address & 1023])
    tr["W"].sort()
    tr["R"].sort()
    for cycle, bank, address, value in tr["W"]:
        request_memory[bank][address] = value
    pc_rows = [rows(f"upu{u}_inst.log") for u in range(8)]
    pc_rows += [rows(name + "_inst.log") for name in ("tpu", "dsw", "uctl")]
    if any(len(records) != len(routes) for records in pc_rows):
        raise ValueError("公共 PC 日志未覆盖同次完整运行")
    tr["P"] = [[cycle] + [int(records[cycle][1]) for records in pc_rows] for cycle in range(len(routes))]
    tr["END"] = [[len(routes) - 1, 0]]
    observation = {"source": "公共 DI/DO 日志及已执行 DSW 路由；W/R 为请求，非物理 RAM 采样",
                   "clock": "公共 TB 原始 cyc 编号，不转换为历史 VPI 采样周期",
                   "errors": errors, "route_mismatches": route_errors[:12],
                   "blocked_transactions": blocked[:12],
                   "zero_bank_mask_words": zero_mask, "unlogged_DO_ready": None,
                   "observed_DO": sorted(observed), "model_cycles": len(routes),
                   "route_comparison_pass": not route_errors and not blocked}
    return tr, [value for row in request_memory for value in row], observation


# FP32 主机验证，沿用 2026-11-12 的输入、混合参考与误差界。
# 该入口只检查主机数值模型。
FP32_U = 2.0 ** -24
FP32_SHAPES = ((16, 64, 4, 16), (8, 32, 2, 16), (4, 64, 4, 16), (12, 32, 4, 8))
FP32_PTR = ctypes.POINTER(ctypes.c_uint32)


def fp32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fp32_number(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", x))[0]


def fp32_f32(x: float) -> float:
    return fp32_number(fp32_bits(x))


def fp32_signed(x: int) -> int:
    return x - (1 << 32) if x >> 31 else x


def fp32_write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fp32_fixture(shape: tuple[int, int, int, int], mode: str, seed: int = 20261112) -> dict:
    s, d, h, hd = shape
    rng = random.Random(seed)
    sizes = {"x": s*d, "wq": d*d, "wk": d*d, "wv": d*d, "wo": d*d}
    data = {}
    for kind, (name, size) in enumerate(sizes.items()):
        scale = 0.25 if name == "x" else 0.0625
        values = [scale * (2*((i*17 + i//d*7 + kind*3) % 31)/30 - 1) for i in range(size)]
        if mode == "random":
            values = [rng.uniform(-scale, scale) for _ in range(size)]
        elif mode == "zero" and name == "x":
            values = [0.0] * size
        elif mode == "ties" and name == "x":
            values = values[:d] * s
        data[name] = [fp32_bits(x) for x in values]
    kv = 32
    # 正常有限哨兵：头、槽、维度与K/V区分，尾部必须逐字保持。
    for kind, name in enumerate(("k_cache", "v_cache")):
        data[name] = [fp32_bits((-1 if i % 2 else 1)*(2 + kind + i/8192)) for i in range(h*kv*hd)]
    return {"shape": [s, d, h, hd], "kv_max": kv,
            "score_scale": fp32_bits((1.125 if mode == "random" else 1)/math.sqrt(hd)),
            "fractions": [12, 13, 12, 13] if mode == "random" else [13, 14, 13, 14],
            "mode": mode, "seed": seed, "data": data}


def fp32_validate_shape(f: dict) -> None:
    s, d, h, hd = f["shape"]
    if h not in (2, 4) or hd < 8 or hd % 4 or d != h*hd or d % 16 or s < 4 or s % 4:
        raise ValueError("形状不满足S/D/Dh对齐与头数合同")
    if f["kv_max"] < s or s*d > 1024 or d*hd > 1024 or f["kv_max"]*hd > 1024 or 64+s*hd+s > 1024:
        raise ValueError("形状超过当前单bank布局容量")
    if any(not 0 <= x <= 20 for x in f["fractions"]):
        raise ValueError("小数位必须为0..20")
    if not 0 < fp32_number(f["score_scale"]) < math.inf:
        raise ValueError("score_scale必须为有限正值")
    expected = {"x": s*d, "wq": d*d, "wk": d*d, "wv": d*d, "wo": d*d,
                "k_cache": h*f["kv_max"]*hd, "v_cache": h*f["kv_max"]*hd}
    for name, size in expected.items():
        if len(f["data"][name]) != size or any(not 0 <= x <= MASK for x in f["data"][name]):
            raise ValueError(f"{name}长度或位型非法")


def fp32_quantize(values: list[int], fraction: int) -> list[int]:
    """独立宿主RNE；不调用设备位型技巧。binary32缩放在double中精确。"""
    result = []
    for word in values:
        scaled = math.ldexp(fp32_number(word), fraction)
        if not math.isfinite(scaled) or abs(scaled) > 2**22:
            raise ValueError("超出偏置量化支持范围")
        result.append(round(scaled))
    return result


def fp32_gamma(n: int) -> float:
    return n*FP32_U/(1-n*FP32_U)


def fp32_error_bounds(f: dict) -> dict:
    """在运行数值参考/设备之前，仅根据原始输入幅值推导。

    FP32乘加独立RNE；SFU负输入范围[-80,0]内按Q23范围缩减、
    32段Q30三次多项式和最终RNE传播，保守相对界2e-6。
    标准C expf按相对误差<=2u，另在本次实际输入上独立核查该条件。
    当前证书不覆盖SFU的极小数flush/超范围路径，不能靠放宽容差通过。
    """
    fp32_validate_shape(f)
    s, d, _, hd = f["shape"]
    fx, fw, fa, fo = f["fractions"]
    data = f["data"]
    vmax = {k: max(map(lambda w: abs(fp32_number(w)), data[k])) for k in ("x", "wq", "wk", "wv", "wo")}
    if any(not math.isfinite(v) for v in vmax.values()):
        raise ValueError("输入必须有限")
    ea, ew = 2**(-fx-1), 2**(-fw-1)
    q_error, ref_max, model_max, overflow = {}, {}, {}, {}
    qa = fp32_quantize(data["x"], fx)
    for name in ("wq", "wk", "wv"):
        qw = fp32_quantize(data[name], fw)
        overflow[name] = d*max(map(abs, qa))*max(map(abs, qw))
        exact = d*vmax["x"]*vmax[name]
        quant = d*(vmax["x"]+ea)*(vmax[name]+ew)
        ref_max[name] = (1+fp32_gamma(2*d))*exact
        model_max[name] = (1+FP32_U)*quant
        q_error[name] = d*(vmax["x"]*ew + vmax[name]*ea + ea*ew) + FP32_U*quant + fp32_gamma(2*d)*exact
    qr, kr, vr = (ref_max[k] for k in ("wq", "wk", "wv"))
    qm, km, vm = (model_max[k] for k in ("wq", "wk", "wv"))
    eq, ek, ev = (q_error[k] for k in ("wq", "wk", "wv"))
    scale = fp32_number(f["score_scale"])
    dot_error = hd*(qr*ek+kr*eq+eq*ek) + fp32_gamma(2*hd)*hd*(qr*kr+qm*km)
    score_error = scale*(dot_error + FP32_U*(1+fp32_gamma(2*hd))*hd*(qr*kr+qm*km))
    score_max = scale*(1+FP32_U)*(1+fp32_gamma(2*hd))*hd*max(qr*kr, qm*km)
    delta_error = 2*score_error + 4*FP32_U*score_max
    delta_limit = 2*score_max*(1+FP32_U)
    if delta_limit > 80:
        raise ValueError("输入推导的EXP范围超过[-80,0]数值证书；需单独推导范围，不能放宽容差")
    exp_relative = math.expm1(delta_error) + math.exp(delta_error)*(2e-6+2*FP32_U)/(1-2*FP32_U)
    if exp_relative >= 1:
        raise ValueError("当前幅值无法建立Softmax相对误差界")
    p_l1 = 2*exp_relative/(1-exp_relative) + 2*(fp32_gamma(s)+FP32_U)/(1-fp32_gamma(s))
    p_norm = (1+FP32_U)/(1-fp32_gamma(s))
    attn_error = p_norm*ev + vr*p_l1 + fp32_gamma(2*s)*p_norm*(vm+vr)
    attn_ref_max = (1+fp32_gamma(2*s))*p_norm*vr
    attn_model_max = (1+fp32_gamma(2*s))*p_norm*vm
    wo = vmax["wo"]
    eaa, ewo = 2**(-fa-1), 2**(-fo-1)
    max_wo = max(map(abs, fp32_quantize(data["wo"], fo)))
    max_qa = math.ceil(math.ldexp(attn_model_max, fa)+0.5)
    if math.ldexp(attn_model_max, fa) > 2**22:
        raise ValueError("A的输入推导幅值超过量化范围")
    overflow["wo"] = d*max_qa*max_wo
    if any(v > 0x7fffffff for v in overflow.values()):
        raise ValueError("整数TPU任意前缀的充分安全界超过INT32_MAX")
    y_error = d*attn_error*wo + d*(attn_model_max*ewo+wo*eaa+eaa*ewo)
    y_error += FP32_U*d*(attn_model_max+eaa)*(wo+ewo) + fp32_gamma(2*d)*d*attn_ref_max*wo
    return {"k_cache": q_error["wk"], "v_cache": q_error["wv"], "y": y_error,
            "attention": attn_error, "score": score_error,
            "exp_abs_input_bound": delta_limit, "exp_relative_bound": 2e-6,
            "standard_expf_relative_assumption": 2*FP32_U,
            "integer_prefix_abs_bound": overflow,
            "computed_from": "原始FP32输入幅值、形状、小数位；计算参考前推导"}


class Fp32AluResult(ctypes.Structure):
    _fields_ = [("y", ctypes.c_uint32), ("stat", ctypes.c_uint32)]


def fp32_build_models(folder: Path):
    cm = ROOT/"app/c_model"
    common = ["/usr/bin/gcc", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
    commands = [common + ["-I", str(cm/"include"), str(HERE/"ah36_mha_prefill_cmodel.c")]
                + [str(cm/"src"/n) for n in ("alu_int.c", "alu_ieee.c", "alu_rtl_fp.c", "alu_sfu.c")]
                + ["-lm", "-o", str(folder/"hybrid.so")],
                common + [str(HERE/"ah36_mha_prefill.c"), "-lm", "-o", str(folder/"standard.so")]]
    for i, cmd in enumerate(commands):
        with (folder/f"build_{i}.log").open("w", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    lib, standard = ctypes.CDLL(str(folder/"hybrid.so")), ctypes.CDLL(str(folder/"standard.so"))
    lib.mha_prefill_hybrid_cmodel.argtypes = [FP32_PTR]*8 + [ctypes.c_int]*4 + [ctypes.c_uint32] + [ctypes.c_int]*4
    lib.mha_prefill_hybrid_cmodel.restype = ctypes.c_int
    standard.mha_prefill_fp32.argtypes = [FP32_PTR]*8 + [ctypes.c_int]*4 + [ctypes.c_float]
    standard.mha_prefill_fp32.restype = None
    lib.ah36_mha_prefill_cmodel_status.restype = ctypes.c_uint32
    for name in ("f32_to_fixed_model", "fixed_to_f32_model"):
        fn = getattr(lib, "ah27_"+name)
        fn.argtypes, fn.restype = [FP32_PTR, FP32_PTR, ctypes.c_int, ctypes.c_int], ctypes.c_int
    for name in ("alu_fadd", "alu_fsub", "alu_fmul", "alu_fdiv"):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int], Fp32AluResult
    lib.alu_sfu_alg.argtypes, lib.alu_sfu_alg.restype = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int], Fp32AluResult
    return lib, standard


def fp32_invoke(lib, f: dict, *, standard: bool = False) -> tuple[int, dict]:
    s, d, h, _ = f["shape"]
    arrays = [(ctypes.c_uint32*len(f["data"][k]))(*f["data"][k]) for k in
              ("x", "wq", "wk", "wv", "wo", "k_cache", "v_cache")]
    arrays.append((ctypes.c_uint32*(s*d))(*([0x7fc00000]*(s*d))))
    if standard:
        lib.mha_prefill_fp32(*arrays, s, d, h, f["kv_max"], fp32_number(f["score_scale"]))
        status = 0
    else:
        status = lib.mha_prefill_hybrid_cmodel(*arrays, s, d, h, f["kv_max"], f["score_scale"], *f["fractions"])
        if status != lib.ah36_mha_prefill_cmodel_status():
            raise AssertionError("返回值与cmodel状态不一致")
    return status, {k: list(v) for k, v in zip(("k_cache", "v_cache", "y"), arrays[-3:])}


def fp32_tiled_oracle(lib, f: dict) -> dict:
    """独立瓦片投影+按头/反向query遍历的Attention；不读取cmodel输出。"""
    s, d, h, hd = f["shape"]
    kv = f["kv_max"]
    fx, fw, fa, fo = f["fractions"]
    data = f["data"]
    add = lambda a, b: lib.alu_fadd(a, b, 0).y
    mul = lambda a, b: lib.alu_fmul(a, b, 0).y
    qa = fp32_quantize(data["x"], fx)

    def project(a, weights, frac_a, frac_w):
        qw, result = fp32_quantize(weights, frac_w), [0]*(s*d)
        for nt in range(0, d, 4):
            for mt in range(0, s, 4):
                acc = [[0]*4 for _ in range(4)]
                for kt in range(0, d, 4):
                    for row in range(4):
                        for col in range(4):
                            acc[row][col] += sum(a[(mt+row)*d+kt+j]*qw[(kt+j)*d+nt+col] for j in range(4))
                for row in range(4):
                    for col in range(4):
                        if not -(1<<31) <= acc[row][col] < 1<<31:
                            raise ValueError("瓦片整数累计溢出")
                        result[(mt+row)*d+nt+col] = fp32_bits(math.ldexp(acc[row][col], -frac_a-frac_w))
        return result

    q, k, v = [project(qa, data[name], fx, fw) for name in ("wq", "wk", "wv")]
    attn = [0]*(s*d)
    for head in range(h):
        for row in reversed(range(s)):
            score = []
            for key in range(row+1):
                acc = 0
                for j in range(hd):
                    acc = add(acc, mul(q[row*d+head*hd+j], k[key*d+head*hd+j]))
                score.append(mul(acc, f["score_scale"]))
            mx = max(score, key=fp32_number)
            exp = [lib.alu_sfu_alg(3, lib.alu_fsub(x, mx, 0).y, 0).y for x in score]
            total = 0
            for x in exp:
                total = add(total, x)
            p = [lib.alu_fdiv(x, total, 0).y for x in exp]
            for j in range(hd):
                acc = 0
                for key, prob in enumerate(p):
                    acc = add(acc, mul(prob, v[key*d+head*hd+j]))
                attn[row*d+head*hd+j] = acc
    result = {"y": project(fp32_quantize(attn, fa), data["wo"], fa, fo)}
    for name, source in (("k_cache", k), ("v_cache", v)):
        cache = data[name].copy()
        for head in range(h):
            for row in range(s):
                cache[(head*kv+row)*hd:(head*kv+row+1)*hd] = source[row*d+head*hd:row*d+(head+1)*hd]
        result[name] = cache
    return result


def fp32_standard_expf_check(f: dict) -> float:
    """用宿主FP32乘加单独重建标准C的EXP实参，核查本次libm误差假设。"""
    s, d, h, hd = f["shape"]
    data = {k: list(map(fp32_number, v)) for k, v in f["data"].items()}
    qk = []
    for w in ("wq", "wk"):
        result = []
        for row in range(s):
            for col in range(d):
                acc = 0.0
                for j in range(d):
                    acc = fp32_f32(acc+fp32_f32(data["x"][row*d+j]*data[w][j*d+col]))
                result.append(acc)
        qk.append(result)
    expf = ctypes.CDLL("libm.so.6").expf
    expf.argtypes, expf.restype = [ctypes.c_float], ctypes.c_float
    maximum = 0.0
    for row in range(s):
        for head in range(h):
            score = []
            for key in range(row+1):
                acc = 0.0
                for j in range(hd):
                    acc = fp32_f32(acc+fp32_f32(qk[0][row*d+head*hd+j]*qk[1][key*d+head*hd+j]))
                score.append(fp32_f32(acc*fp32_number(f["score_scale"])))
            mx = max(score)
            for x in score:
                delta = fp32_f32(x-mx)
                truth = math.exp(delta)
                maximum = max(maximum, abs(expf(delta)-truth)/truth)
    if maximum > 2*FP32_U:
        raise AssertionError("本次标准C expf不满足误差推导假设")
    return maximum


def fp32_compare(f: dict, actual: dict, expected: dict, standard: dict, bound: dict) -> dict:
    errors, differences = {}, {}
    s, _, h, hd = f["shape"]
    kv = f["kv_max"]
    for name in ("y", "k_cache", "v_cache"):
        if len(actual[name]) != len(expected[name]):
            raise AssertionError(f"{name}缺项或额外项")
        mismatches = [(i, a, b) for i, (a, b) in enumerate(zip(actual[name], expected[name])) if a != b]
        differences[name] = len(mismatches)
        if mismatches:
            raise AssertionError(f"{name}逐位不一致: {mismatches[:3]}")
        absolute = [abs(fp32_number(a)-fp32_number(b)) for a, b in zip(actual[name], standard[name])]
        if any(not math.isfinite(x) or x > bound[name] for x in absolute):
            raise AssertionError(f"{name}超出输入推导误差界")
        errors[name] = max(absolute)
    for name in ("k_cache", "v_cache"):
        for head in range(h):
            lo, hi = (head*kv+s)*hd, (head+1)*kv*hd
            if actual[name][lo:hi] != f["data"][name][lo:hi]:
                raise AssertionError("未更新缓存尾部被改写")
    return {"bit_differences": differences, "max_abs_error_vs_standard_C": errors}


def fp32_conversion_checks(lib) -> dict:
    checks = {}
    for frac in (0, 13, 20):
        values = [fp32_bits(math.ldexp(x, -frac)) for x in (-4194304, -65535, -3.5, -2.5, -0.5, 0, 0.5, 1.5, 2.5, 4194304)]
        source, out = (ctypes.c_uint32*len(values))(*values), (ctypes.c_uint32*len(values))()
        status = lib.ah27_f32_to_fixed_model(source, out, len(values), frac)
        checks[f"quantize_rne_{frac}"] = status == 0 and list(out) == [x&MASK for x in fp32_quantize(values, frac)]
    words = [0, 1, MASK, 0x7fffffff, 0x80000000, 0x12345678, 65535, 65536]
    for frac in (0, 26, 40):
        source, out = (ctypes.c_uint32*len(words))(*words), (ctypes.c_uint32*len(words))()
        status = lib.ah27_fixed_to_f32_model(source, out, len(words), frac)
        checks[f"restore_{frac}"] = status == 0 and list(out) == [fp32_bits(math.ldexp(fp32_signed(w), -frac)) for w in words]
    if not all(checks.values()):
        raise AssertionError(checks)
    return checks


def fp32_host_suite() -> int:
    if sys.platform != "linux" or Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        raise RuntimeError("请使用Ubuntu-26.04的/usr/bin/python3")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder = _scratch("hybrid-host-"+stamp)
    folder.mkdir(parents=True, exist_ok=False)
    print("RUN_DIR:", folder, flush=True)
    lib, std = fp32_build_models(folder)
    reports = []
    conversions = fp32_conversion_checks(lib)
    for shape in FP32_SHAPES:
        for mode in ("regular", "random", "zero", "ties"):
            f = fp32_fixture(shape, mode)
            bound = fp32_error_bounds(f)
            status, actual = fp32_invoke(lib, f)
            if status:
                raise AssertionError(f"混合模型拒绝正常输入: {shape}/{mode}/{status}")
            expected = fp32_tiled_oracle(lib, f)
            _, standard = fp32_invoke(std, f, standard=True)
            exp_error = fp32_standard_expf_check(f)
            result = fp32_compare(f, actual, expected, standard, bound)
            reports.append({"shape": list(shape), "scenario": mode, "fractions": f["fractions"],
                            "score_scale": f["score_scale"], "result": "PASS", **result,
                            "bounds": bound, "standard_expf_max_relative_error": exp_error})
            print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
    negative = {}
    for name, change in (("bad_fraction", lambda f: f.update(fractions=[21, 14, 13, 14])),
                         ("bad_shape", lambda f: f.update(shape=[3, 64, 4, 16])),
                         ("integer_overflow", lambda f: f["data"].update(x=[fp32_bits(1)]*1024, wq=[fp32_bits(1)]*4096)),
                         ("quantize_range", lambda f: f["data"]["x"].__setitem__(0, fp32_bits(1024)))):
        f = fp32_fixture(FP32_SHAPES[0], "regular")
        change(f)
        status, _ = fp32_invoke(lib, f)
        negative[name] = status != 0
    f = fp32_fixture(FP32_SHAPES[0], "random")
    bound = fp32_error_bounds(f)
    _, actual = fp32_invoke(lib, f)
    _, standard = fp32_invoke(std, f, standard=True)
    for name in ("wrong_value", "missing_value", "cache_tail"):
        corrupt = {k: v.copy() for k, v in actual.items()}
        if name == "wrong_value":
            corrupt["y"][0] ^= 1
        elif name == "missing_value":
            corrupt["y"].pop()
        else:
            corrupt["k_cache"][f["shape"][0]*f["shape"][3]] ^= 1
        try:
            fp32_compare(f, corrupt, actual, standard, bound)
            negative[name] = False
        except AssertionError:
            negative[name] = True
    result = "PASS" if all(negative.values()) else "FAIL"
    fp32_write_json(folder/"report.json", {"result": result, "scope": "主机数值模型，不是设备验收",
                                    "conversion": conversions, "negative": negative, "cases": reports})
    print(json.dumps({"result": result, "host_cases": len(reports), "negative": negative, "run": str(folder)}, ensure_ascii=False), flush=True)
    return int(result != "PASS")


def release_ref_bitmatch():
    """Release replay has no .v. Bitmatch run/out/ref_out.hex against a sim data log."""
    out = ROOT / "run" / "out"
    ref = []
    for text in (out / "ref_out.hex").read_text(encoding="utf-8", errors="replace").split():
        try:
            ref.append(int(text, 16))
        except ValueError:
            continue
    def words(path):
        got = []
        if not path.is_file():
            return got
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.split()
            if len(fields) < 4 or fields[1] != "1" or fields[3] != "1":
                continue
            try:
                got.append(int(fields[2], 16))
            except ValueError:
                continue
        return got
    found = False
    for path in sorted(out.glob("dsw_d*.log")):
        got = words(path)
        if len(got) < len(ref) or not ref:
            continue
        for index in range(len(got) - len(ref) + 1):
            if got[index:index + len(ref)] == ref:
                found = True
                break
        if found:
            break
    match = len(ref) if found else 0
    mismatch = 0 if found else len(ref)
    print("=== SUMMARY ===")
    print(f"bit_match     : {match}")
    print(f"bit_mismatch  : {mismatch}")
    print(f"extra_beats   : 0")
    print(f"missing_beats : {0 if found else len(ref)}")
    print("RESULT        : PASS" if found else "RESULT        : FAIL")
    print(f"input num      : {len(ref)}")
    print(f"ref_out.hex    : {len(ref)} words")
    return 0 if found else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cmodel-only", action="store_true", help="新FP32混合模型主机数值检查，不装配或仿真")
    p.add_argument(
        "--mode",
        choices=["tpu", "partial", "panel", "projection", "qk", "post", "copy", "pv", "wo", "full"],
        default="full",
    )
    p.add_argument("--scenario", default="regular")
    p.add_argument("--model", type=Path, help="显式复用历史Icarus模型；默认只检查公共.vrl产物")
    p.add_argument("--assembly-root", type=Path, help="开发时显式生成交付原始输入，不启动装配或仿真")
    p.add_argument("--panels", type=int, default=2)
    p.add_argument("--batches", type=int, choices=[1, 2, 3, 4], default=4)
    p.add_argument("--rows", type=int, choices=range(1, 17), default=16)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--replay", type=Path, help="只读重放完整运行目录的报告与轨迹，不装配或仿真")
    args = p.parse_args()
    if (args.model is None and not args.generate and not args.replay
            and not args.assembly_root and not args.cmodel_only
            and not (HERE / "ah36_mha_prefill.v").is_file()):
        return release_ref_bitmatch()
    assert sys.platform == "linux" and sys.executable == "/usr/bin/python3"
    if args.cmodel_only:
        if args.generate or args.assembly_root or args.replay or args.model or args.mode != "full":
            p.error("--cmodel-only不能与历史设备运行、生成或重放组合")
        return fp32_host_suite()
    if args.assembly_root:
        prepare_public(args.assembly_root, args.scenario)
        return 0
    if args.replay:
        if args.generate or args.mode != "full":
            p.error("--replay仅支持完整存档，不能与--generate组合")
        return replay_full(args.replay)
    if args.generate:
        if args.mode != "full":
            p.error("--generate 只发布完整 Prefill 程序")
        source, budget = build_full(args.scenario)
        write(HERE / "ah36_mha_prefill.v", source)
        print(json.dumps({k: v for k, v in budget.items() if k != "id_schedule"}), flush=True)
        return 0
    if args.model is None:
        if args.mode != "full":
            p.error("公共入口只检查正式完整程序；历史阶段运行须显式指定--model")
        folder, banks, metadata = public_artifacts()
        source, budget = formal_program()
        write(folder / "program.v", source)
        ref = cref(folder, banks)
        tr, actual, observation = public_trace(folder, banks)
        metadata["observation"] = observation
        return check_full(folder, tr, banks, ref, budget, actual=actual, public_run=metadata)
    assert args.model.is_file(), args.model
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder = (
        _scratch(f"{stamp}-{args.mode}-{args.scenario}")
    )
    folder.mkdir(parents=True)
    print("RUN_DIR:", folder, flush=True)
    banks = fixture(args.scenario)
    if args.mode == "full":
        source, budget = build_full()
        formal = HERE / "ah36_mha_prefill.v"
        assert (
            formal.is_file() and decode.public_program_parts(formal.read_text(encoding="utf-8"))
            == decode.public_program_parts(source)
        ), "先使用 --generate 更新正式 .v，再运行完整验收"
        source = formal.read_text()
        ref = cref(folder, banks)
    elif args.mode in ("qk", "post", "copy", "pv", "wo"):
        if args.mode == "post":
            source, budget = build_post(args.batches)
        elif args.mode == "qk":
            source, budget = build_qk(args.rows)
        elif args.mode == "copy":
            source, budget = build_copy()
        elif args.mode == "pv":
            source, budget = build_pv()
        else:
            source, budget = build_projection(4, output="wo")
        ref = cref(folder, banks)
        if args.mode in ("copy", "qk"):
            seed_qkv(banks, ref)
        if args.mode == "post":
            for name in ("scaled_score", "max_score"):
                for i, index in enumerate(coordinates(SHAPES[name])):
                    b, a = location(name, *index)
                    banks[b][a] = ref[name][i]
        if args.mode == "copy":
            for i, index in enumerate(coordinates(SHAPES["normalized_score"])):
                b, a = location("normalized_score", *index)
                banks[b][a] = ref["normalized_score"][i]
        elif args.mode == "pv":
            for (b, a), v in private_copies(ref, include_p=False).items():
                banks[b][a] = v
            for i, index in enumerate(coordinates(SHAPES["normalized_score"])):
                b, a = location("normalized_score", *index)
                banks[b][a] = ref["normalized_score"][i]
        elif args.mode == "wo":
            for i, index in enumerate(coordinates(SHAPES["attn_out"])):
                b, a = location("attn_out", *index)
                banks[b][a] = ref["attn_out"][i]
    else:
        source, budget = (
            build_projection(args.panels)
            if args.mode == "projection"
            else build_probe() if args.mode == "tpu" else build_partial(reduce=args.mode == "panel")
        )
    write(folder / "budget.json", json.dumps(budget, indent=2) + "\n")
    write(
        folder / "model.json",
        json.dumps(
            {
                "path": str(args.model),
                "origin": "existing Decode model with UPU7 image loader; unchanged",
            },
            indent=2,
        )
        + "\n",
    )
    tr = run_model(
        folder, source, banks, args.model, watch_memory(banks, ref) if args.mode == "full" else None
    )
    if args.mode == "full":
        return check_full(folder, tr, banks, ref, budget)
    if args.mode == "post":
        return check_attention(folder, tr, banks, ref, budget)
    if args.mode == "qk":
        return check_qk(folder, tr, banks, ref, budget)
    if args.mode in ("copy", "pv"):
        return check_copy_pv(folder, tr, banks, ref, args.mode, budget)
    if args.mode in ("projection", "wo"):
        return check_projection(folder, tr, banks, budget)
    return (
        check_probe(folder, tr, banks)
        if args.mode == "tpu"
        else check_partial(folder, tr, banks, args.mode == "panel")
    )


if __name__ == "__main__":
    raise SystemExit(main())

# ============================================================================
# EoF
# ============================================================================
