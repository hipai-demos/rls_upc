#!/usr/bin/env python3
"""AH34 默认档的标准检查入口：从本轮 init、写请求与独立 UDM 回读检查 AH34。

修订 2026-12-07：内置夹具、部署参考与端口检查逻辑，不再依赖 part/。
"""

from __future__ import annotations

import argparse
import ctypes as ct
from itertools import accumulate
from pathlib import Path
import random
import subprocess
import sys
import tempfile


CASE = Path(__file__).resolve().parent
ROOT = next(p for p in CASE.parents if (p / "run_all.py").is_file())
PREFILL = CASE.parent / "aih28_mla_prefill"
sys.path.insert(0, str(PREFILL))
from ah28_mla_prefill_check import (Arithmetic, RoutedTrace, f32_bits, fp32, i32,  # noqa: E402
                                    load_alu_primitives)

sys.path.insert(0, str(ROOT / "run/scripts"))
from checker_lib import alu_count_from_cores, format_alu_count, format_per_alu_ii  # noqa: E402


CASE_NAME = "ah34_mla_decode_fp32"
B = 4
CAPACITY = 32
HISTORY = 31
UPTS = range(B)
HEADS = range(4)
WEIGHTS = {
    "Wdkv": (64, 16, 7), "Wuk": (16, 64, 5), "Wuv": (16, 48, 7),
    "Wdq": (64, 24, 11), "Wuq": (24, 64, 11), "Wqr": (24, 32, 13),
    "Wkr": (64, 8, 9), "Wo": (48, 64, 7),
}
# K, N, weight base, C base, activation fraction.
PROJECTIONS = {
    "down": (64, 12, 0, 0, 13), "qup": (24, 24, 192, 12, 10),
    "absorb": (16, 16, 336, 36, 7), "expand": (16, 12, 400, 52, 10),
    "out": (48, 16, 448, 64, 6),
}
EPOCH = 1
CACHE_BANK = 12
APPEND = HISTORY * 24
Y_BASE = 640
MASK = (1 << 32) - 1


def udm(bank, offset):
    if not (0 <= bank < 16 and 0 <= offset < 1024):
        raise ValueError((bank, offset))
    return (1 << (10 + bank)) | offset


def multi(bank, count, offset=0):
    return 0x0C000000 | (((1 << count) - 1) << (10 + bank)) | offset


def fixed(word, fraction):
    value = round(fp32(word) * (1 << fraction))
    if abs(value) > (1 << 22):
        raise ValueError("AH34 激活超出量化范围")
    return value & MASK


def unquantize(value, fraction):
    return f32_bits(i32(value & MASK) / (1 << fraction))


def fixture(seed=None):
    """默认输入沿 C 夹具，另可生成同形状的确定性随机输入。"""
    rng = random.Random(seed)
    if seed is None:
        xs = [(i % 17 - 8) * 0.0625 for i in range(256)]
        weights = {name: [(i % m - m // 2) * 0.03125 for i in range(k * n)]
                   for name, (k, n, m) in WEIGHTS.items()}
        ckv = [((3 * i + 1) % 13 - 6) * 0.0625 for i in range(4 * 32 * 16)]
        kr = [((5 * i + 2) % 11 - 5) * 0.0625 for i in range(4 * 32 * 8)]
    else:
        def values(count, bound):
            return [rng.uniform(-bound, bound) for _ in range(count)]
        xs = values(256, 0.5)
        weights = {name: values(k * n, 0.25) for name, (k, n, _) in WEIGHTS.items()}
        ckv = values(4 * 32 * 16, 0.45)
        kr = values(4 * 32 * 8, 0.45)

    libm = ct.CDLL("libm.so.6")
    for name, argc in (("powf", 2), ("sinf", 1), ("cosf", 1), ("sqrtf", 1)):
        call = getattr(libm, name)
        call.argtypes = [ct.c_float] * argc
        call.restype = ct.c_float
    angles = [ct.c_float((HISTORY + u) * libm.powf(10000., -p / 4)).value
              for u in UPTS for p in range(4)]
    data = dict(weights, X=xs, ckv=ckv, kr=kr,
                q_gamma=[1. + i % 3 * 0.125 for i in range(24)],
                kv_gamma=[1. + i % 5 * 0.0625 for i in range(16)],
                cos=[libm.cosf(a) for a in angles],
                sin=[libm.sinf(a) for a in angles],
                scale=[1. / libm.sqrtf(24.)], eps=[1e-6])
    return {name: list(map(f32_bits, values)) for name, values in data.items()}


def output_columns(role, upt):
    if role == "down":
        return ([("Wdkv", i) for i in range(16)]
                + [("Wdq", i) for i in range(24)]
                + [("Wkr", i) for i in range(8)])[12 * upt:12 * (upt + 1)]
    if role == "qup":
        return ([("Wuq", 16 * upt + d) for d in range(16)]
                + [("Wqr", 8 * upt + d) for d in range(8)])
    if role == "expand":
        return [("Wuv", 12 * upt + d) for d in range(12)]
    if role == "out":
        return [("Wo", 16 * upt + d) for d in range(16)]
    raise ValueError(role)


def weight_rows(data, role, upt):
    k, _, _, _, _ = PROJECTIONS[role]
    if role == "absorb":
        return [[fixed(data["Wuk"][c * 64 + 16 * upt + d], 14) for c in range(16)]
                for d in range(k)]
    cols = output_columns(role, upt)
    return [[fixed(data[name][d * WEIGHTS[name][1] + j], 14) for name, j in cols]
            for d in range(k)]


def input_memory(data, u):
    mem = {b: [0xA5000000 + 1024 * b + i for i in range(1024)] for b in range(16)}
    mem[0][640:656] = [EPOCH, B, CAPACITY, *([HISTORY] * B), *([0] * 9)]
    mem[2][640:704] = data["X"][64 * u:64 * (u + 1)]
    mem[2][704:720] = data["kv_gamma"]
    mem[2][720:744] = data["q_gamma"]
    mem[2][744:748] = data["cos"][4 * u:4 * u + 4]
    mem[2][748:752] = data["sin"][4 * u:4 * u + 4]
    for n in range(CAPACITY):
        slot = CAPACITY * u + n
        mem[CACHE_BANK][24 * n:24 * (n + 1)] = (
            data["ckv"][16 * slot:16 * (slot + 1)] + data["kr"][8 * slot:8 * (slot + 1)])
    for role, (k, n, base, _, _) in PROJECTIONS.items():
        for i, row in enumerate(weight_rows(data, role, u)):
            for j in range(n):
                mem[4 + i % 4][base + j // 4 * k + i // 4 * 4 + j % 4] = row[j]
    return mem


class CModelInputs(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_uint32)) for name in (
        "X", "Wdkv", "Wuk", "Wuv", "Wdq", "Wuq", "Wqr", "Wkr", "Wo",
        "q_gamma", "kv_gamma", "cosv", "sinv", "ckv", "kr",
    )] + [("eps", ct.c_uint32), ("scale", ct.c_uint32)]


class CModelOutputs(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_uint32)) for name in (
        "y", "ckv", "kr", "qa", "qr", "p", "lat",
    )]


def load_cmodel(folder):
    model = ROOT / "app/c_model"
    sources = [CASE / "ah34_mla_decode_cmodel.c"] + [
        model / "src" / name for name in ("alu_int.c", "alu_ieee.c", "alu_rtl_fp.c", "alu_sfu.c")
    ]
    library = folder / "ah34_cmodel.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-shared", "-fPIC", "-I", str(model / "include"),
                    *(str(src) for src in sources), "-lm", "-o", str(library)], check=True)
    fn = ct.CDLL(str(library)).ah34_mla_decode_cmodel
    fn.argtypes = [ct.POINTER(CModelInputs), ct.POINTER(CModelOutputs)]
    fn.restype = ct.c_int
    return fn


def deployment(cmodel_fn, data):
    buf = {k: (ct.c_uint32 * len(v))(*v) for k, v in data.items() if k not in ("eps", "scale")}
    inp = CModelInputs(
        buf["X"], buf["Wdkv"], buf["Wuk"], buf["Wuv"], buf["Wdq"], buf["Wuq"],
        buf["Wqr"], buf["Wkr"], buf["Wo"], buf["q_gamma"], buf["kv_gamma"],
        buf["cos"], buf["sin"], buf["ckv"], buf["kr"], data["eps"][0], data["scale"][0],
    )
    y = (ct.c_uint32 * (B * 64))()
    ckv = (ct.c_uint32 * (B * 16))()
    kr = (ct.c_uint32 * (B * 8))()
    qa = (ct.c_uint32 * (B * 4 * 16))()
    qr = (ct.c_uint32 * (B * 4 * 8))()
    p = (ct.c_uint32 * (B * 4 * 32))()
    lat = (ct.c_uint32 * (B * 4 * 16))()
    out = CModelOutputs(y, ckv, kr, qa, qr, p, lat)
    if cmodel_fn(ct.byref(inp), ct.byref(out)) != 0:
        raise ValueError("AH34 cmodel 返回错误或量化/累加溢出")
    return [dict(
        ckv=list(ckv[16 * b:16 * (b + 1)]),
        kr=list(kr[8 * b:8 * (b + 1)]),
        qa=[list(qa[(4 * b + h) * 16:(4 * b + h + 1) * 16]) for h in HEADS],
        qr=[list(qr[(4 * b + h) * 8:(4 * b + h + 1) * 8]) for h in HEADS],
        p=[list(p[(4 * b + h) * 32:(4 * b + h + 1) * 32]) for h in HEADS],
        lat=[list(lat[(4 * b + h) * 16:(4 * b + h + 1) * 16]) for h in HEADS],
        y=list(y[64 * b:64 * (b + 1)]),
    ) for b in UPTS]


def standard_c(folder, data):
    c_float_p = ct.POINTER(ct.c_float)

    class Shape(ct.Structure):
        _fields_ = [(name, ct.c_int) for name in ("B", "KV_max", "kv_len", "D", "Dcq",
                    "Dckv", "H", "Dh", "Dr", "Dv")] + [
                        ("norm_eps", ct.c_float), ("softmax_scale", ct.c_float)]

    class Weights(ct.Structure):
        _fields_ = [(name, c_float_p) for name in (*WEIGHTS, "q_gamma", "kv_gamma")]

    class Cache(ct.Structure):
        _fields_ = [("ckv", c_float_p), ("kr", c_float_p)]

    class Workspace(ct.Structure):
        _fields_ = [(name, c_float_p) for name in ("cq", "qc", "q_abs", "qr", "o_lat", "heads", "scores")]

    output = folder / "ah34_standard.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                    "-DAIHOT_NO_MAIN", str(CASE / "ah34_mla_decode.c"), "-lm", "-o", str(output)],
                   check=True)
    fn = ct.CDLL(str(output)).mla_decode_fp32
    fn.argtypes = [c_float_p, ct.POINTER(Weights), ct.POINTER(Shape), c_float_p, c_float_p,
                   ct.POINTER(Cache), ct.POINTER(Workspace), c_float_p]
    fn.restype = ct.c_int
    fvec = lambda words: (ct.c_float * len(words))(*map(fp32, words))
    weights = Weights(*(fvec(data[name]) for name, _ in Weights._fields_))
    ckv, kr = fvec(data["ckv"]), fvec(data["kr"])
    arrays = [(ct.c_float * n)() for n in (96, 256, 256, 128, 256, 192, 32)]
    workspace = Workspace(*arrays)
    y = (ct.c_float * 256)()
    if fn(fvec(data["X"]), ct.byref(weights),
          ct.byref(Shape(4, 32, 31, 64, 24, 16, 4, 16, 8, 12, fp32(data["eps"][0]), fp32(data["scale"][0]))),
          fvec(data["cos"]), fvec(data["sin"]), ct.byref(Cache(ckv, kr)), ct.byref(workspace), y):
        raise ValueError("AH34 标准 C 返回错误")
    return [dict(y=list(map(f32_bits, y[64 * b:64 * b + 64])),
                 ckv=list(map(f32_bits, ckv[(b * 32 + 31) * 16:(b * 32 + 32) * 16])),
                 kr=list(map(f32_bits, kr[(b * 32 + 31) * 8:(b * 32 + 32) * 8])))
            for b in UPTS]


def device_arithmetic(folder):
    return load_alu_primitives(CASE, "/usr/bin/gcc", folder)


def equal(actual, expected, label):
    if len(actual) != len(expected):
        raise ValueError(f"{label} 字数 {len(actual)} != {len(expected)}")
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if a != b:
            raise ValueError(f"{label}[{i}] got=0x{a:08x} exp=0x{b:08x}")


def read_init(folder, upt, bank):
    prefix = f"upt{upt}_" if upt else ""
    path = folder / "run/in" / f"{prefix}udm_mb{bank}_init.hex"
    words = [int(line, 16) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(words) != 1024:
        raise ValueError(f"UPT{upt} b{bank} 的初值不是 1024 字")
    return words


def readback(trace):
    # 独立回读只在业务完成后开始。每个地址广播读取所有物理 Bank。
    all_banks = multi(0, 16)
    sweep = [(t, w["data"] & 1023) for t, w in trace.do(62).items()
             if w["data"] & ~1023 == all_banks]
    equal([off for _, off in sweep], list(range(1024)), f"UPT{trace.upt} UDM 回读地址")
    result = {}
    for bank in range(16):
        data = trace.di(20 + bank)
        words = []
        for tick, off in sweep:
            row = data.get(tick + 2)
            if row is None or not row["ready"]:
                raise ValueError(f"UPT{trace.upt} b{bank}[{off}] 在拍 {tick + 2} 无有效回读")
            words.append(row["data"])
        result[bank] = words
    return result


def writes(trace):
    out = {}
    for p in range(16):
        data = trace.do(25 + 3 * p)
        for t, addr in trace.do(24 + 3 * p).items():
            word = addr["data"]
            banks = (word >> 10) & 65535
            if not banks:
                continue
            addr_source = trace.source_at(24 + 3 * p, t)
            data_source = trace.source_at(25 + 3 * p, t)
            # MRD 的监控槽比直接 TX 的源采样相位晚一拍。
            addr_is_mrd = 20 <= addr_source <= 35
            data_is_mrd = 20 <= data_source <= 35
            source_tick = t - int(addr_is_mrd)
            data_tick = source_tick + int(data_is_mrd)
            if not addr["ready"] or data_tick not in data or not data[data_tick]["ready"]:
                raise ValueError(f"UPT{trace.upt} p{p} 拍 {t} 写地址 {word:08x} 缺配对数据")
            for b in range(16):
                if banks & (1 << b):
                    loc = (b, word & 1023)
                    out.setdefault(loc, []).append((source_tick + 1, data[data_tick]["data"]))
    return out


def check_services(trace, shmem):
    banks, returns = set(), set()
    for p in range(16):
        for is_write, port in ((True, 24 + 3 * p), (False, 26 + 3 * p)):
            for tick, event in trace.do(port).items():
                word = event["data"]
                mask, mode = (word >> 10) & 65535, (word >> 26) & 3
                if is_write and word == 0:
                    continue
                selected = [b for b in range(16) if mask & (1 << b)]
                if (not event["ready"] or word >> 28 or not selected
                        or mode == 0 and len(selected) != 1
                        or mode == 1 and selected != [p] or mode == 2 and is_write):
                    raise ValueError(f"UPT{trace.upt} DO{port} 拍 {tick} 非法或未就绪请求 {word:08x}")
                phase = tick - int(20 <= trace.source_at(port, tick) <= 35)
                for b in [p] if mode == 2 else selected:
                    if (phase, b) in banks:
                        raise ValueError(f"UPT{trace.upt} 拍 {phase} b{b} 请求冲突")
                    banks.add((phase, b))
                if not is_write:
                    for r in selected if mode >= 2 else [p]:
                        if (phase, r) in returns:
                            raise ValueError(f"UPT{trace.upt} 拍 {phase} MRD{r} 返回冲突")
                        returns.add((phase, r))
    for t, event in trace.do(72).items():
        bank = (event["data"] >> 12) & 7
        if not event["ready"] or bank >= 6 or (t, bank) in shmem:
            raise ValueError(f"UPT{trace.upt} 拍 {t} SHMEM b{bank} 冲突或未就绪")
        shmem.add((t, bank))


def verify_inputs(folder, u, data):
    actual = {bank: read_init(folder, u, bank) for bank in range(16)}
    expected = input_memory(data, u)
    equal(actual[0][640:656], expected[0][640:656], f"UPT{u} 描述符")
    equal(actual[2][640:752], expected[2][640:752], f"UPT{u} FP32 输入")
    equal(actual[CACHE_BANK], expected[CACHE_BANK], f"UPT{u} KV 初值")
    for bank in range(4, 8):
        equal(actual[bank][:640], expected[bank][:640], f"UPT{u} b{bank} 权重初值")
    return actual


def check_down(upt, result, data):
    xq = [list(map(lambda w: fixed(w, 13), data["X"][64 * b:64 * b + 64])) for b in UPTS]
    for r in range(4):
        expect = [xq[b][4 * t + r] for t in range(16) for b in UPTS]
        equal(result[r][:64], expect, f"UPT{upt} 第 {r} 路 DOWN 输入")
    weights = weight_rows(data, "down", upt)
    for r in range(4):
        expect = [sum(i32(xq[b][k]) * i32(weights[k][4 * t + r]) for k in range(64)) & 0xffffffff
                  for t in range(3) for b in UPTS]
        equal(result[8 + r][:12], expect, f"UPT{upt} 第 {r} 路 DOWN 部分和")


def print_performance(first_control, y_commits):
    # 回归表与 AH28、AH33 一样按业务乘积归一化，另报告每请求耗时。
    projection_products = B * len(UPTS) * sum(k * n for k, n, *_ in PROJECTIONS.values())
    attention_products = B * len(HEADS) * (HISTORY + 1) * (16 + 8 + 16)
    products = projection_products + attention_products
    first_y, last_y = min(y_commits), max(y_commits)
    delay = last_y - first_control
    net = (last_y - first_y) / products
    heavy = medm = 4 * len(UPTS)
    alus = alu_count_from_cores(heavy, medm)

    print(f"\n=== PERFORMANCE ({CASE_NAME}) ===")
    print("dtype          : mixed")
    print("core           : Mixed/UPT0-3")
    print(f"alu count      : {format_alu_count(heavy, medm, len(UPTS))}")
    print(f"input num      : {products} products (投影 {projection_products} + QK/PV {attention_products})")
    print(f"request num    : {B}")
    print(f"result cycles  : {first_y}..{last_y} (Y 提交)")
    print(f"net throughput : {net:.4g} cyc/product (首末 Y 提交间隔 / 业务乘积)")
    print(f"per-alu ii     : {format_per_alu_ii(net, alus, 'cyc/product')}")
    print(f"e2e start      : cyc={first_control} (首条 UCTL 指令)")
    print(f"e2e end        : cyc={last_y} (末笔 Y 写入物理 Bank)")
    print(f"e2e delay      : {delay} cycles")
    print(f"e2e throughput : {delay / products:.4g} cyc/product")
    print(f"e2e per request: {delay / B:g} cyc/request")


def print_summary(y_words=None, kv_words=None):
    print("\n=== SUMMARY ===")
    if y_words is None:
        print("RESULT        : FAIL")
        return

    # 与相邻 case 一致，bit_match 只计最终 Y 写回。KV 单独报告。
    print(f"bit_match     : {y_words}")
    print("bit_mismatch  : 0")
    print("extra_beats   : 0")
    print("missing_beats : 0")
    print(f"UDM readback  : {y_words}/{y_words} (Y)")
    print(f"KV writeback  : {kv_words}/{kv_words}")
    print(f"KV readback   : {kv_words}/{kv_words}")
    print("protection    : PASS")
    print("UDM/MRD/SHMEM : 0/0/0 conflicts")
    print("RESULT        : PASS")


def check(folder, phase="full", seed=None):
    if phase == "full":
        print(f"CHECK: {CASE_NAME}")
        print(f"root           : {folder}")
        print(f"shape          : B={B}, KV_max={CAPACITY}, kv_len={HISTORY}, 有效槽/请求={HISTORY + 1}")
        print("reference      : 部署参考逐位核对 Y 与新增 KV，标准 FP32 C 统计最大绝对误差")

    data = fixture(seed)
    out = folder / "run/out"
    y_commits, first_control = [], []
    kv_words = 0
    shmem = set()
    with tempfile.TemporaryDirectory(prefix="codex_ah34_reference_") as scratch:
        cmodel_fn = load_cmodel(Path(scratch))
        expected = deployment(cmodel_fn, data)
        standard = standard_c(Path(scratch), data) if phase == "full" else None
        for u in UPTS:
            initial = verify_inputs(folder, u, data)
            trace = RoutedTrace(out, u)
            end_state = readback(trace)
            if phase == "down":
                check_down(u, end_state, data)
                print(f"UPT{u} X 量化、汇集与 DOWN 整数 C 逐字一致")
                continue
            app = expected[u]["ckv"] + expected[u]["kr"]
            equal(end_state[CACHE_BANK][:APPEND], initial[CACHE_BANK][:APPEND], f"UPT{u} 历史 KV")
            equal(end_state[CACHE_BANK][APPEND:APPEND + 24], app, f"UPT{u} 新增 KV")
            equal(end_state[CACHE_BANK][APPEND + 24:], initial[CACHE_BANK][APPEND + 24:], f"UPT{u} KV Bank 余区")
            equal(end_state[0][640:656], initial[0][640:656], f"UPT{u} 描述符保护")
            equal(end_state[2][640:752], initial[2][640:752], f"UPT{u} FP32 输入保护")
            equal(end_state[3][639:640] + end_state[3][704:705],
                  initial[3][639:640] + initial[3][704:705], f"UPT{u} Y 保护字")
            for bank in range(4, 8):
                equal(end_state[bank][:640], initial[bank][:640], f"UPT{u} b{bank} 权重保护")
            for h in range(4):
                equal(end_state[8 + h][96:120], expected[u]["qa"][h] + expected[u]["qr"][h],
                      f"UPT{u} 第 {h} 头有效查询")
            if phase == "front":
                print(f"UPT{u} 新增 KV 与四头有效查询逐字一致")
                continue
            for h in range(4):
                equal(end_state[8 + h][128:160], expected[u]["p"][h], f"UPT{u} 第 {h} 头概率")
                equal(end_state[8 + h][464:480], expected[u]["lat"][h], f"UPT{u} 第 {h} 头压缩加权和")
            check_services(trace, shmem)
            events = writes(trace)
            for i, word in enumerate(app):
                observed = events.get((CACHE_BANK, APPEND + i), [])
                equal([w for _, w in observed], [word], f"UPT{u} 新增 KV 写槽 {i}")
            kv_words += len(app)
            illegal = [(b, off) for b, off in events if
                       (b == CACHE_BANK and not APPEND <= off < APPEND + 24)
                       or (b == 0 and 640 <= off < 656) or (b == 2 and 640 <= off < 752)
                       or (4 <= b <= 7 and off < 640) or (b == 3 and off in (639, 704))]
            if illegal:
                raise ValueError(f"UPT{u} 保护区出现写址 {illegal[:3]}")
            equal(end_state[3][Y_BASE:Y_BASE + 64], expected[u]["y"], f"UPT{u} Y 回读")
            for i, word in enumerate(expected[u]["y"]):
                observed = events.get((3, Y_BASE + i), [])
                equal([w for _, w in observed], [word], f"UPT{u} Y 写槽 {i}")
                y_commits.append(observed[0][0])
            prefix = f"upt{u}_" if u else ""
            inst = out / f"{prefix}uctl_inst.log"
            start = next((int(line.split()[0]) for line in inst.read_text(encoding="ascii").splitlines()
                          if line.strip() and not line.lstrip().startswith("#")), None)
            if start is None:
                raise ValueError(f"UPT{u} 缺少 UCTL 首条指令监控记录")
            first_control.append(start)
    if standard is not None:
        for key, label in (("y", "Y"), ("ckv", "c_kv"), ("kr", "k_r")):
            pairs = [(a, b) for u in UPTS for a, b in zip(expected[u][key], standard[u][key], strict=True)]
            delta = max(abs(fp32(a) - fp32(b)) for a, b in pairs)
            print(f"标准 FP32 C 对照，{label} {len(pairs)} 字，最大绝对误差 {delta:.9g}")
        print_performance(min(first_control), y_commits)
        print_summary(len(y_commits), kv_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    parser.add_argument("--phase", choices=("down", "front", "full"), default="full")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        check(args.run_dir.resolve(), args.phase, args.seed)
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}")
        if args.phase == "full":
            print_summary()
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
