#!/usr/bin/env python3
"""AH35 FlashMLA Decode 默认档（B=4，历史 31 槽）的标准纯检查入口。

从本轮 run/in、写请求与独立 UDM 回读核对 Y、追加 KV、全量分页缓存与保护区；
部署参考直接调用 ah35_flashmla_decode_cmodel.c，标准 FP32 对照调用 ah35_flashmla_decode.c。
"""

from __future__ import annotations

import argparse
import ctypes as ct
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


CASE = Path(__file__).resolve().parent
ROOT = next(p for p in CASE.parents if (p / "run_all.py").is_file())
sys.path.insert(0, str(CASE.parent / "aih28_mla_prefill"))
from ah28_mla_prefill_check import RoutedTrace, fp32  # noqa: E402

sys.path.insert(0, str(ROOT / "run/scripts"))
from checker_lib import alu_count_from_cores, format_alu_count, format_per_alu_ii  # noqa: E402


CASE_NAME = "ah35_flashmla_decode_fp32"
PROFILE = 1
B = 4
HISTORY = 31
CAPACITY = 32
PAGE_SLOTS = 8
LOCAL_PAGES = 6
PAGE_WORDS = 192
UPTS = range(B)
HEADS = range(4)
Y_BASE = 640
TABLE_BASE = 656
CKV_BANK = 12
KR_BANK = 13
WEIGHT_ORDER = ("Wdkv", "Wuk", "Wuv", "Wdq", "Wuq", "Wqr", "Wkr", "Wo")
WEIGHTS = {
    "Wdkv": (64, 16), "Wuk": (16, 64), "Wuv": (16, 48), "Wdq": (64, 24),
    "Wuq": (24, 64), "Wqr": (24, 32), "Wkr": (64, 8), "Wo": (48, 64),
}
# 与 AH34 一致的 4-UPT 切分投影尺寸（用于业务乘积统计和权重装载核对）。
PROJECTIONS = {
    "down": (64, 12, 0), "qup": (24, 24, 192), "absorb": (16, 16, 336),
    "expand": (16, 12, 400), "out": (48, 16, 448),
}
MASK = 0xFFFFFFFF

FIXTURE_C = r'''
#define main ah35_fixture_main
#include "ah35_flashmla_decode.c"
#undef main

#define WRITE(value) do { \
    if (fwrite(&(value), sizeof(value), 1, stdout) != 1) return 2; \
} while (0)

int main(int argc, char **argv)
{
    if (argc != 3 || strlen(argv[1]) != 1 || argv[1][0] < '1' || argv[1][0] > '3')
        return 2;
    const unsigned profile = (unsigned)(argv[1][0] - '0');
    flashmla_fixture f = {0};
    ah35_make_fixture(&f, profile, strcmp(argv[2], "seeded") == 0);
    WRITE(f.x); WRITE(f.cosv); WRITE(f.sinv);
    WRITE(f.kv_gamma); WRITE(f.q_gamma);
    WRITE(f.wdkv); WRITE(f.wuk); WRITE(f.wuv); WRITE(f.wdq);
    WRITE(f.wuq); WRITE(f.wqr); WRITE(f.wkr); WRITE(f.wo);
    WRITE(f.table); WRITE(f.cache);
    float y[AH35_MAX_BATCH * AH35_D] = {0};
    if (flashmla_decode_fp32(profile, f.x, &f.weights, f.cosv, f.sinv, &f.table, &f.cache, y))
        return 1;
    WRITE(y); WRITE(f.cache);
    return 0;
}
'''


class CModelInputs(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_uint32)) for name in (
        "X", *WEIGHT_ORDER, "q_gamma", "kv_gamma", "cosv", "sinv", "table",
    )]


def multi(bank, count, offset=0):
    return 0x0C000000 | (((1 << count) - 1) << (10 + bank)) | offset


def equal(actual, expected, label):
    if len(actual) != len(expected):
        raise ValueError(f"{label} 字数 {len(actual)} != {len(expected)}")
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if a != b:
            raise ValueError(f"{label}[{i}] got=0x{a:08x} exp=0x{b:08x}")


def quantize_weight(word):
    scaled = math.ldexp(fp32(word), 14)
    if not math.isfinite(scaled) or abs(scaled) > (1 << 22):
        raise ValueError(f"AH35 权重超出量化范围: {word:08x}")
    return round(scaled) & MASK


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


def weight_rows(weights, role, upt):
    k, _, _ = PROJECTIONS[role]
    if role == "absorb":
        return [[quantize_weight(weights["Wuk"][c * 64 + 16 * upt + d]) for c in range(16)]
                for d in range(k)]
    cols = output_columns(role, upt)
    return [[quantize_weight(weights[name][d * WEIGHTS[name][1] + j]) for name, j in cols]
            for d in range(k)]


def load_fixture(folder, distribution="regular"):
    source = folder / "fixture.c"
    source.write_text(FIXTURE_C, encoding="utf-8", newline="\n")
    exe = folder / "fixture"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-I", str(CASE), str(source), "-lm", "-o", str(exe)], check=True, timeout=60)
    data = subprocess.check_output([str(exe), str(PROFILE), distribution], timeout=30)
    words = struct.unpack(f"<{len(data) // 4}I", data)
    cursor = 0

    def take(count):
        nonlocal cursor
        result = words[cursor:cursor + count]
        if len(result) != count:
            raise ValueError("AH35 标准 C 夹具长度不足")
        cursor += count
        return result

    def rows(count, width):
        return [take(width) for _ in range(count)]

    def cache():
        return [[list(take(PAGE_WORDS)) for _ in range(LOCAL_PAGES)] for _ in range(4)]

    x, cos, sin = rows(4, 64), rows(4, 4), rows(4, 4)
    kv_gamma, q_gamma = take(16), take(24)
    weights = {name: take(k * n) for name, (k, n) in WEIGHTS.items()}
    table, before, std_y, std_cache = rows(4, 17), cache(), rows(4, 64), cache()
    if cursor != len(words):
        raise ValueError("AH35 标准 C 夹具有多余字")
    return dict(x=x, cos=cos, sin=sin, kv_gamma=kv_gamma, q_gamma=q_gamma,
                weights=weights, table=table, cache=before,
                standard_y=std_y, standard_cache=std_cache)


def run_cmodel(folder, fix):
    model = ROOT / "app/c_model"
    sources = [CASE / "ah35_flashmla_decode_cmodel.c"] + [
        model / "src" / name for name in ("alu_int.c", "alu_ieee.c", "alu_rtl_fp.c", "alu_sfu.c")
    ]
    library = folder / "ah35_cmodel.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-shared", "-fPIC", "-I", str(model / "include"),
                    *(str(src) for src in sources), "-lm", "-o", str(library)], check=True)
    fn = ct.CDLL(str(library)).ah35_flashmla_decode_cmodel
    fn.argtypes = [ct.c_uint, ct.POINTER(CModelInputs), ct.POINTER(ct.c_uint32),
                   ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint64)]
    fn.restype = ct.c_int

    flat = lambda rows: [w for row in rows for w in row]
    x_buf = (ct.c_uint32 * (B * 64))(*flat(fix["x"]))
    cos_buf = (ct.c_uint32 * (B * 4))(*flat(fix["cos"]))
    sin_buf = (ct.c_uint32 * (B * 4))(*flat(fix["sin"]))
    tab_buf = (ct.c_uint32 * (B * 17))(*flat(fix["table"]))
    q_gam = (ct.c_uint32 * 24)(*fix["q_gamma"])
    kv_gam = (ct.c_uint32 * 16)(*fix["kv_gamma"])
    w_bufs = {n: (ct.c_uint32 * len(fix["weights"][n]))(*fix["weights"][n]) for n in WEIGHT_ORDER}
    inp = CModelInputs(x_buf, *(w_bufs[n] for n in WEIGHT_ORDER), q_gam, kv_gam,
                       cos_buf, sin_buf, tab_buf)
    cache_flat = [w for u in fix["cache"] for page in u for w in page]
    cache_buf = (ct.c_uint32 * len(cache_flat))(*cache_flat)
    y_buf = (ct.c_uint32 * (B * 64))()
    bounds = (ct.c_uint64 * 8)()
    if fn(PROFILE, ct.byref(inp), cache_buf, y_buf, bounds) != 0:
        raise ValueError("AH35 cmodel 返回错误或量化/累加溢出")
    y = [list(y_buf[64 * b:64 * (b + 1)]) for b in UPTS]
    cache_words = list(cache_buf)
    cache = [[cache_words[(u * LOCAL_PAGES + s) * PAGE_WORDS:(u * LOCAL_PAGES + s + 1) * PAGE_WORDS]
              for s in range(LOCAL_PAGES)] for u in UPTS]
    return dict(y=y, cache=cache, int32_bound=max(int(bounds[i]) for i in range(8)))


def read_init(folder, upt, bank):
    prefix = f"upt{upt}_" if upt else ""
    path = folder / "run/in" / f"{prefix}udm_mb{bank}_init.hex"
    words = [int(line, 16) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(words) != 1024:
        raise ValueError(f"UPT{upt} b{bank} 的初值不是 1024 字")
    return words


def verify_inputs(folder, u, fix):
    actual = {bank: read_init(folder, u, bank) for bank in range(16)}
    equal(actual[0][640:656], [1, 4, 32, 31, 31, 31, 31] + [0] * 9, f"UPT{u} 描述符")
    equal(actual[0][TABLE_BASE:TABLE_BASE + 4], list(fix["table"][u][:4]), f"UPT{u} 页表")
    vec_in = list(fix["x"][u]) + list(fix["kv_gamma"]) + list(fix["q_gamma"]) + list(fix["cos"][u]) + list(fix["sin"][u])
    equal(actual[2][640:752], vec_in, f"UPT{u} FP32 输入")
    ckv_init = [w for page in fix["cache"][u] for w in page[:128]]
    kr_init = [w for page in fix["cache"][u] for w in page[128:]]
    equal(actual[CKV_BANK][:768], ckv_init, f"UPT{u} c_kv 物理页初值")
    equal(actual[KR_BANK][:384], kr_init, f"UPT{u} k_r 物理页初值")
    expected_weights = {b: [0] * 640 for b in range(4, 8)}
    for role, (k, n, base) in PROJECTIONS.items():
        for i, row in enumerate(weight_rows(fix["weights"], role, u)):
            for j in range(n):
                expected_weights[4 + i % 4][base + j // 4 * k + i // 4 * 4 + j % 4] = row[j]
    for bank in range(4, 8):
        equal(actual[bank][:640], expected_weights[bank], f"UPT{u} b{bank} 权重初值")
    return actual


def readback(trace):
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


def print_performance(first_control, y_commits):
    projection_products = B * len(UPTS) * sum(k * n for k, n, _ in PROJECTIONS.values())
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


def check(folder, distribution="regular"):
    print(f"CHECK: {CASE_NAME}")
    print(f"root           : {folder}")
    print(f"shape          : profile={PROFILE}, B={B}, KV_max={CAPACITY}, kv_len={HISTORY}, 有效槽/请求={HISTORY + 1}")
    print("reference      : ah35_flashmla_decode_cmodel.c 逐位核对 Y 与分页 KV，标准 FP32 C 统计最大绝对误差")

    out = folder / "run/out"
    y_commits, first_control = [], []
    kv_words = 0
    shmem = set()
    with tempfile.TemporaryDirectory(prefix="codex_ah35_check_") as scratch:
        tmp = Path(scratch)
        fix = load_fixture(tmp, distribution)
        expected = run_cmodel(tmp, fix)

        for u in UPTS:
            initial = verify_inputs(folder, u, fix)
            trace = RoutedTrace(out, u)
            check_services(trace, shmem)
            actual = writes(trace)
            entry = fix["table"][u][HISTORY // PAGE_SLOTS]
            owner, slot, offset = entry >> 3, entry & 7, HISTORY % PAGE_SLOTS
            if owner != u:
                raise ValueError(f"UPT{u} 等长档请求与物理缓存属主不一致")
            page = expected["cache"][u][slot]
            exp_ckv = page[offset * 16:(offset + 1) * 16]
            exp_kr = page[128 + offset * 8:128 + (offset + 1) * 8]
            expected_addrs = set()
            for bank, start, words in ((CKV_BANK, 128 * slot + 16 * offset, exp_ckv),
                                       (KR_BANK, 64 * slot + 8 * offset, exp_kr),
                                       (3, Y_BASE, expected["y"][u])):
                for i, word in enumerate(words):
                    addr = (bank, start + i)
                    expected_addrs.add(addr)
                    events = actual.get(addr, [])
                    equal([d for _, d in events], [word], f"UPT{u} b{bank}[{start + i}] 唯一写回")
                    if bank == 3:
                        y_commits.append(events[0][0])
                    else:
                        kv_words += 1
            for bank, off in actual:
                protected = (bank in (CKV_BANK, KR_BANK) and off < (768 if bank == CKV_BANK else 384)
                             or bank == 3 and off in (Y_BASE - 1, Y_BASE + 64)
                             or bank == 0 and 640 <= off < 688
                             or bank == 2 and 640 <= off < 752
                             or 4 <= bank < 8 and off < 640)
                if protected and (bank, off) not in expected_addrs:
                    raise ValueError(f"UPT{u} 写到保护区 b{bank}[{off}]")

            physical = readback(trace)
            for bank, start, end in ((CKV_BANK, 0, 128), (KR_BANK, 128, 192)):
                exp_pages = [w for p in expected["cache"][u] for w in p[start:end]]
                equal(physical[bank][:len(exp_pages)], exp_pages, f"UPT{u} b{bank} 物理页回读")
                equal(physical[bank][len(exp_pages):], initial[bank][len(exp_pages):], f"UPT{u} b{bank} 页区外保护")
            guards = [initial[3][Y_BASE - 1], *expected["y"][u], initial[3][Y_BASE + 64]]
            equal(physical[3][Y_BASE - 1:Y_BASE + 65], guards, f"UPT{u} Y 与两侧保护字回读")
            for b in range(4, 8):
                equal(physical[b][:640], initial[b][:640], f"UPT{u} b{b} 权重保护")
            equal(physical[0][640:688], initial[0][640:688], f"UPT{u} 描述符与页表保护")
            equal(physical[2][640:752], initial[2][640:752], f"UPT{u} FP32 输入保护")

            prefix = f"upt{u}_" if u else ""
            inst = out / f"{prefix}uctl_inst.log"
            start_cyc = next((int(line.split()[0]) for line in inst.read_text(encoding="ascii").splitlines()
                              if line.strip() and not line.lstrip().startswith("#")), None)
            if start_cyc is None:
                raise ValueError(f"UPT{u} 缺少 UCTL 首条指令监控记录")
            first_control.append(start_cyc)

        y_err = max(abs(fp32(a) - fp32(b)) for u in UPTS
                    for a, b in zip(expected["y"][u], fix["standard_y"][u], strict=True))
        ckv_err, kr_err = 0.0, 0.0
        for u in UPTS:
            entry = fix["table"][u][HISTORY // PAGE_SLOTS]
            slot, offset = entry & 7, HISTORY % PAGE_SLOTS
            got, std = expected["cache"][u][slot], fix["standard_cache"][u][slot]
            ckv_err = max(ckv_err, max(abs(fp32(a) - fp32(b)) for a, b in zip(
                got[offset * 16:(offset + 1) * 16], std[offset * 16:(offset + 1) * 16], strict=True)))
            kr_err = max(kr_err, max(abs(fp32(a) - fp32(b)) for a, b in zip(
                got[128 + offset * 8:128 + (offset + 1) * 8],
                std[128 + offset * 8:128 + (offset + 1) * 8], strict=True)))
        print(f"标准 FP32 C 对照，Y {len(y_commits)} 字，最大绝对误差 {y_err:.9g}")
        print(f"标准 FP32 C 对照，c_kv 64 字，最大绝对误差 {ckv_err:.9g}")
        print(f"标准 FP32 C 对照，k_r 32 字，最大绝对误差 {kr_err:.9g}")
        print(f"INT32_abs_bound: {expected['int32_bound']}")
        print_performance(min(first_control), y_commits)
        print_summary(len(y_commits), kv_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    parser.add_argument("--distribution", choices=("regular", "seeded"), default="regular")
    args = parser.parse_args()
    try:
        check(args.run_dir.resolve(), args.distribution)
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}")
        print_summary()
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
