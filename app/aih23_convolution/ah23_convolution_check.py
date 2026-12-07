#!/usr/bin/env python3
"""AH23：运行期七参数、原始NCHW/OIHW输入与完整UDM写回检查。

修订 2026-11-02：接入公共入口、独立标准C及FP32原语cmodel。
修订 2026-11-03：最终业务UDM写口为完成端点，不增加核验回读。
修订 2026-11-05：默认6x6，模型默认app/c_model，周期按完整乘积数归一化。
修订 2026-11-12：七参数运行期变更、原始输入真实性、窗口/权重读事务、八点交错及尾块全量检查。
"""
from __future__ import annotations
import prog_hex

import atexit
import argparse
import ast
from contextlib import redirect_stdout
import ctypes as ct
from dataclasses import asdict, dataclass
import datetime as dt
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def _release_or_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "run_all.py").is_file() and (p / "run").is_dir():
            return p
    return here.parents[2]

ROOT = _release_or_repo_root()
CASE_DIR = Path(__file__).resolve().parent
CASE = "ah23_convolution"
PROFILE = "nchw_runtime_pump_v2"
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
ROUTES = {0: 21, 1: 10, 2: 1, 3: 12, 4: 21, 5: 10, 6: 5, 7: 13,
          8: 20, 9: 2, 10: 22, 11: 14, 12: 9, 14: 9, 15: 10, 26: 8, 29: 0,
          32: 11, 33: 2, 34: 3, 36: 6, 37: 7}


@dataclass(frozen=True)
class Shape:
    n: int = 1
    c: int = 2
    h: int = 6
    w: int = 6
    oc: int = 2
    kh: int = 3
    kw: int = 3

    def __post_init__(self):
        if min(self.values()) < 1 or self.kh > self.h or self.kw > self.w:
            raise ValueError("形状参数必须为正，卷积核不得大于输入")
        if max(self.input_words, self.weight_words, self.outputs) > 1024:
            raise ValueError("原始输入、权重、输出必须分别满足单bank 1024字容量")

    def values(self): return tuple(asdict(self).values())
    @property
    def oh(self): return self.h - self.kh + 1
    @property
    def ow(self): return self.w - self.kw + 1
    @property
    def spatial(self): return self.oh * self.ow
    @property
    def k(self): return self.c * self.kh * self.kw
    @property
    def input_words(self): return self.n * self.c * self.h * self.w
    @property
    def weight_words(self): return self.oc * self.k
    @property
    def outputs(self): return self.n * self.oc * self.spatial
    @property
    def products(self): return self.outputs * self.k


def read_hex(path):
    return [int(x, 16) for x in Path(path).read_text(encoding="utf-8").split()]


def write_hex(path, words):
    Path(path).write_text("".join(f"{v:08x}\n" for v in words), encoding="utf-8")


def u32(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(x): return struct.unpack("<f", struct.pack("<I", x))[0]


def inputs(shape, distribution, seed):
    rng = random.Random(seed)
    a = [u32((i % 17 - 8) * .125 if distribution == "regular" else rng.uniform(-1.5, 1.5))
         for i in range(shape.input_words)]
    b = [u32((i % 7 - 3) * .125 if distribution == "regular" else rng.uniform(-.75, .75))
         for i in range(shape.weight_words)]
    return a, b


def command(argv, cwd, log):
    with Path(log).open("w", encoding="utf-8") as out:
        out.write(f"cwd: {cwd}\n+ {' '.join(map(str, argv))}\n"); out.flush()
        rc = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, timeout=300).returncode
    if rc:
        raise RuntimeError(f"命令失败：{log}")


def new_work(label):
    stamp = dt.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    return _scratch(f"{stamp}-{label}")


def snapshot_sources(work):
    for name in [f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"]:
        shutil.copy2(CASE_DIR / name, work / name)


def reference(model, work, shape, a, b):
    """标准C和原语cmodel独立调用，不用UPU日志生成参考。"""
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("cmodel未声明cbb_alul_ops_r0p4数值版本")
    source = work if (work / f"{CASE}.c").exists() else CASE_DIR
    so = work / "reference.so"
    command(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-fno-fast-math",
             "-ffp-contract=off", "-DAIHOT_NO_MAIN", "-I", str(model / "include"),
             str(source / f"{CASE}.c"), str(source / f"{CASE}_cmodel.c"),
             *[str(model / "src" / x) for x in SOURCES], "-lm", "-o", str(so)],
            work, work / "reference-build.log")
    lib = ct.CDLL(str(so))
    aa = (ct.c_uint32 * len(a))(*a); bb = (ct.c_uint32 * len(b))(*b)
    expected = (ct.c_uint32 * shape.outputs)(); standard = (ct.c_uint32 * shape.outputs)()
    scratch = (ct.c_uint32 * (shape.k * shape.spatial))()
    cm = lib.convolution_fp32_cmodel
    cm.argtypes = [ct.POINTER(ct.c_uint32)] * 4 + [ct.c_int] * 7; cm.restype = None
    cm(aa, bb, expected, scratch, *shape.values())
    lib.ah23_convolution_cmodel_status.restype = ct.c_uint32
    lib.ah23_convolution_cmodel_profile.restype = ct.c_char_p
    if lib.ah23_convolution_cmodel_status() or b"scalar-fmul-fadd" not in lib.ah23_convolution_cmodel_profile():
        raise ValueError("cmodel状态错误或不是顺序FMUL后FADD配方")
    fn = lib.convolution_fp32
    fn.argtypes = [ct.POINTER(ct.c_float)] * 4 + [ct.c_int] * 7; fn.restype = None
    fn(*[ct.cast(x, ct.POINTER(ct.c_float)) for x in [aa, bb, standard, scratch]], *shape.values())
    expected, standard = list(expected), list(standard)
    write_hex(work / "run/out/cmodel.hex", expected); write_hex(work / "run/out/standard.hex", standard)
    return expected, standard


def beats(path):
    rows = []; previous = -1
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"): continue
        parts = line.split()
        if len(parts) != 4: raise ValueError(f"日志格式错误：{path}: {line}")
        cycle, valid, data, ready = parts; cycle = int(cycle)
        if cycle <= previous: raise ValueError(f"日志周期重复或逆序：{path}")
        previous = cycle
        if valid == "1":
            if ready != "1": raise ValueError(f"连续ready验收出现未接受有效拍：{path}: {cycle}")
            rows.append((cycle, int(data, 16)))
    return rows


def read_inputs(work):
    banks = [prog_hex.words(work, "udm", upt=0, index=i) for i in range(4)]
    if any(len(x) != 1024 for x in banks): raise ValueError("业务UDM镜像必须各为1024字")
    shape = Shape(*banks[0][:7])
    if any(banks[0][7:]) or any(banks[1][shape.input_words:]) or any(banks[2][shape.weight_words:]):
        raise ValueError("输入区含原始张量以外的数据，拒绝预展开im2col、主机地址表或重复权重")
    if any(x != 0x7fc00001 for x in banks[3]): raise ValueError("输出bank3初态必须为哨兵")
    for bank in range(4, 16):
        path = work / f"run/in/udm_mb{bank}_init.hex"
        if path.exists() and any(read_hex(path)):
            raise ValueError(f"bank{bank}存在未约定的主机预填数据")
    return shape, banks[1][:shape.input_words], banks[2][:shape.weight_words]


def io_contract(shape):
    pixels, weights = [], []
    output_indices = [[], []]
    for bi in range(shape.n):
        for co in range(0, shape.oc, 2):
            for start in range(0, shape.spatial, 8):
                rem = min(8, shape.spatial - start)
                for p in range(shape.k):
                    ci, uv = divmod(p, shape.kh * shape.kw); u, v = divmod(uv, shape.kw)
                    for slot in range(8):
                        r, col = divmod(start + min(slot, rem - 1), shape.ow)
                        pixels.append(0x800 + ((bi * shape.c + ci) * shape.h + r + u) * shape.w + col + v)
                    weights += [0x1000 + co * shape.k + p,
                                0x1000 + min(co + 1, shape.oc - 1) * shape.k + p]
                for lane in range(2):
                    if co + lane < shape.oc:
                        output_indices[lane] += [(bi * shape.oc + co + lane) * shape.spatial + start + x
                                                 for x in range(rem)]
    return pixels, weights, output_indices


def inspect_writes(streams, indices, expected):
    errors = []; actual = {}; extra = missing = 0; cycles = []; accepted_cycles = set()
    for lane, ids in enumerate(indices):
        wa, wd = streams[2 + 4 * lane], streams[3 + 4 * lane]
        extra += max(0, len(wa) - len(ids)) + max(0, len(wd) - len(ids))
        missing += max(0, len(ids) - len(wa)) + max(0, len(ids) - len(wd))
        if len(wa) != len(ids) or len(wd) != len(ids): errors.append(f"通道{lane}写地址/数据数量{len(wa)}/{len(wd)}，应各{len(ids)}")
        for i, (addr_cycle, address) in enumerate(wa):
            if addr_cycle in accepted_cycles: errors.append(f"bank3同拍多端口写冲突：{addr_cycle}")
            accepted_cycles.add(addr_cycle)
            if i >= len(ids) or address != 0x2000 + ids[i]: errors.append(f"通道{lane}写地址[{i}]错误：{address:08x}")
            if i < len(wd):
                data_cycle, value = wd[i]
                if data_cycle != addr_cycle: errors.append(f"通道{lane}写地址/数据[{i}]不同拍")
                if i < len(ids):
                    index = ids[i]
                    if index in actual: errors.append(f"最终输出地址重复：{index}")
                    actual[index] = (data_cycle, value)
                    if value != expected[index]: errors.append(f"最终输出[{index}]位型错误")
                cycles.append(data_cycle)
    if set(actual) != set(range(len(expected))): errors.append("最终写地址没有精确覆盖完整输出区")
    return errors, actual, extra, missing, cycles


def inspect(work, shape, a, b, expected, standard):
    if len(expected) != shape.outputs or len(standard) != shape.outputs:
        raise ValueError("独立参考输出数量与本次运行期形状不符")
    errors = []; streams = {}
    for di in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 14, 20, 21, 22]:
        streams[di] = beats(work / f"run/out/dsw_di{di}.log")
    words = prog_hex.words(work, "dsw", upt=0); route = 0
    for i, word in enumerate(words[:14]):
        if word >> 63 or (word >> 37) & 31 or (word >> 32) & 31 != 16 + i:
            errors.append(f"DSW路由配置字{i}格式错误")
        route |= (word & 0xffffffff) << (32 * i)
    initial_route = route
    route = 0
    trace = (work / "run/out/dsw_inst.log").read_text(encoding="utf-8").splitlines()
    later_config = []
    for line in trace:
        if not line or line.startswith("#"): continue
        parts = line.split(); cycle, pc, inst = int(parts[0]), int(parts[1]), int(parts[2], 16)
        if pc >= len(words) or inst != words[pc]: errors.append("DSW实际执行指令与本次镜像不符"); break
        if not inst >> 63:
            source, destination = (inst >> 37) & 31, (inst >> 32) & 31
            if 16 <= destination < 30:
                if source != 0: errors.append("DSW路由字不是本次镜像立即数配置")
                shift = 32 * (destination - 16)
                route = (route & ~(0xffffffff << shift)) | ((inst & 0xffffffff) << shift)
                if pc >= 14: later_config.append((cycle, destination, inst & 0xffffffff))
    def route_matches(value, mapping):
        return all((value >> (6 * do)) & 63 == (mapping[do] + 1 if do in mapping else 0)
                   for do in range(74))
    if not route_matches(route, ROUTES): errors.append("DSW最终路由存在错接或额外连接")
    parameter_routes = dict(ROUTES)
    for do in (11, 12, 14): parameter_routes[do] = 20
    if route_matches(initial_route, ROUTES):
        if later_config: errors.append("静态路由版本出现额外配置")
    elif route_matches(initial_route, parameter_routes):
        if len(later_config) != 1 or later_config[0][1] != 18:
            errors.append("参数多播到业务流应只切换一个完整路由字")
        else:
            switch = later_config[0][0]
            if streams[20] and switch <= streams[20][-1][0]: errors.append("DSW在参数返回完成前切换")
            business = [cycle for di in (0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 14)
                        for cycle, _ in streams[di]]
            if business and min(business) <= switch: errors.append("DSW切换时业务已经启动")
    else:
        errors.append("DSW初始参数/业务路由不符")
    pixels, weights, ids = io_contract(shape)
    obligations = {8: list(range(0x400, 0x407)), 20: list(shape.values()), 0: pixels, 11: weights,
                   21: [a[x - 0x800] for x in pixels], 22: [b[x - 0x1000] for x in weights]}
    for di, target in obligations.items():
        values = [v for _, v in streams[di]]
        if values != target:
            bad = next((i for i, (v, t) in enumerate(zip(values, target)) if v != t), None)
            errors.append(f"DI{di}真实读事务不符：{len(values)}/{len(target)}项，首错{bad}")
    control5, control7 = [], []
    blocks = shape.n * ((shape.oc + 1) // 2) * ((shape.spatial + 7) // 8)
    for block in range(blocks):
        base = pixels[block * shape.k * 8:block * shape.k * 8 + 8]
        control5 += [shape.k] + base
        control7 += [shape.k] + base
        for p in range(shape.k):
            ci, uv = divmod(p, shape.kh * shape.kw); u, v = divmod(uv, shape.kw)
            offset = ci * shape.h * shape.w + u * shape.w + v
            pair = weights[block * shape.k * 2 + p * 2:block * shape.k * 2 + p * 2 + 2]
            control5 += [offset, b[pair[0] - 0x1000], b[pair[1] - 0x1000]]
            control7.append(offset)
    values7 = [v for _, v in streams[14]]
    if len(values7) == len(control7) + 7:
        if values7[:7] != list(shape.values()): errors.append("Medm7初始参数分发不符")
        values7 = values7[7:]
    for di, values, target in [(10, [v for _, v in streams[10]], control5), (14, values7, control7)]:
        if values != target:
            bad = next((i for i, (v, t) in enumerate(zip(values, target)) if v != t), None)
            errors.append(f"DI{di}块头/泵送命令不符：{len(values)}/{len(target)}项，首错{bad}")
    write_errors, actual, extra, missing, cycles = inspect_writes(streams, ids, expected)
    errors += write_errors
    # 所测模型仅导出部分DO；写口用原始DI握手和本次实际静态路由联合确认，不生成回读或DO别名。
    expected_products = len(pixels)
    burst_intervals = []
    round_intervals = []
    for di in (1, 5):
        rows = streams[di]
        if len(rows) != expected_products: errors.append(f"DI{di}乘积数{len(rows)}，应{expected_products}")
        for start in range(0, min(len(rows), expected_products), 8):
            burst_intervals += [rows[i + 1][0] - rows[i][0] for i in range(start, min(start + 7, len(rows) - 1))]
        if len(rows) == expected_products:
            for block in range(blocks):
                starts = [rows[(block * shape.k + p) * 8][0] for p in range(shape.k)]
                round_intervals += [right - left for left, right in zip(starts, starts[1:])]
    if round_intervals and set(round_intervals) != {18}:
        errors.append(f"块内未按18拍自治推进全部K轮：实际{sorted(set(round_intervals))}")
    matches = sum(v == expected[i] for i, (_, v) in actual.items())
    functional_pass = not errors
    end = max(cycles) if cycles and functional_pass else None
    start = int(next(x.split()[0] for x in (work / "run/out/uctl_inst.log").read_text().splitlines()
                     if x and not x.startswith("#")))
    limit = {(1, 2, 6, 6, 2, 3, 3): 1500, (1, 2, 8, 8, 2, 3, 3): 5839}.get(shape.values())
    if functional_pass and sorted(set(burst_intervals)) != [1]:
        errors.append("八点核心乘积突发未保持逐拍连续")
    if end is not None and limit is not None and (end - start > limit if limit == 1500 else end - start >= limit):
        errors.append(f"端到端{end-start}拍未达到本规模{limit}拍目标")
    return dict(case=CASE, profile=PROFILE, pass_=not errors, functional_pass=functional_pass,
                performance_limit=limit, errors=errors, bit_match=matches,
                bit_mismatch=sum(v != expected[i] for i, (_, v) in actual.items()), extra_beats=extra,
                missing_beats=missing, e2e_start=start, e2e_end=end,
                e2e_delay=None if end is None else end - start,
                mean_output_interval=None if len(cycles) < 2 else (max(cycles) - min(cycles)) / (len(cycles) - 1),
                net=None if len(cycles) < 2 else (max(cycles) - min(cycles)) / (len(cycles) - 1) * shape.outputs / shape.products,
                core_burst_intervals=sorted(set(burst_intervals)),
                core_round_intervals=sorted(set(round_intervals)),
                standard_bit_differences=sum(x != y for x, y in zip(expected, standard)),
                max_abs_error_vs_standard=max(abs(f32(x) - f32(y)) for x, y in zip(expected, standard)),
                actual=actual)


def print_result(work, shape, result):
    print(f"{CASE}：运行期原始输入FP32卷积（Mixed / UPT0）")
    print(f"root           : {work}")
    print(f"shape          : {shape.values()}")
    print(f"outputs        : {len(result['actual'])}/{shape.outputs}")
    for error in result["errors"][:8]: print(f"  error: {error}")
    print("\n=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g}")
    print("\n=== PERFORMANCE (Mixed / UPT0) ===")
    print("upu count      : 8")
    print(f"input num      : {shape.products} products ({shape.outputs} outputs)")
    print(f"net throughput : {result['net']:.4g} cyc/product" if result["net"] is not None else "net throughput : N/A")
    print(f"e2e start      : cyc={result['e2e_start']} (UCTL first instruction)")
    print(f"e2e end        : cyc={result['e2e_end']} (最终业务写地址/写数据同拍握手，实际静态路由)")
    print(f"e2e delay      : {result['e2e_delay']} cycles" if result["e2e_delay"] is not None else "e2e delay      : N/A")
    print(f"e2e throughput : {result['e2e_delay']/shape.products:.4g} cyc/product" if result["e2e_delay"] is not None else "e2e throughput : N/A")
    print(f"core burst II  : {result['core_burst_intervals']} cycles/product (每轮八项内部，轮间另有控制开销)")
    print(f"block round II : {result['core_round_intervals']} cyc/8-point round (块头后自主推进，K=1时无轮间样本)")
    if result["mean_output_interval"] is not None:
        print(f"mean write gap : {result['mean_output_interval']:.4g} cyc/output (完整最终写流平均间隔)")
    print("\n=== SUMMARY ===")
    for key in ["bit_match", "bit_mismatch", "extra_beats", "missing_beats"]: print(f"{key:<14}: {result[key]}")
    print(f"RESULT        : {'PASS' if result['pass_'] else 'FAIL'}")


def save_result(work, shape, info, result, expected, standard, publish=False):
    out = io.StringIO()
    with redirect_stdout(out): print_result(work, shape, result)
    text = out.getvalue() + "\nCONFIGURATION\n" + json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    text += "\nindex\tcycle\tcmodel_hex\tupu_hex\tstandard_hex\tmatch\n"
    for i, value in enumerate(expected):
        actual = result["actual"].get(i)
        cycle, word = actual if actual else (None, None)
        text += f"{i}\t{cycle}\t{value:08x}\t{word:08x}\t{standard[i]:08x}\t{word == value}\n" if actual else f"{i}\tMISSING\t{value:08x}\tMISSING\t{standard[i]:08x}\tFalse\n"
    (work / "bitmatch.txt").write_text(text, encoding="utf-8")
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if publish: (CASE_DIR / "bitmatch.txt").write_text(text, encoding="utf-8")


def prepare(work, shape, distribution, seed):
    work.mkdir(parents=True, exist_ok=False)
    (work / "run/in").mkdir(parents=True); (work / "run/out").mkdir()
    tree = ast.parse((ROOT / "run/scripts/run_sim.py").read_text(encoding="utf-8"))
    names = next(ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "HEX_NAMES" for t in x.targets))
    for name in names: write_hex(work / "run/in" / name, [0] * 1024)
    a, b = inputs(shape, distribution, seed)
    for bank, values in enumerate([list(shape.values()), a, b]):
        prog_hex.put(work, "udm", values + [0] * (1024 - len(values)), upt=0, index=bank)
    prog_hex.put(work, "udm", [0x7fc00001] * 1024, upt=0, index=3)
    snapshot_sources(work)
    info = dict(case=CASE, profile=PROFILE, shape=asdict(shape), distribution=distribution,
                seed=seed, upt_count=1, heavy_count=4, medm_count=4,
                model=str(ROOT / "upc_noVCD.vrl"), fp32_profile="cbb_alul_ops_r0p4/RNE/scalar-fmul-fadd")
    (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return a, b, info


def assemble(work):
    wrapper = work / "assemble.v"
    wrapper.write_text('module UASM_run;\n`include "./hw/test/u2chip/u2chip_configure.v"\n'
                       '`include "./hw/test/u2chip/u2chip_common.v"\n`include "./sw/design/uasm/UASM_lib.v"\n'
                       f'`include "./app/aihot/{CASE}/{CASE}.v"\nendmodule\n', encoding="utf-8")
    binary = work / "uasm.vvp"
    command(["/usr/bin/iverilog", "-g2012", "-DAIHOT_EXTERNAL_INPUTS", "-I", str(ROOT),
             "-s", "UASM_run", "-o", str(binary), str(wrapper)], work, work / "assemble-build.log")
    command(["/usr/bin/vvp", str(binary)], work, work / "assemble.log")


def simulate(work):
    binary = ROOT / "upc_noVCD.vrl"
    with binary.open("rb") as f:
        if f.read(4) != b"\x7fELF": raise ValueError("当前模型不是WSL原生ELF程序")
    with tempfile.TemporaryDirectory(prefix="codex_ah23_convolution_", dir="/tmp") as temporary:
        sim = Path(temporary); (sim / "run").mkdir(); (sim / "run/in").symlink_to(work / "run/in", target_is_directory=True)
        (sim / "run/out").mkdir()
        try: command([str(binary)], sim, work / "simulation.log")
        finally:
            selected = {f"dsw_di{i}.log" for i in range(25)} | {f"upu{i}_inst.log" for i in range(8)} | {"uctl_inst.log", "dsw_inst.log"}
            for path in (sim / "run/out").iterdir():
                if path.name in selected: shutil.copy2(path, work / "run/out" / path.name)
    console = (work / "simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(r"FATAL|%Error|Assertion failed|Reached max sim time|readmem.*not found", console, re.I):
        raise ValueError("模型未正常启动/结束或装载错误")


def negative_checks(work, shape, expected):
    """只对已通过的本次真实写流注入错误，不代替设备业务验收。"""
    import copy
    _, _, indices = io_contract(shape)
    original = {i: beats(work / f"run/out/dsw_di{i}.log") for i in [2, 3, 6, 7]}
    baseline = inspect_writes(original, indices, expected)
    if baseline[0]: raise ValueError("负向检查需要完整通过的真实写流")
    rows = []
    for kind in ["wrong_value", "wrong_address", "duplicate_write", "extra_valid_beat"]:
        streams = copy.deepcopy(original)
        if kind == "wrong_value":
            cycle, value = streams[3][0]; streams[3][0] = (cycle, value ^ 1)
        elif kind == "wrong_address":
            cycle, value = streams[2][0]; streams[2][0] = (cycle, value ^ 1)
        else:
            cycle = max(x[0] for i in [2, 3, 6, 7] for x in streams[i]) + 1
            address = streams[2][-1][1] if kind == "duplicate_write" else 0x2000 + min(shape.outputs, 1023)
            streams[2].append((cycle, address)); streams[3].append((cycle, streams[3][-1][1]))
        errors, _, extra, missing, _ = inspect_writes(streams, indices, expected)
        rows.append(dict(injection=kind, rejected=bool(errors), errors=errors[:3], extra=extra, missing=missing))
    result = dict(scope="本次真实写流的检查器负向注入；非新增设备运行", results=rows)
    (work / "negative_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not all(row["rejected"] for row in rows): raise ValueError("检查器未拦截全部四类负向注入")


def run_suite(args):
    root = (args.run_dir or new_work("suite")).resolve(); root.mkdir(parents=True, exist_ok=False)
    cases = [("default-regular", (1, 2, 6, 6, 2, 3, 3), "regular"),
             ("default-random", (1, 2, 6, 6, 2, 3, 3), "random"),
             ("historical", (1, 2, 8, 8, 2, 3, 3), "random"),
             ("nonaligned", (2, 3, 5, 7, 3, 3, 2), "random"),
             ("k1", (1, 1, 3, 3, 1, 1, 1), "random"),
             ("s1", (1, 1, 3, 3, 1, 3, 3), "random")]
    rows = []
    for index, (name, shape, distribution) in enumerate(cases):
        work = root / name
        argv = [sys.executable, str(CASE_DIR / f"{CASE}_check.py"), "--run", "--run-dir", str(work),
                "--shape", *map(str, shape), "--distribution", distribution, "--seed", str(args.seed),
                "--c-model-root", str(args.c_model_root.resolve())]
        if index: argv += ["--reuse-program", str(root / "default-regular")]
        if index == 0: argv += ["--negative-checks"]
        with (root / f"{name}.log").open("w", encoding="utf-8") as out:
            rc = subprocess.run(argv, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, timeout=600).returncode
        result_path = work / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        row = dict(name=name, returncode=rc, functional_pass=result.get("functional_pass", False),
                   pass_=bool(result.get("pass_", False)) and rc == 0,
                   bit_match=result.get("bit_match"), e2e_delay=result.get("e2e_delay"),
                   same_program=index > 0, path=str(work))
        rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    result = dict(scope="同一套CP/DP/DSW/UCTL字节镜像，六组正常输入/形状，软件模型连续ready",
                  pass_=all(row["pass_"] for row in rows), results=rows)
    (root / "suite_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"suite root: {root}")
    print(f"RESULT        : {'PASS' if result['pass_'] else 'FAIL'}")
    return 0 if result["pass_"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", nargs="?", type=Path)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--suite", action="store_true", help="一次装配后执行prompt指定的六组不重装变参")
    ap.add_argument("--negative-checks", action="store_true", help="对本次通过的真实写流做四类负向注入")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--reuse-program", type=Path, help="只复用指定运行的CP/DP/DSW/UCTL镜像，变参不重装")
    ap.add_argument("--shape", nargs=7, type=int, metavar=("N", "C", "H", "W", "OC", "KH", "KW"), default=Shape().values())
    ap.add_argument("--distribution", choices=["regular", "random"], default="regular")
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--c-model-root", type=Path, default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app/c_model")
    ap.add_argument("--cmodel-only", action="store_true")
    ap.add_argument("--publish-report", action="store_true")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel")
    args = ap.parse_args(); model = args.c_model_root.resolve()
    if args.suite: return run_suite(args)
    if args.run or args.cmodel_only:
        shape = Shape(*args.shape); work = (args.run_dir or new_work("host" if args.cmodel_only else args.distribution)).resolve()
        a, b, info = prepare(work, shape, args.distribution, args.seed)
        expected, standard = reference(model, work, shape, a, b)
        if args.cmodel_only:
            result = dict(scope="host C/cmodel only; UPU NOT RUN", shape=asdict(shape), outputs=shape.outputs,
                          model_C_bit_differences=sum(x != y for x, y in zip(expected, standard)),
                          max_abs_error=max(abs(f32(x) - f32(y)) for x, y in zip(expected, standard)))
            (work / "cmodel_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result, ensure_ascii=False)); print(f"root: {work}"); return 0
        if args.reuse_program:
            original = args.reuse_program.resolve()
            if (original / f"{CASE}.v").read_bytes() != (CASE_DIR / f"{CASE}.v").read_bytes():
                raise ValueError("复用镜像的汇编源码与当前交付源码不同")
            names = ["uctl_iram_init.hex", "dsw_iram_init.hex"] + [f"upu{i}_{kind}_iram_init.hex"
                     for i in range(8) for kind in ["cp", "dp"]]
            for name in names:
                before = (original / "run/in" / name).read_bytes()
                (work / "run/in" / name).write_bytes(before)
                if (work / "run/in" / name).read_bytes() != before:
                    raise ValueError(f"复用程序镜像不一致：{name}")
            info["program_source"] = str(original)
            (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            assemble(work)
        simulate(work)
    elif args.root or args.run_dir:
        work = (args.root or args.run_dir).resolve(); shape, a, b = read_inputs(work)
        info = json.loads((work / "inputs.json").read_text())
        if info.get("profile") != PROFILE: raise ValueError("历史预展开版本不能作为当前运行期版本验收")
        expected = read_hex(work / "run/out/cmodel.hex"); standard = read_hex(work / "run/out/standard.hex")
    else:
        public = Path.cwd().resolve(); log = Path(os.environ.get("PUT_CASE_LOG") or public / "run/out/run_sim.log").resolve()
        if not log.is_relative_to(public): raise ValueError("公共日志不属于本次运行目录")
        console = log.read_text(encoding="utf-8")
        if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
                r"FATAL|%Error|Assertion failed|Reached max sim time|readmem.*not found", console, re.I):
            raise ValueError("公共模型未正常启动/结束或输入装载错误")
        shape, a, b = read_inputs(public); work = new_work("public"); work.mkdir(parents=True, exist_ok=False)
        for folder in ["run/in", "run/out"]: (work / folder).mkdir(parents=True)
        for path in (public / "run/in").glob("*.hex"): shutil.copy2(path, work / "run/in" / path.name)
        selected = {f"dsw_di{i}.log" for i in range(25)} | {f"upu{i}_inst.log" for i in range(8)} | {"uctl_inst.log", "dsw_inst.log"}
        for name in selected: shutil.copy2(public / "run/out" / name, work / "run/out" / name)
        shutil.copy2(log, work / "simulation.log"); snapshot_sources(work)
        info = dict(case=CASE, profile=PROFILE, shape=asdict(shape), entry="public", public_root=str(public), public_log=str(log))
        (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        expected, standard = reference(model, work, shape, a, b)
    actual_shape, actual_a, actual_b = read_inputs(work)
    if (actual_shape, actual_a, actual_b) != (shape, a, b): raise ValueError("装配覆盖了本次运行的原始输入")
    result = inspect(work, shape, a, b, expected, standard)
    if args.negative_checks and result["functional_pass"]: negative_checks(work, shape, expected)
    if args.reference == "standard" and any(value != standard[i] for i, (_, value) in result["actual"].items()):
        result["errors"].append("显式标准C逐位比较失败"); result["pass_"] = False
    print_result(work, shape, result)
    if args.run or not (args.root or args.run_dir):
        save_result(work, shape, info, result, expected, standard,
                    args.publish_report or info.get("entry") == "public")
    return 0 if result["pass_"] else 1


if __name__ == "__main__":
    try: raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}\nRESULT        : FAIL"); raise SystemExit(1)
