#!/usr/bin/env python3
"""ah22 公共 FP32 检查，读取本次装配输入，保存独立 C/cmodel 与全部实际输出。

原 A-grade 检查器的 EXPECT=None 入口始终失败；现改为完整参考和逐项失败记录。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-12：增加路线B主机参考检查；默认设备入口仍须完整写回证据。
修订 2026-11-03：公共检查接口接入；现有 .v 仍为历史整数替代，完整 FP32 部署未完成。
历史右移程序保留原身份；当前设备检查必须匹配路线B和完整UDM写口。
修订 2026-11-12：运行期参数、LCG源流及完整MWA/MWD检查；功能与性能分别报告。
"""
from __future__ import annotations
import prog_hex

import atexit
import argparse
from contextlib import redirect_stdout
import io
import ctypes as ct
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import struct
import subprocess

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
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah22_gaussian"
WRITEBACK_PROFILE = "udm_gaussian_direct_phase_v1"


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", x))[0]


def write_hex(path: Path, data: list[int]) -> None:
    path.write_text("".join(f"{v:08x}\n" for v in data), encoding="utf-8")


def read_hex(path: Path) -> list[int]:
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def command(argv: list[str], cwd: Path, log: Path) -> None:
    with log.open("w", encoding="utf-8") as out:
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=120)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def reference(model: Path, work: Path, a: list[int], b: list[int],
              n: int) -> tuple[list[int], list[int]]:
    case_dir = Path(__file__).resolve().parent
    so = work / "reference.so"
    command(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
             "-fno-fast-math", "-ffp-contract=off", "-DAIHOT_NO_MAIN",
             "-I", str(model / "include"), str(case_dir / f"{CASE}.c"),
             str(case_dir / f"{CASE}_cmodel.c"),
             *[str(model / "src" / src) for src in SOURCES], "-lm", "-o", str(so)],
            work, work / "reference-build.log")
    lib = ct.CDLL(str(so))
    yy = (ct.c_uint32 * n)()
    fy = (ct.c_uint32 * n)()
    fn = lib.gaussian_fp32_cmodel
    fn.argtypes = [ct.POINTER(ct.c_uint32), ct.c_int, ct.c_uint32, ct.c_uint32]
    fn.restype = None
    fn(yy, n, b[0], b[1])
    fn = lib.gaussian_fp32
    fn.argtypes = [ct.POINTER(ct.c_float), ct.c_int, ct.c_uint32, ct.c_float]
    fn.restype = None
    fn(ct.cast(fy, ct.POINTER(ct.c_float)), n, b[0], f32(b[1]))
    status = getattr(lib, f"{CASE}_cmodel_status")
    status.argtypes = []
    status.restype = ct.c_uint32
    if status() != 0:
        raise ValueError("独立 cmodel 返回数值域或转换错误")
    expected, standard = list(yy), list(fy)
    write_hex(work / "run/out/cmodel.hex", expected)
    write_hex(work / "run/out/standard.hex", standard)
    return expected, standard


def beats(path: Path) -> list[tuple[int, int]]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 4:
            raise ValueError(f"无效输出行：{line}")
        cycle, valid, data, ready = parts
        if valid == "1":
            if ready != "1":
                raise ValueError("本用例验收需要连续就绪，出现反压")
            result.append((int(cycle), int(data, 16)))
    return result


def host_reference_check(model: Path, n: int, seed: int, minimum: float) -> int:
    """独立递推、偏置转换配方对照逐项初始化的 C 模型；不声称设备通过。"""
    minimum_bits = u32(minimum)
    if not 1 <= n <= 1024 or not 0 <= seed <= 0xffffffff or not 0 < f32(minimum_bits) < 1:
        raise ValueError("需要 1<=n<=1024、uint32 seed、0<min_uniform<1")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f-cmodel")
    work = _scratch(stamp)
    (work / "run/out").mkdir(parents=True, exist_ok=False)
    expected, standard = reference(model, work, [], [seed, minimum_bits], n)
    lib = ct.CDLL(str(work / "reference.so"))

    class Word(ct.Structure):
        _fields_ = [("y", ct.c_uint32), ("flags", ct.c_uint32)]

    for name, types in (("alu_fsub", [ct.c_uint32] * 2 + [ct.c_int]),
                        ("alu_fmul", [ct.c_uint32] * 2 + [ct.c_int]),
                        ("alu_sfu_alg", [ct.c_int, ct.c_uint32, ct.c_int]),
                        ("alu_cordic_alg", [ct.c_uint32])):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = types, Word

    def uniform(raw: int) -> int:
        return lib.alu_fsub(0x3f000000 | (raw & 0x7fffff),
                            0 if raw & 0x800000 else 0x3f000000, 0).y

    def cosine(low: int) -> int:
        return lib.alu_fsub(0x43800000 | ((low ^ 0x8000) & 0xffff), 0x43808000, 0).y

    # 仅检查转换分段的代表点及本次真实生成值，不做全空间扫描。
    for raw in (0, 1, 0x7ffffe, 0x7fffff, 0x800000, 0x800001, 0xffffff):
        if uniform(raw) != u32(raw / 16777216.0):
            raise ValueError(f"均匀数偏置转换不符：{raw:08x}")
    for low in (0, 1, 0x7fff, 0x8000, 0xffff):
        signed = low if low < 0x8000 else low - 65536
        if cosine(low) != u32(signed / 32768.0):
            raise ValueError(f"Q1.15偏置转换不符：{low:04x}")

    mask = 0xffffffff
    first = ((seed + 2891336453) * 1664525 + 1013904223) & mask
    second = (first * 1664525 + 1013904223) & mask
    recipe, clamp_count = [], 0
    for i in range(n):
        direct_first = ((seed + i * 747796405 + 2891336453) * 1664525 + 1013904223) & mask
        direct_second = (direct_first * 1664525 + 1013904223) & mask
        if (first, second) != (direct_first, direct_second):
            raise ValueError(f"LCG增量递推不符：i={i}")
        raw = first & 0xffffff
        uniform_bits = uniform(raw)
        if uniform_bits != u32(raw / 16777216.0):
            raise ValueError(f"真实均匀数转换不符：i={i}")
        clamp_count += uniform_bits < minimum_bits
        uu = max(uniform_bits, minimum_bits)
        logarithm = lib.alu_sfu_alg(4, uu, 0).y
        radius = lib.alu_sfu_alg(2, lib.alu_fmul(0xc0000000, logarithm, 0).y, 0).y
        low = lib.alu_cordic_alg((second << 8) & mask).y & 0xffff
        signed = low if low < 0x8000 else low - 65536
        cos_bits = cosine(low)
        if cos_bits != u32(signed / 32768.0):
            raise ValueError(f"真实CORDIC输出转换不符：i={i}")
        recipe.append(lib.alu_fmul(radius, cos_bits, 0).y)
        first = (first + 1338978865) & mask
        second = (second + 2186154621) & mask
    mismatches = [i for i, (a, b) in enumerate(zip(recipe, expected)) if a != b]
    if not all(math.isfinite(f32(x)) for x in expected + standard):
        raise ValueError("正常输入的完整输出包含非有限数")
    errors = [abs(f32(a) - f32(b)) for a, b in zip(expected, standard)]
    worst = max(range(n), key=errors.__getitem__)
    result = {"case": CASE, "entry": "cmodel-only", "device_run": False,
              "profile": "direct-lcg-phase-v1", "n": n, "seed": seed,
              "c_model_root": str(model),
              "min_uniform_hex": f"{minimum_bits:08x}", "clamped_items": clamp_count,
              "recipe_matches": n - len(mismatches), "mismatch_indices": mismatches,
              "max_abs_error_vs_standard": errors[worst], "worst_index": worst,
              "pass": not mismatches}
    (work / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["路线B主机参考检查；未执行UPU，不能作为设备验收。", json.dumps(result, indent=2, ensure_ascii=False),
             "index\tcmodel_hex\trecipe_hex\tstandard_hex\tabs_error"]
    lines += [f"{i}\t{expected[i]:08x}\t{recipe[i]:08x}\t{standard[i]:08x}\t{errors[i]:.12g}" for i in range(n)]
    (work / "cmodel_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"HOST REFERENCE: {'PASS' if not mismatches else 'FAIL'} {n-len(mismatches)}/{n}; "
          f"max_abs_error={errors[worst]:.12g}, index=worst, clamped={clamp_count}")
    print(f"UPU: NOT RUN\nartifacts: {work}")
    return 1 if mismatches else 0



def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """检查公共入口本次产物；独立运行目录直接保存，不重复嵌套归档。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir():
        public_root = ROOT
    parameters = prog_hex.words(public_root, "udm", upt=0)[:3]
    if len(parameters) != 3:
        raise ValueError("bank0必须包含n、seed、min_uniform")
    n, seed, minimum = parameters
    if not 1 <= n <= 1024 or not 0 <= seed <= 0xffffffff or not 0 < f32(minimum) < 1:
        raise ValueError(f"运行期参数不属于已约定范围：{parameters}")
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError("模型日志不属于本次运行目录")
    console = log.read_text(encoding="utf-8")
    if (">> Simulation Start" not in console or ">> Simulation End" not in console
            or re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.I)):
        raise ValueError("本次装配/模型日志不完整、用例身份不符或模型运行异常")
    # release vvp+prog.hex may omit the route-B banner printed by main-repo UASM flow
    if "/run/compiler-ai/aihot/ah22_gaussian/" in public_root.as_posix():
        work = public_root
    else:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f-public")
        work = _scratch(stamp)
        work.mkdir(parents=True, exist_ok=False)
        for relative in ("run/in", "run/out"):
            src = public_root / relative
            dst = work / relative
            dst.mkdir(parents=True, exist_ok=True)
            for path in src.iterdir():
                if path.suffix == ".vcd" or not path.exists():
                    continue
                if path.is_symlink() and not path.exists():
                    continue
                target = dst / path.name
                if path.is_dir():
                    shutil.copytree(path, target, dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("*.vcd"),
                                    ignore_dangling_symlinks=True)
                elif path.is_file():
                    try:
                        shutil.copy2(path, target)
                    except OSError:
                        continue
        shutil.copy2(log, work / "simulation.log")
        for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
            shutil.copy2(Path(__file__).with_name(name), work / name)
    info = {"case": CASE, "entry": "public", "writeback_profile": WRITEBACK_PROFILE,
            "n": n, "algorithm_seed": seed, "min_uniform_hex": f"{minimum:08x}",
            "input_source": "本次模型加载的UDM bank0[0..2]，三个参数均为运行期输入",
            "public_root": str(public_root), "public_log": str(log),
            "c_model_root": str(model), "numerical_profile": "fp32-rne/native-log-sqrt/direct-lcg-phase/cordic-q15",
            "observation": "连续ready；最终写口DSW DO27(MWA)/DO28(MWD)，不增加结果回读"}
    (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    expected, standard = reference(model, work, [], [seed, minimum], n)
    return work, info, expected, standard


def compare_run(work: Path, info: dict, expected: list[int], standard: list[int], reference_name: str) -> tuple[dict, list, list]:
    n, seed = info["n"], info["algorithm_seed"]
    if len(expected) != n or len(standard) != n:
        raise ValueError("独立参考没有覆盖本次完整n项输出")
    if not all(math.isfinite(f32(value)) for value in expected + standard):
        raise ValueError("正常参数的独立参考含非有限输出")
    address = beats(work / "run/out/dsw_do27.log")
    actual = beats(work / "run/out/dsw_do28.log")
    target = expected if reference_name == "cmodel" else standard
    mismatches = [i for i, (want, (_, got)) in enumerate(zip(target, actual)) if want != got]
    address_errors = [i for i, (_, value) in enumerate(address) if value != 0x800 + i]
    pair_errors = [i for i, (a, d) in enumerate(zip(address, actual)) if a[0] != d[0]]
    parameters = [n, seed, int(info["min_uniform_hex"], 16)]
    requests = beats(work / "run/out/dsw_do26.log")
    returns = beats(work / "run/out/dsw_di20.log")
    parameter_reads_ok = ([value for _, value in requests] == [0x400, 0x401, 0x402]
                          and [value for _, value in returns] == parameters)
    phases1, phases2 = [], []
    for i in range(n):
        state = (seed + i * 747796405 + 2891336453) & 0xffffffff
        first = (state * 1664525 + 1013904223) & 0xffffffff
        second = (first * 1664525 + 1013904223) & 0xffffffff
        phases1.append((first << 8) & 0xffffffff)
        phases2.append((second << 8) & 0xffffffff)
    source1, source2 = beats(work / "run/out/dsw_di2.log"), beats(work / "run/out/dsw_di6.log")
    source_ok = ([value for _, value in source1] == phases1 and [value for _, value in source2] == phases2)
    intervals = sorted(set(b[0] - a[0] for a, b in zip(source1, source1[1:])))
    output_intervals = sorted(set(b[0] - a[0] for a, b in zip(actual, actual[1:])))
    control_log = work / "run/out/uctl_inst.log"
    start = next((int(line.split()[0]) for line in control_log.read_text().splitlines()
                  if line.strip() and not line.startswith("#")), None)
    end = actual[-1][0] if actual and len(actual) == len(address) and not pair_errors else None
    differences = [abs(f32(a) - f32(b)) for a, b in zip(expected, standard)]
    worst = max(range(n), key=differences.__getitem__)
    result = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "reference": reference_name,
              "expected": n, "actual": len(actual), "actual_addresses": len(address),
              "bit_match": min(n, len(actual)) - len(mismatches), "mismatches": len(mismatches),
              "mismatch_indices": mismatches, "extra_beats": max(0, len(actual)-n),
              "missing_beats": max(0, n-len(actual)), "address_error_indices": address_errors,
              "pair_error_indices": pair_errors, "parameter_reads_verified": parameter_reads_ok,
              "lcg_sources_verified": source_ok, "input_intervals": intervals,
              "output_intervals": output_intervals, "upu_count": 8,
              "max_abs_error_vs_standard": differences[worst], "worst_index": worst,
              "standard_bit_differences": sum(a != b for a, b in zip(expected, standard)),
              "first_output": actual[0][0] if actual else None, "last_output": actual[-1][0] if actual else None,
              "mean_cycles_per_output": (actual[-1][0]-actual[0][0])/(len(actual)-1) if len(actual)>1 else None,
              "e2e_start_cycle": start, "e2e_end_cycle": end,
              "e2e_delay": end-start if end is not None and start is not None else None,
              "e2e_throughput": (end-start)/n if end is not None and start is not None else None}
    result["pass"] = (len(actual) == n and len(address) == n and not mismatches and not address_errors
                      and not pair_errors and source_ok and parameter_reads_ok and start is not None)
    result["final_udm_write_verified"] = result["pass"]
    result["ii1_observed"] = result["pass"] and intervals == [1] and output_intervals == [1]
    return result, address, actual


def print_report(result: dict, work: Path, *, show_perf: bool = True) -> None:
    print("ah22 Gaussian：单UPT混合流水，运行期参数，直接调用硬件CORDIC")
    print(f"artifacts      : {work}")
    print(f"parameter read : {result['parameter_reads_verified']}")
    print(f"LCG source     : {result['lcg_sources_verified']}")
    print(f"MWA/MWD count  : {result['actual_addresses']}/{result['actual']}")
    print(f"address errors : {result['address_error_indices'][:8]}")
    print(f"pair errors    : {result['pair_error_indices'][:8]}")
    print("=== NUMERICAL (cmodel / standard C) ===")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.12g}, index=result['worst_index']")
    print(f"bit differences: {result['standard_bit_differences']}")
    if show_perf:
        print("=== PERFORMANCE (Mixed / UPT0) ===")
        print(f"upu count      : {result['upu_count']}")
        print(f"input num      : {result['expected']} Gaussian results")
        print(f"input intervals: {result['input_intervals']} (LCG s1 phase source DI2, cycles)")
        print(f"write intervals: {result['output_intervals']} (UDM MWD DO28, cycles)")
        net = result["mean_cycles_per_output"]
        print(f"net throughput : {net:.4g} cyc/result" if net is not None else "net throughput : N/A (n=1或无输出)")
        print(f"e2e start      : {result['e2e_start_cycle']} (本UPT UCTL首指令)")
        print(f"e2e end        : {result['e2e_end_cycle']} (末笔MWA/MWD同拍握手日志，不代表物理SRAM内部写沿)")
        print(f"e2e delay      : {result['e2e_delay']} cycles")
        value = result["e2e_throughput"]
        print(f"e2e throughput : {value:.4g} cyc/result" if value is not None else "e2e throughput : N/A")
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['bit_match']}")
    print(f"bit_mismatch  : {result['mismatches']}")
    print(f"extra_beats   : {result['extra_beats']}")
    print(f"missing_beats : {result['missing_beats']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")


def save_report(work: Path, info: dict, result: dict, expected: list[int], standard: list[int],
                address: list, actual: list, summary: str) -> None:
    lines = [summary.rstrip(), "", "CONFIGURATION", json.dumps(info, ensure_ascii=False, indent=2), "",
             "index\tmwa_cycle\tmwa_hex\tmwd_cycle\tcmodel_hex\tupu_hex\tstandard_hex\tabs_model_C"]
    for i in range(max(len(expected), len(actual), len(address))):
        a = address[i] if i < len(address) else None
        d = actual[i] if i < len(actual) else None
        m = expected[i] if i < len(expected) else None
        s = standard[i] if i < len(standard) else None
        lines.append("\t".join([str(i), str(a[0]) if a else "NA", f"{a[1]:08x}" if a else "NA",
                                str(d[0]) if d else "NA", f"{m:08x}" if m is not None else "NA",
                                f"{d[1]:08x}" if d else "NA", f"{s:08x}" if s is not None else "NA",
                                f"{abs(f32(m)-f32(s)):.12g}" if m is not None and s is not None else "NA"]))
    report = "\n".join(lines) + "\n"
    (work / "bitmatch.txt").write_text(report, encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(report, encoding="utf-8")
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="ah22运行期Gaussian检查")
    parser.add_argument("root", nargs="?", help="重放新数值合同的已有运行，不改写历史报告")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--c-model-root", type=Path, default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app/c_model")
    parser.add_argument("--reference", choices=("cmodel", "standard"), default="cmodel")
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--cmodel-only", action="store_true")
    parser.add_argument("--n", type=int, default=64, help="主机参考检查参数；设备参数来自本次UDM镜像")
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=12345)
    parser.add_argument("--min-uniform", type=float, default=1e-7)
    args = parser.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要cbb_alul_ops_r0p4")
    if args.cmodel_only:
        if args.root or args.run_dir:
            raise ValueError("--cmodel-only不与设备重放目录混用")
        return host_reference_check(model, args.n, args.seed, args.min_uniform)
    replay = bool(args.root or args.run_dir)
    if replay:
        work = Path(args.run_dir or args.root).resolve()
        info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if info.get("case") != CASE or info.get("writeback_profile") != WRITEBACK_PROFILE:
            raise ValueError("旧运行保留原数值/输出身份，请使用原归档检查器")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放已有运行，不代表重新验证当前交付源码。")
    else:
        if not Path(__file__).with_name(CASE + ".v").is_file():
            raise ValueError("完整Gaussian汇编不存在")
        work, info, expected, standard = public_run(model)
    result, address, actual = compare_run(work, info, expected, standard, args.reference)
    report = io.StringIO()
    with redirect_stdout(report):
        print_report(result, work, show_perf=not args.no_perf)
    print(report.getvalue(), end="")
    if not replay:
        save_report(work, info, result, expected, standard, address, actual, report.getvalue())
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, OverflowError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}\nRESULT        : FAIL")
        raise SystemExit(1)
