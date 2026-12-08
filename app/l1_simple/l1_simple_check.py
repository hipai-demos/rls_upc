#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
# 公共接口修订：2026/10/22，Codex。检查器按注册名命名，产物保存实际检查器。
# 无参数公共运行、同目录最简 C、标准回归字段和逐例产物保留。
# 修订：r0p10，Codex，2026/10/28。无VCD主路径检查完整观察窗和UCTL镜像/结束，归档只保存本次模型日志。
# 修订：r0p9，Codex，2026/10/28。完整有效流同时核对 ready，拒绝坏行和不连续周期。
# 修订：r0p8，Codex，2026/10/26。按完整实现输出实际部署的 UPU 总数量。
# 修订：r0p7，Codex，2026/10/26。合并 Heavy/UPT0、Medm/UPT1 的结果检查。
# 保留原完整 vld 结果流比较及端到端计时口径；两边独立调用同目录 C 参考。
"""l1_simple：同次检查 UPT0 Heavy 与 UPT1 Medm。"""

from __future__ import annotations
import prog_hex

import argparse
import atexit
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HEX_LINE = re.compile(r"^[0-9a-fA-F]+$")
# mapping: N, s, UPT0 bank, UPT1 bank
MAP_N = 0x10
MAP_S = 0x12340000
MAP_HEAVY_BANK = 0x0
MAP_MEDM_BANK = 0x2
IN_LEN = MAP_N
UPU0_PIPE_FILL = 7
UPU4_PIPE_FILL = 3
UCTL_BOOT_SKEW = 4
# 最后一项记录该完整实现使用的 (UPT 编号, UPU 编号)，与 .v 的部署对应。
# 同一物理 UPU 的 CP/DP 或多个阶段只计一次；DSW、UCTL 和空闲 UPU 不计入。
CHANNELS = (
    ("Heavy / UPT0", "", 0, "dsw_di1.log", "dsw_di9.log", "ref_out.hex", ((0, 0), (0, 1))),
    ("Medm / UPT1", "upt1_", 2, "dsw_di9.log", "dsw_di1.log", "ref_out.hex", ((1, 4), (1, 5))),
)


def load_ref_hex(path: Path) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}\n"
            "  hint: run UASM + sim first (python3 run_all.py -case <name>) "
            "to generate ref_out.hex and dsw_di*.log"
        )
    vals: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not HEX_LINE.match(line):
            raise ValueError(f"{path}: invalid hex line: {line!r}")
        vals.append(int(line, 16))
    return vals


def load_dsw_vld_data(path: Path, *, through_cycle: int | None = None) -> list[tuple[int, int]]:
    """保留全部有效项；未接受、坏行和未知有效数据直接失败，不过滤后凑数。"""
    if not path.is_file():
        raise FileNotFoundError(path)
    beats: list[tuple[int, int]] = []
    data_first = None
    previous_cycle = -1
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "cyc data vld rdy" in line:
                data_first = True
            elif "cyc vld data rdy" in line:
                data_first = False
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(f"DSW 日志应有四列：{path}: {line}")
        cyc = int(parts[0])
        if cyc != previous_cycle + 1:
            raise ValueError(f"DSW 日志周期不连续：{path}: {line}")
        previous_cycle = cyc
        # "# cyc data vld rdy" or "# cyc vld data rdy"
        modern = not data_first if data_first is not None else (
            parts[1] in ("0", "1") and parts[2] not in ("0", "1"))
        if modern:
            vld, data_tok, rdy = parts[1], parts[2], parts[3]
        else:
            data_tok, vld, rdy = parts[1], parts[2], parts[3]
        if vld not in ("0", "1") or rdy not in ("0", "1"):
            raise ValueError(f"DSW 握手字段未知：{path}: {line}")
        if vld != "1":
            continue
        if rdy != "1" or not re.fullmatch(r"[0-9a-fA-F]{1,8}", data_tok):
            raise ValueError(f"DSW 有效项未接受或数据未知：{path}: {line}")
        beats.append((cyc, int(data_tok, 16)))
    if previous_cycle < 0:
        raise ValueError(f"DSW 日志没有逐拍观察：{path}")
    if through_cycle is not None and previous_cycle < through_cycle:
        raise ValueError(f"DSW 日志未覆盖 UCTL 结束周期{through_cycle}：{path}")
    return beats


def load_uctl_bounds(path: Path, image) -> tuple[int, int]:
    """从周期0连续核对本次UCTL镜像，要求唯一WS_SIMEND。"""
    instructions = list(image) if isinstance(image, (list, tuple)) else load_ref_hex(image)
    last_cycle, finish = -1, None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split()
        if len(parts) != 3:
            raise ValueError(f"UCTL 日志应有三列：{path}: {raw}")
        cycle, pc, instruction = int(parts[0]), int(parts[1]), int(parts[2], 16)
        if cycle != last_cycle + 1 or not 0 <= pc < len(instructions) or instruction != instructions[pc]:
            raise ValueError(f"UCTL 周期不连续或指令与本次镜像不符：{path}: {raw}")
        last_cycle = cycle
        if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15:
            if finish is not None:
                raise ValueError(f"UCTL 重复执行 WS_SIMEND：{path}")
            finish = cycle
    if finish is None:
        raise ValueError(f"UCTL 未到达 WS_SIMEND：{path}")
    return 0, finish


def compute_performance(
    name: str,
    log_path: Path,
    uctl_start_cyc: int,
    in_len: int = IN_LEN,
    *,
    used_upus: tuple[tuple[int, int], ...],
) -> dict:
    """Net/e2e throughput from dsw vld=1 beats and uctl first-inst cycle."""
    beats = load_dsw_vld_data(log_path)
    cycs = [c for c, _ in beats]
    n_out = len(cycs)

    if n_out >= 2:
        gaps = [cycs[i + 1] - cycs[i] for i in range(n_out - 1)]
        net_throughput = sum(gaps) / len(gaps)
    elif n_out == 1:
        net_throughput = None
    else:
        net_throughput = None

    if n_out >= 1:
        last_out_cyc = cycs[-1]
        e2e_end_cyc = last_out_cyc + 2
        e2e_delay = e2e_end_cyc - uctl_start_cyc
        e2e_throughput = e2e_delay / in_len if in_len else None
    else:
        last_out_cyc = None
        e2e_end_cyc = None
        e2e_delay = None
        e2e_throughput = None

    return {
        "name": name,
        "upu_count": len(set(used_upus)),
        "log": log_path,
        "input_num": in_len,
        "n_out": n_out,
        "first_out_cyc": cycs[0] if cycs else None,
        "last_out_cyc": last_out_cyc,
        "net_throughput": net_throughput,
        "uctl_start_cyc": uctl_start_cyc,
        "e2e_end_cyc": e2e_end_cyc,
        "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_throughput,
    }


def print_performance_row(row: dict) -> None:
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print(f"upu count      : {row['upu_count']}")
    print(f"log            : {row['log']} ({row['n_out']} vld=1 beats)")
    print(f"input num      : {row['input_num']} (__in_len)")
    if row["net_throughput"] is None:
        hint = "need >=2 vld beats" if row["n_out"] >= 2 else "need >=1 vld beat"
        print(f"net throughput : N/A ({hint})")
    else:
        print(f"net throughput : {row['net_throughput']:.4g} cyc/result")
    print(
        f"e2e start      : cyc={row['uctl_start_cyc']} "
        "(uctl first inst after reset)"
    )
    if row["e2e_end_cyc"] is None:
        print("e2e end        : N/A (no vld=1 output)")
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        print(
            f"e2e end        : cyc={row['e2e_end_cyc']} "
            f"(last vld beat cyc={row['last_out_cyc']} + 2 原统计补偿)"
        )
        print(f"e2e delay      : {row['e2e_delay']} cycles")
        print(
            f"e2e throughput : {row['e2e_throughput']:.4g} cyc/input "
            "(e2e_delay / input_num)"
        )
    print()


def compare_pair(
    name: str,
    ref_path: Path,
    log_path: Path,
    max_mismatch_print: int = 8,
) -> dict:
    ref = load_ref_hex(ref_path)
    got = load_dsw_vld_data(log_path)
    got_data = [d for _, d in got]
    got_cyc = [c for c, _ in got]

    n_ref = len(ref)
    n_got = len(got_data)
    n_cmp = min(n_ref, n_got)

    match = 0
    mismatch = 0
    mismatch_detail: list[str] = []

    for i in range(n_cmp):
        exp = ref[i]
        act = got_data[i]
        if act < 0:
            mismatch += 1
            if len(mismatch_detail) < max_mismatch_print:
                mismatch_detail.append(
                    f"  [{i}] cyc={got_cyc[i]} exp=0x{exp:08x} got=X"
                )
        elif exp == act:
            match += 1
        else:
            mismatch += 1
            if len(mismatch_detail) < max_mismatch_print:
                mismatch_detail.append(
                    f"  [{i}] cyc={got_cyc[i]} exp=0x{exp:08x} got=0x{act:08x}"
                )

    extra = max(0, n_got - n_ref)
    missing = max(0, n_ref - n_got)

    print(f"=== {name} ===")
    print(f"ref : {ref_path} ({n_ref} words)")
    print(f"log : {log_path} ({n_got} vld=1 beats)")
    print(f"compare_len : {n_cmp}")
    print(f"bit_match   : {match}")
    print(f"bit_mismatch: {mismatch}")
    if extra:
        print(f"extra_beats : {extra} (log has more vld=1 than ref)")
        for i in range(n_ref, min(n_got, n_ref + max_mismatch_print)):
            print(f"  extra[{i}] cyc={got_cyc[i]} data=0x{got_data[i]:08x}")
    if missing:
        print(f"missing_beats: {missing} (ref longer than vld=1 beats)")
        for i in range(n_cmp, min(n_ref, n_cmp + max_mismatch_print)):
            print(f"  missing[{i}] exp=0x{ref[i]:08x}")
    for line in mismatch_detail:
        print(line)
    if mismatch == 0 and extra == 0 and missing == 0:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")
    print()

    return {
        "name": name,
        "ref": n_ref,
        "got": n_got,
        "match": match,
        "mismatch": mismatch,
        "extra": extra,
        "missing": missing,
        "pass": mismatch == 0 and extra == 0 and missing == 0,
    }

def resolve_root(argument: str | None) -> Path:
    if argument:
        root = Path(argument).expanduser().resolve()
    elif (Path.cwd() / "run/in").is_dir() and (Path.cwd() / "run/out").is_dir():
        root = Path.cwd().resolve()
    else:
        root = next(parent for parent in Path(__file__).resolve().parents
                    if (parent / "run_all.py").is_file())
    if not (root / "run/in").is_dir() or not (root / "run/out").is_dir():
        raise ValueError(f"运行目录缺少 run/in 或 run/out：{root}")
    return root


def save_public_run_artifacts(root: Path) -> None:
    return
    """沿用公共串行回归的逐例保存；独立运行目录已保存本次产物。"""
    source = Path(__file__).resolve().parent
    repo = next(parent for parent in source.parents if (parent / "run_all.py").is_file())
    if root != repo:
        return
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    destination = root / "run/compiler-ai/l1/l1_simple" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    for relative in ("run/in", "run/out"):
        actual = root / relative
        if actual.is_dir():
            shutil.copytree(actual, destination / relative, ignore=shutil.ignore_patterns("*.vcd"))
    actual = simulation_log_path(root)
    if actual.is_file() and not actual.is_relative_to(root / "run/out"):
        shutil.copy2(actual, destination / "simulation.log")
    for filename in ("l1_simple.c", "l1_simple.v", "l1_simple_check.py"):
        shutil.copy2(source / filename, destination / filename)
    print(f"case artifacts : {destination}", flush=True)


def run_c_reference(root: Path, prefix: str, bank: int, n: int, scalar: int) -> list[int]:
    source = Path(__file__).resolve().with_name("l1_simple.c")
    memory = prog_hex.words(root, "udm", upt=prog_hex.upt_index(prefix), index=bank)
    if len(memory) != 1024:
        raise ValueError(f"{prefix}MB{bank} 输入镜像长度应为 1024，实际为 {len(memory)}")
    driver = f'''#include <inttypes.h>
#include <stdio.h>
#include "{source.as_posix()}"
int main(void) {{
    dtype a[1024], output[1024];
    uint32_t word, scalar;
    int n, count;
    if (scanf("%d %d %" SCNx32, &n, &count, &scalar) != 3) return 2;
    if (n < 0 || n > 1024 || count != 1024) return 2;
    for (int i = 0; i < count; ++i) {{
        if (scanf("%" SCNx32, &word) != 1) return 2;
        a[i] = (dtype)word;
    }}
    if (l1_simple(a, output, n, (dtype)scalar) != n) return 3;
    for (int i = 0; i < n; ++i) printf("%08" PRIx32 "\\n", (uint32_t)output[i]);
    return 0;
}}
'''
    with tempfile.TemporaryDirectory(prefix="codex_l1_simple_", dir="/tmp") as temporary:
        work = Path(temporary)
        driver_path = work / "reference.c"
        driver_path.write_text(driver, encoding="utf-8", newline="\n")
        executable = work / "reference"
        built = subprocess.run(
            ["/usr/bin/gcc", "-DL1_REFERENCE_ONLY", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=undefined", "-fno-sanitize-recover=all", str(driver_path),
             "-o", str(executable)], capture_output=True, text=True, encoding="utf-8")
        if built.returncode:
            raise ValueError(f"独立 C 编译失败：\n{built.stderr}")
        data = f"{n} {len(memory)} {scalar:x}\n" + " ".join(f"{word:x}" for word in memory) + "\n"
        result = subprocess.run([str(executable)], input=data, capture_output=True,
                                text=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"独立 C 执行失败：{result.returncode} {result.stderr}")
    (root / f"run/out/{prefix}c_reference.log").write_text(
        f"source: {source}\n" + result.stdout, encoding="utf-8", newline="\n")
    words = [int(word, 16) for word in result.stdout.split()]
    if len(words) != n:
        raise ValueError("独立 C 结果数量错误")
    return words


def simulation_log_path(root: Path) -> Path:
    explicit = os.environ.get("PUT_CASE_LOG")
    path = Path(explicit).expanduser().resolve() if explicit else next(
        (p for p in (root / "simulation.log", root / "run/out/run_sim.log", root / "public.log")
         if p.is_file()), root / "simulation.log")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"模型日志不属于本次运行目录：{path}")
    return path.resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", help="本次运行根目录")
    parser.add_argument("--root", dest="root_override", help="本次运行根目录")
    parser.add_argument("--perf", action="store_true", help="只报告两边性能与结束条件")
    parser.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    parser.add_argument("--cend", action="store_true", help="显示计数配置及两边有效结果数")
    args = parser.parse_args()
    root = resolve_root(args.root_override or args.root)
    atexit.register(save_public_run_artifacts, root)
    console = simulation_log_path(root).read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found", console, re.IGNORECASE):
        raise ValueError("本次模型未正常启动/结束或输入装载出错")
    n, scalar, heavy_bank, medm_bank = MAP_N, MAP_S, MAP_HEAVY_BANK, MAP_MEDM_BANK
    heavy_input = prog_hex.words(root, "udm", upt=0, index=heavy_bank)
    medm_input = prog_hex.words(root, "udm", upt=1, index=medm_bank)
    if heavy_input[:n] != medm_input[:n]:
        raise ValueError("UPT0 Heavy 与 UPT1 Medm 的逻辑输入不同")

    print("l1_simple：UPT0 Heavy + UPT1 Medm，同次运行")
    print(f"root           : {root}")
    print(f"input num      : {n}")
    results = []
    finishes = []
    performance_ok = True
    for name, prefix, bank, output_name, inactive_name, reference_name, used_upus in CHANNELS:
        log_path = root / "run/out" / (prefix + output_name)
        uctl_path = root / "run/out" / (prefix + "uctl_inst.log")
        start, finish = load_uctl_bounds(uctl_path, prog_hex.words(root, "uctl", upt=prog_hex.upt_index(prefix)))
        finishes.append(finish)
        beats = load_dsw_vld_data(log_path, through_cycle=finish)
        if load_dsw_vld_data(root / "run/out" / (prefix + inactive_name), through_cycle=finish):
            raise ValueError(f"{name} 的停用结果通路仍在发布有效数据")
        if not beats or not start <= beats[0][0] <= beats[-1][0] + 2 <= finish:
            raise ValueError(f"{name} 的结果及原统计尾部未在 UCTL 结束前完成")
        gaps = [right[0] - left[0] for left, right in zip(beats, beats[1:])]
        channel_perf_ok = len(beats) == n and all(gap == 1 for gap in gaps)
        performance_ok = performance_ok and channel_perf_ok
        if args.cend:
            fill = UPU0_PIPE_FILL if not prefix else UPU4_PIPE_FILL
            print(f"{name}: FILL=0 EMPT={fill} CEND={n + fill}; results={len(beats)}/{n}")
            print(f"  UCTL CEND={n + UPU0_PIPE_FILL + UCTL_BOOT_SKEW}; tail=20")
        if not args.perf and not args.cend:
            reference = Path(__file__).resolve().with_name("ref_out.hex")
            results.append(compare_pair(name, reference, log_path))
        print(f"{name}: UCTL start={start}, WS_SIMEND={finish}")
        if not args.no_perf and not args.cend:
            print_performance_row(compute_performance(name, log_path, start, n, used_upus=used_upus))
        if not channel_perf_ok:
            print(f"{name}: 主体每拍一项的性能目标未满足")

    if len(set(finishes)) != 1:
        raise ValueError("两套UCTL结束观察点不同")
    if args.cend:
        return 0 if performance_ok else 1
    if args.perf:
        print(f"PERFORMANCE   : {'PASS' if performance_ok else 'FAIL'}")
        return 0 if performance_ok else 1
    all_pass = len(results) == 2 and all(row["pass"] for row in results) and performance_ok
    print("=== SUMMARY ===")
    print("channels      : 2")
    print(f"bit_match     : {sum(row['match'] for row in results)}")
    print(f"bit_mismatch  : {sum(row['mismatch'] for row in results)}")
    print(f"extra_beats   : {sum(row['extra'] for row in results)}")
    print(f"missing_beats : {sum(row['missing'] for row in results)}")
    print(f"RESULT        : {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, StopIteration) as error:
        print(f"ERROR: {error}")
        print("RESULT: FAIL")
        raise SystemExit(1)
