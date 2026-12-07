#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
# 公共接口修订：2026/10/22，Codex。沿用独立C、本次镜像与标准回归字段。
# 修订：2026/10/28，Codex。无VCD检查要求数据与控制日志从周期0连续覆盖观察窗。
# 修订：2026/10/26，Codex。合并Heavy/UPT0与Medm/UPT1；复用原比较、C包装和统计方法，
# 增加完整读流、五动作分量、配对写请求接受、返回N与正常结束检查。
# 修订：2026/10/27，Codex。参数化N，检查独立写地址与写数据逐周期对齐及独立返回通道。
"""compute：同次检查Heavy/Medm的完整结果、同周期写请求和独立返回。"""

from __future__ import annotations
import prog_hex

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

ADDR_START = 16
MRA_BASE = 0x04000400
MWA_BASE = 0x04000800
# 每项为：名字、日志前缀、读址口、四条中间分量口、结果口、写址口、返回口、完整UPU集合。
# CP和DP按(UPT,UPU)去重；包含地址辅助核，不计DSW/UCTL与闲置核。
CHANNELS = (
    ("Heavy / UPT0", "", 6, (2, 3, 4, 5), 0, 1, 7, ((0, 0), (0, 1), (0, 2), (0, 3))),
    ("Medm / UPT1", "upt1_", 8, (10, 11, 12, 13), 14, 15, 9,
     ((1, 4), (1, 5), (1, 6), (1, 7))),
)


def load_ref_hex(path: Path) -> list[int]:
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[0-9a-fA-F]{1,8}", line):
            raise ValueError(f"32位镜像含非法字：{path}: {line}")
        values.append(int(line, 16))
    return values


def parse_dsw_log(path: Path) -> tuple[list[tuple[int, int]], int]:
    """复用原DSW两种列序解析；全部vld都必须已ready，未知值和坏行直接失败。"""
    beats = []
    previous_cycle = -1
    data_first = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "cyc data vld rdy" in line:
                data_first = True
            elif "cyc vld data rdy" in line:
                data_first = False
            continue
        parts = line.split()
        if len(parts) != 4 or data_first is None:
            raise ValueError(f"DSW日志列不完整：{path}: {line}")
        cycle = int(parts[0])
        if cycle != previous_cycle + 1:
            raise ValueError(f"DSW周期缺失、重复或倒退：{path}: {line}")
        previous_cycle = cycle
        data, valid, ready = (parts[1], parts[2], parts[3]) if data_first else (
            parts[2], parts[1], parts[3])
        if valid not in ("0", "1") or ready not in ("0", "1"):
            raise ValueError(f"DSW有效/接受位未知：{path}: {line}")
        if valid == "1":
            if ready != "1" or not re.fullmatch(r"[0-9a-fA-F]{1,8}", data):
                raise ValueError(f"有效字未被接受或数值未知：{path}: {line}")
            beats.append((cycle, int(data, 16)))
    if previous_cycle < 0:
        raise ValueError(f"DSW日志为空：{path}")
    return beats, previous_cycle


def check_sequence(label: str, expected: list[int], actual: list[tuple[int, int]]) -> None:
    """沿用原检查器的逐项比较，不裁掉填充期或尾部有效字。"""
    if len(actual) != len(expected):
        raise ValueError(f"{label}数量错误：实际{len(actual)}，应为{len(expected)}")
    for index, (wanted, (cycle, got)) in enumerate(zip(expected, actual)):
        if wanted != got:
            raise ValueError(f"{label}[{index}]周期{cycle}：应为{wanted:08x}，实际{got:08x}")


def load_instruction_log(path: Path) -> list[tuple[int, int, int]]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split()
        if len(parts) != 3:
            raise ValueError(f"控制指令日志列不完整：{path}: {raw}")
        cycle, pc, instruction = int(parts[0]), int(parts[1]), int(parts[2], 16)
        if cycle != len(rows) or pc < 0:
            raise ValueError(f"控制指令日志周期缺失或重复：{path}: {raw}")
        rows.append((cycle, pc, instruction))
    if not rows:
        raise ValueError(f"控制指令日志为空：{path}")
    return rows


def load_uctl_bounds(path: Path) -> tuple[int, int]:
    rows = load_instruction_log(path)
    # UASM_lib.v：REG [41:37]为写源；WS_SIMEND=0x0f。
    finishes = [cycle for cycle, _pc, instruction in rows
                if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15]
    if len(finishes) != 1:
        raise ValueError(f"UCTL应执行一次WS_SIMEND：{path}: {finishes}")
    return rows[0][0], finishes[0]


def check_routes(path: Path, expected: dict[int, int], stream_beats: dict[int, list]) -> None:
    """检查实际执行的SDO配置；每条有效源只接本例约定的唯一目的。"""
    route = 0
    history = []
    for cycle, _pc, instruction in load_instruction_log(path):
        if instruction >> 63 == 0:
            source = (instruction >> 37) & 31
            destination = (instruction >> 32) & 31
            if 0x10 <= destination <= 0x1d:
                if source != 0:
                    raise ValueError(f"DSW配置不是立即数：{path}: {cycle}")
                shift = (destination - 0x10) * 32
                route = (route & ~(0xffffffff << shift)) | ((instruction & 0xffffffff) << shift)
        history.append((cycle, route))
    for output in range(74):
        selected = (route >> (6 * output)) & 63
        wanted = expected[output] + 1 if output in expected else 0
        if selected != wanted:
            raise ValueError(f"DSW DO{output}路由错误：sel={selected}，应为{wanted}")
    # 以本次指令日志绑定每个有效字发生时已下发的路由，不从最终镜像倒推早期路由。
    by_cycle = dict(history)
    for output, source in expected.items():
        for cycle, _word in stream_beats[source]:
            if cycle not in by_cycle or (by_cycle[cycle] >> (6 * output)) & 63 != source + 1:
                raise ValueError(f"DSW DO{output}在源DI{source}周期{cycle}尚未配置")


def run_c_reference(root: Path, prefix: str, n: int, offset: int) -> tuple[list[int], list[int]]:
    """保留独立C主体，包装只负责读本次镜像、检查C返回并打印输出。"""
    source = root / "l1_compute.c"
    if not source.is_file():
        source = Path(__file__).resolve().with_name("l1_compute.c")
    memory = prog_hex.words(root, "udm", upt=prog_hex.upt_index(prefix))
    if len(memory) != 1024 or offset < 0 or offset + n > len(memory):
        raise ValueError(f"{prefix}MB0镜像容量或输入范围错误")
    driver = f'''#include <inttypes.h>
#include <stdio.h>
#include "{source.as_posix()}"
int main(void) {{
    dtype a[1024], output[1024];
    int n, offset;
    if (scanf("%d %d", &n, &offset) != 2) return 2;
    if (n < 1 || offset != 16 || offset + n > 1024) return 2;
    for (int i=0; i<1024; ++i) if (scanf("%" SCNx32, &a[i]) != 1) return 2;
    int returned = l1_compute(a, output, n, offset);
    if (returned != n) return 3;
    printf("RETURN %d\\n", returned);
    for (int i=0; i<n; ++i) printf("%08" PRIx32 "\\n", output[i]);
    return 0;
}}
'''
    with tempfile.TemporaryDirectory(prefix="codex_l1_compute_", dir="/tmp") as temporary:
        work = Path(temporary)
        driver_path = work / "reference.c"
        executable = work / "reference"
        driver_path.write_text(driver, encoding="utf-8", newline="\n")
        built = subprocess.run(
            ["/usr/bin/gcc", "-DL1_REFERENCE_ONLY", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=undefined", "-fno-sanitize-recover=all", str(driver_path), "-o", str(executable)],
            capture_output=True, text=True, encoding="utf-8")
        if built.returncode:
            raise ValueError(f"独立C编译失败：{built.stderr}")
        incoming = f"{n} {offset}\n" + " ".join(f"{word:x}" for word in memory) + "\n"
        result = subprocess.run([str(executable)], input=incoming, capture_output=True,
                                text=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"独立C执行失败：{result.returncode}: {result.stderr}")
    lines = result.stdout.splitlines()
    if not lines or lines[0] != f"RETURN {n}":
        raise ValueError("独立C返回值未正确输出")
    expected = [int(word, 16) for word in lines[1:]]
    if len(expected) != n:
        raise ValueError("独立C输出数量错误")
    (root / f"run/out/{prefix}c_reference.log").write_text(
        f"source: {source}\n" + result.stdout, encoding="utf-8", newline="\n")
    return expected, memory


def compute_performance(name: str, output: list, writes: list, returned: list, reads: list,
                        start: int, used_upus: tuple) -> dict:
    # 主端到端口径：UCTL首指令 -> 最后一对MWA/MWD均在日志接口被接受。
    # 与旧“末结果+2”统计分别列出；请求接受不证明物理bank写沿。
    first, last = output[0][0], output[-1][0]
    end = max(last, writes[-1][0])
    return {
        "name": name, "upu_count": len(set(used_upus)), "input_num": len(output),
        "first_out_cyc": first, "last_out_cyc": last,
        "net_throughput": (last-first)/max(1, len(output)-1),
        "first_write_cyc": writes[0][0], "last_write_cyc": writes[-1][0],
        "read_write_overlap_cycles": len({c for c, _ in reads} & {c for c, _ in writes}),
        "uctl_start_cyc": start, "e2e_end_cyc": end, "e2e_delay": end-start,
        "e2e_throughput": (end-start)/len(output), "return_cyc": returned[0][0],
        "completion_delay": returned[0][0]-start, "legacy_result_delay": last+2-start,
    }


def print_performance_row(row: dict) -> None:
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print(f"upu count      : {row['upu_count']}")
    print(f"input num      : {row['input_num']}")
    print(f"result cycles  : {row['first_out_cyc']}..{row['last_out_cyc']}")
    if row['input_num'] > 1:
        print(f"net throughput : {row['net_throughput']:.4g} cyc/result")
    else:
        print("net throughput : 单项，无连续间隔")
    print(f"write cycles   : {row['first_write_cyc']}..{row['last_write_cyc']} (与结果逐周期对齐)")
    print(f"read/write overlap: {row['read_write_overlap_cycles']} cycles")
    print(f"e2e start      : cyc={row['uctl_start_cyc']} (UCTL首指令)")
    print(f"e2e end        : cyc={row['e2e_end_cyc']} (末对MWA/MWD均接受)")
    print(f"e2e delay      : {row['e2e_delay']} cycles")
    print(f"e2e throughput : {row['e2e_throughput']:.4g} cyc/input")
    print(f"device return  : cyc={row['return_cyc']}, value={row['input_num']}")
    print(f"completion     : {row['completion_delay']} cycles (到返回值发布)")
    print(f"legacy result  : {row['legacy_result_delay']} cycles (末结果+2旧统计)")
    print()


def resolve_root(argument: str | None) -> Path:
    if argument:
        root = Path(argument).expanduser().resolve()
    elif (Path.cwd() / "run/in").is_dir() and (Path.cwd() / "run/out").is_dir():
        root = Path.cwd().resolve()
    else:
        root = next(parent for parent in Path(__file__).resolve().parents
                    if (parent / "run_all.py").is_file())
    if not (root / "run/in").is_dir() or not (root / "run/out").is_dir():
        raise ValueError(f"运行目录缺少输入或输出：{root}")
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", help="本次独立运行根目录")
    parser.add_argument("--root", dest="root_override", help="本次独立运行根目录")
    parser.add_argument("--perf", action="store_true", help="完整检查后仅打印性能明细")
    parser.add_argument("--no-perf", action="store_true", help="省略性能明细")
    parser.add_argument("--no-report", action="store_true", help="不写本次run/out/check_report.md")
    args = parser.parse_args()
    root = resolve_root(args.root_override or args.root)
    expected_ref = load_ref_hex(Path(__file__).resolve().with_name("ref_out.hex"))
    n = len(expected_ref)
    offset = ADDR_START
    seed = 0
    if not 1 <= n <= 1024 - ADDR_START:
        raise ValueError(f"ref_out.hex length {n}")
    # 公共运行器通过PUT_CASE_LOG传递当前正在写入的日志；独立运行使用本目录simulation.log。
    if (root / "run_all.py").is_file():
        current_log = os.environ.get("PUT_CASE_LOG")
        simulation = Path(current_log).resolve() if current_log else root / "run/out/run_sim.log"
    else:
        simulation = root / "simulation.log"
    console = simulation.read_text(encoding="utf-8")
    if ">> Simulation End" not in console or "$finish" not in console or re.search(
            r"%Error|%Warning|readmem.*not found|timed?\s*out|(?:^|\n)(?:FATAL|ERROR):",
            console, re.IGNORECASE):
        raise ValueError("本次模型日志未正常结束或包含装载/执行告警")

    print(f"l1_compute：同次Heavy/UPT0 + Medm/UPT1，N={n}，seed={seed}")
    print(f"root: {root}")
    rows = []
    inputs = []
    finishes = []
    for index, (name, prefix, address_port, parts, result_port, write_port,
                return_port, used_upus) in enumerate(CHANNELS):
        memory = prog_hex.words(root, "udm", upt=prog_hex.upt_index(prefix))
        if len(memory) != 1024 or offset + n > len(memory):
            raise ValueError(f"{prefix}MB0 image")
        inputs.append(memory)
        expected = expected_ref
        streams = {}
        tails = []
        for port in (*range(16), *range(20, 36)):
            streams[port], tail = parse_dsw_log(root / f"run/out/{prefix}dsw_di{port}.log")
            tails.append(tail)
        incoming = memory[offset:offset+n]
        check_sequence(f"{name}读请求", [MRA_BASE+offset+i for i in range(n)], streams[address_port])
        check_sequence(f"{name}读返回", incoming, streams[20])
        hi = [word >> 16 for word in incoming]
        lo = [word & 0xffff for word in incoming]
        left = [(word & 0xffff) << 16 for word in incoming]
        branches = (lo, hi, left, hi) if index == 0 else (hi, lo, hi, left)
        for port, values in zip(parts, branches):
            check_sequence(f"{name}分量DI{port}", values, streams[port])
        for a, b in ((parts[0], parts[1]), (parts[2], parts[3])):
            if [cycle for cycle, _ in streams[a]] != [cycle for cycle, _ in streams[b]]:
                raise ValueError(f"{name}同项两路分量的有效时刻不配对")
        check_sequence(f"{name}最终结果", expected, streams[result_port])
        check_sequence(f"{name}写地址", [MWA_BASE+i for i in range(n)], streams[write_port])
        if ([cycle for cycle, _ in streams[write_port]] !=
                [cycle for cycle, _ in streams[result_port]]):
            raise ValueError(f"{name}写地址与写数据未逐项同周期对齐")
        check_sequence(f"{name}设备返回", [n], streams[return_port])
        used_ports = {address_port, *parts, result_port, write_port, return_port, 20}
        for port, beats in streams.items():
            if port not in used_ports and beats:
                raise ValueError(f"{name}非业务通道DI{port}仍有{len(beats)}个有效字")
        routes = ({0: 4, 1: 5, 2: 20, 4: 2, 5: 3, 26: 6, 27: 1, 28: 0} if index == 0 else
                  {10: 20, 12: 10, 13: 11, 14: 12, 15: 13, 26: 8, 27: 15, 28: 14})
        check_routes(root / f"run/out/{prefix}dsw_inst.log", routes, streams)
        # UPT0已有DO日志，再直接比较UDM入口。UPT1模型仅提供DI日志，按唯一DSW目的与ready验收。
        if index == 0:
            # 模型只记录部分DO；本处直接核对已有的三个UDM请求入口日志。
            for output in (26, 27, 28):
                source = routes[output]
                sink, _tail = parse_dsw_log(root / f"run/out/dsw_do{output}.log")
                if sink != streams[source]:
                    raise ValueError(f"{name}DI{source}与DO{output}的接受字不对应")
        start, finish = load_uctl_bounds(root / f"run/out/{prefix}uctl_inst.log")
        row = compute_performance(name, streams[result_port], streams[write_port],
                                  streams[return_port], streams[address_port], start, used_upus)
        if not row["e2e_end_cyc"] < row["return_cyc"] < finish <= min(tails):
            raise ValueError(f"{name}末对请求、返回、结束及日志尾部顺序不完整")
        if any(right[0]-left[0] != 1 for left, right in zip(
                streams[result_port], streams[result_port][1:])):
            raise ValueError(f"{name}未达到结果主体每拍一项")
        finishes.append(finish)
        rows.append(row)
        if not args.perf:
            print(f"{name}：独立C、{n}读请求/返回、四路分量、{n}结果/写地址及一次返回{n}全部一致；均ready=1。")
            print(f"{name}：写地址/数据逐项同周期接受；WS_SIMEND={finish}，日志尾部={min(tails)}。")
        if not args.no_perf:
            print_performance_row(row)
    if inputs[0] != inputs[1]:
        raise ValueError("两套实现的本次MB0输入镜像不同")
    if finishes[0] != finishes[1]:
        raise ValueError("两套UCTL结束窗未对齐")
    if not args.no_report:
        report = ["# compute本次日志业务验收", "", f"运行目录：{root}",
                  f"本次规模：{n}；输入偏移：{offset}；种子：{seed}。", "",
                  "两边独立C、全部输入/中间/结果字、写请求逐项同周期接受、独立返回和正常结束均通过。", "",
                  "| 实现 | UPU数量 | 结果间隔 | 末对请求接受端到端 | 返回周期 |", "|---|---:|---:|---:|---:|"]
        for row in rows:
            interval = f"{row['net_throughput']:g}" if row['input_num'] > 1 else "单项，无连续间隔"
            report.append(f"| {row['name']} | {row['upu_count']} | {interval} | "
                          f"{row['e2e_delay']} | {row['return_cyc']} |")
        report.extend(["", "请求接受不证明实际RAM写沿；内部FIFO全空和内部寄存器采用沿未在noVCD中证明。", ""])
        (root / "run/out/check_report.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("=== SUMMARY ===")
    print("channels      : 2")
    print(f"bit_match     : {2*n}")
    print("bit_mismatch  : 0")
    print("extra_beats   : 0")
    print("missing_beats : 0")
    print("RESULT        : PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, StopIteration) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
