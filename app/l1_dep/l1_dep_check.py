#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
# 修订：Agent，2026/10/13。支持独立运行目录，拒绝有效拍未知数据，失败返回非零。
# 公共接口修订：Codex，2026/10/22。同目录独立 C、标准字段与逐例产物保留。
# 公共归档修订：Codex，2026/10/28。常规无VCD检查只保存本次模型日志，不收录旧波形。
# 修订：r0p8，Codex，2026/10/26。兼容公共回归的 PUT_CASE_LOG 与 run/out/run_sim.log，归档保留运行日志。
# 修订：r0p7，Codex，2026/10/26。合并两套 dep，按完整实现统计 UPU，
# 复用原 DI 解析、有效结果比较和性能口径，增加本次镜像及共同结束核对。
"""l1_dep：同次检查 UPT0 Heavy 和 UPT1 Medm 的完整有序结果流。"""
# 修订 2026-11-30，Codex：性能段输出本实现的 uint32 主精度。

from __future__ import annotations

import argparse
import atexit
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

IN_LEN = 32
# 一个物理 UPU 的 CP/DP 合计一次；DSW、UCTL 和闲置核不计入。
CHANNELS = (
    ("Heavy / UPT0", "", "dsw_di0.log", "ref_out0.hex", ((0, 0),)),
    ("Medm / UPT1", "upt1_", "dsw_di8.log", "ref_out1.hex", ((1, 4),)),
)


class DswLine:
    __slots__ = ("cyc", "data", "vld", "rdy")

    def __init__(self, cyc: int, data: int, vld: int, rdy: int):
        self.cyc, self.data, self.vld, self.rdy = cyc, data, vld, rdy


def parse_dsw_log(path: Path) -> list[DswLine]:
    """沿用原两种四列格式；有效数据、握手和日志顺序严格解析。"""
    rows = []
    modern_order = None
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("#"):
            if raw.split()[:4] == ["#", "cyc", "vld", "data"]:
                modern_order = True
            elif raw.split()[:4] == ["#", "cyc", "data", "vld"]:
                modern_order = False
            continue
        parts = raw.split()
        if len(parts) != 4:
            raise ValueError(f"{path.name}:{lineno}：日志应有四列")
        order = modern_order
        if order is None:
            order = parts[1] in ("0", "1") and parts[2] not in ("0", "1")
        vld_token, data_token = (parts[1], parts[2]) if order else (parts[2], parts[1])
        if vld_token not in ("0", "1") or parts[3] not in ("0", "1"):
            raise ValueError(f"{path.name}:{lineno}：valid/ready 未知或非法")
        cyc, vld, rdy = int(parts[0]), int(vld_token), int(parts[3])
        if cyc < 0 or (rows and cyc != rows[-1].cyc + 1):
            raise ValueError(f"{path.name}:{lineno}：逐拍日志不连续")
        try:
            data = int(data_token, 16)
        except ValueError as exc:
            if vld or not set(data_token.lower()) <= set("0123456789abcdefxz"):
                raise ValueError(f"{path.name}:{lineno}：有效拍数据未知或非法") from exc
            data = 0
        if not 0 <= data <= 0xFFFFFFFF:
            raise ValueError(f"{path.name}:{lineno}：数据超出 32 位范围")
        rows.append(DswLine(cyc, data, vld, rdy))
    if not rows or rows[0].cyc != 0:
        raise ValueError(f"{path.name}：缺少复位后完整逐拍日志")
    return rows


def get_vld_data(rows: list[DswLine]) -> list[tuple[int, int]]:
    # 不以 ready 过滤，避免把未接受的数据或多余有效项裁掉。
    return [(row.cyc, row.data) for row in rows if row.vld == 1]


def parse_ref_hex(path: Path) -> list[int]:
    return [int(word, 16) for word in path.read_text(encoding="utf-8").split()]


def check_input_images(root: Path) -> tuple[int, int, int]:
    params = parse_ref_hex(root / "run/out/l1_parameters.txt")
    if len(params) != 3 or params[0] != IN_LEN:
        raise ValueError(f"参数不符合固定 32 项 dep 合同：{params}")
    n, init0, init1 = params
    if not all(0 <= word <= 0xFFFFFFFF for word in params):
        raise ValueError("参数超出 uint32_t 范围")
    heavy = parse_ref_hex(root / "run/in/upu0_dp_iram_init.hex")
    medm = parse_ref_hex(root / "run/in/upt1_upu4_cp_iram_init.hex")
    if len(heavy) != 1024 or len(medm) != 1024:
        raise ValueError("本次有效 UPU 输入镜像长度应为 1024")
    # UASM dpi_reg={0,保留零,装载位图[31:0],立即数[31:0]}。
    if heavy[1:3] != [(1 << 32) | init0, (2 << 32) | init1]:
        raise ValueError("Heavy DP1/DP2 的种子与本次参数不符")
    # UASM Medm REG：WS_INST=0，WD_MEM0/1=5/6。
    if medm[:2] != [(5 << 32) | init0, (6 << 32) | init1]:
        raise ValueError("Medm REG0/REG1 的种子与本次参数不符")
    return n, init0, init1


def run_c_reference(root: Path, n: int, init0: int, init1: int) -> list[int]:
    """沿用原 gcc 独立 C 驱动，只保留 dep 实际接口，不代写递推。"""
    source = Path(__file__).resolve().with_name("l1_dep.c")
    driver = f'''#include <inttypes.h>
#include <stdio.h>
#include "{source.as_posix()}"
int main(void) {{
    uint32_t output[32] = {{0}}, init0, init1;
    int n;
    if (scanf("%d %" SCNx32 " %" SCNx32, &n, &init0, &init1) != 3) return 2;
    if (n != 32) return 2;
    l1_dep(output, n, init0, init1);
    for (int i = 0; i < n; ++i) printf("%08" PRIx32 "\\n", output[i]);
    return 0;
}}
'''
    with tempfile.TemporaryDirectory(prefix="codex_l1_dep_", dir="/tmp") as temporary:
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
        result = subprocess.run([str(executable)], input=f"{n} {init0:x} {init1:x}\n",
                                capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"独立 C 失败：{result.returncode} {result.stderr}")
    (root / "run/out/c_reference.log").write_text(
        f"source: {source}\n" + result.stdout, encoding="utf-8", newline="\n")
    expected = [int(word, 16) for word in result.stdout.split()]
    if len(expected) != n:
        raise ValueError("独立 C 结果数量错误")
    return expected


def load_uctl_events(path: Path, image: Path) -> tuple[int, int, int]:
    instructions = parse_ref_hex(image)
    start, finish, last = None, None, None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split()
        if len(parts) != 3:
            raise ValueError(f"{path.name}：指令日志应有三列")
        cyc, pc, instruction = int(parts[0]), int(parts[1]), int(parts[2], 16)
        if not 0 <= pc < len(instructions) or instruction != instructions[pc]:
            raise ValueError(f"{path.name}：执行指令与本次输入镜像不符")
        if last is not None and cyc != last + 1:
            raise ValueError(f"{path.name}：指令日志不连续")
        start = cyc if start is None else start
        last = cyc
        # REG [63]=0，WS_SIMEND=0x0f，写源字段 [41:37]。
        if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15:
            if finish is not None:
                raise ValueError(f"{path.name}：WS_SIMEND 重复执行")
            finish = cyc
    if start != 0 or finish is None or last < finish:
        raise ValueError(f"{path.name}：缺少正常启动或 WS_SIMEND")
    return start, finish, last


def compute_performance(name, log_path, pairs, uctl_start_cyc, in_len, used_upus):
    """保留旧版 DI 端到端统计；额外 2 拍不是 RAM 提交证据。"""
    cycs = [cyc for cyc, _ in pairs]
    gaps = [right - left for left, right in zip(cycs, cycs[1:])]
    end = cycs[-1] + 2 if cycs else None
    delay = end - uctl_start_cyc if end is not None else None
    unique_upus = set(used_upus)
    heavy_count = sum(1 for _, core in unique_upus if 0 <= core < 4)
    medm_count = sum(1 for _, core in unique_upus if 4 <= core < 8)
    alu_count = heavy_count + 2 * medm_count
    net_tp = sum(gaps) / len(gaps) if gaps else None
    return {
        "name": name, "log": log_path, "upu_count": len(unique_upus),
        "heavy_count": heavy_count, "medm_count": medm_count, "alu_count": alu_count,
        "input_num": in_len, "n_out": len(pairs), "gaps": gaps,
        "first_out_cyc": cycs[0] if cycs else None,
        "last_out_cyc": cycs[-1] if cycs else None,
        "net_throughput": net_tp,
        "per_alu_ii": net_tp * alu_count if net_tp is not None and alu_count > 0 else None,
        "uctl_start_cyc": uctl_start_cyc, "e2e_end_cyc": end,
        "e2e_delay": delay, "e2e_throughput": delay / in_len if delay is not None else None,
    }


def print_performance_row(row):
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print("dtype          : uint32")
    print(
        f"alu count      : {row['alu_count']} "
        f"({row['heavy_count']} Heavy + {row['medm_count']} Medm; {row['upu_count']} UPU cores)"
    )
    print(f"log            : {row['log']} ({row['n_out']} vld=1 beats)")
    print(f"input num      : {row['input_num']}")
    print(f"first / last   : {row['first_out_cyc']} / {row['last_out_cyc']}")
    value = row['net_throughput']
    print(f"net throughput : {value:.4g} cyc/result" if value is not None else "net throughput : N/A")
    pii = row.get('per_alu_ii')
    print(f"per-alu ii     : {pii:.4g} alu*cyc/result" if pii is not None else "per-alu ii     : N/A")
    print(f"e2e start      : cyc={row['uctl_start_cyc']} (uctl first inst after reset)")
    print(f"e2e end        : cyc={row['e2e_end_cyc']} (last vld beat + 2 原统计补偿)")
    print(f"e2e delay      : {row['e2e_delay']} cycles")
    value = row['e2e_throughput']
    print(f"e2e throughput : {value:.5g} cyc/input" if value is not None else "e2e throughput : N/A")


def compare(expected, pairs, name):
    """沿用原逐项比对及多余/缺失计数，不按 ready 或时间裁剪有效项。"""
    got = [word for _, word in pairs]
    matched = sum(left == right for left, right in zip(expected, got))
    mismatch = min(len(expected), len(got)) - matched
    extra = max(0, len(got) - len(expected))
    missing = max(0, len(expected) - len(got))
    print(f"{name}: bit_match={matched}, bit_mismatch={mismatch}, extra_beats={extra}, missing_beats={missing}")
    for i, (left, right) in enumerate(zip(expected, got)):
        if left != right:
            print(f"  第{i}项 cyc={pairs[i][0]}，C={left:08x}，设备={right:08x}")
    return {"match": matched, "mismatch": mismatch, "extra": extra, "missing": missing,
            "pass": matched == len(expected) and not (mismatch or extra or missing)}


def read_simulation_log(root: Path) -> str:
    """公共入口使用调用方日志，独立运行仍读取同目录 simulation.log。"""
    explicit = os.environ.get("PUT_CASE_LOG")
    if explicit:
        path = Path(explicit).expanduser().resolve()
    else:
        path = next((path for path in (
            root / "simulation.log", root / "run/out/run_sim.log", root / "public.log")
            if path.is_file()), root / "simulation.log")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"模型日志不属于本次运行目录：{path}")
    return path.read_text(encoding="utf-8")


def save_public_run_artifacts(root: Path):
    """独立目录已经保留本次产物；仅公共串行运行需要逐例保存。"""
    source = Path(__file__).resolve().parent
    repo = next(parent for parent in source.parents if (parent / "run_all.py").is_file())
    if root != repo:
        return
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    destination = root / "run/compiler-ai/l1/l1_dep" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    for relative in ("run/in", "run/out"):
        shutil.copytree(root / relative, destination / relative, ignore=shutil.ignore_patterns("*.vcd"))
    current = Path(os.environ.get("PUT_CASE_LOG") or root / "run/out/run_sim.log").resolve()
    if current.is_file() and current.is_relative_to(root) and not current.is_relative_to(root / "run/out"):
        shutil.copy2(current, destination / "simulation.log")
    for name in ("l1_dep.c", "l1_dep.v", "l1_dep_check.py"):
        if (source / name).is_file(): shutil.copy2(source / name, destination / name)
    print(f"case artifacts : {destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", help="本次运行根目录")
    parser.add_argument("--root", dest="root_override", help="本次运行根目录")
    parser.add_argument("--perf", action="store_true", help="仅核对日志性能与结束，不执行 C 比较")
    parser.add_argument("--no-perf", action="store_true", help="省略性能明细")
    parser.add_argument("--no-report", action="store_true", help="不写 check_report.md")
    parser.add_argument("--dump", action="store_true", help="导出两边全部有效结果，同时完成业务检查")
    args = parser.parse_args()
    root = Path(args.root_override or args.root or Path.cwd()).expanduser().resolve()
    if not (root / "run/in").is_dir() or not (root / "run/out").is_dir():
        raise ValueError(f"运行目录缺少 run/in 或 run/out：{root}")
    atexit.register(save_public_run_artifacts, root)
    n, init0, init1 = check_input_images(root)
    simulation = read_simulation_log(root)
    if ">> Simulation Start" not in simulation or ">> Simulation End" not in simulation:
        raise ValueError("模型日志缺少正常启动/结束标记")
    expected = None if args.perf else run_c_reference(root, n, init0, init1)
    print(f"l1_dep：同次运行 Heavy/UPT0 + Medm/UPT1；N={n}；种子={init0:08x}/{init1:08x}")
    print(f"root           : {root}")
    rows, comparisons, finishes, report = [], [], [], []
    all_pass = True
    for name, prefix, port, reference, used_upus in CHANNELS:
        path = root / "run/out" / (prefix + port)
        trace = parse_dsw_log(path)
        pairs = get_vld_data(trace)
        start, finish, observed = load_uctl_events(
            root / "run/out" / (prefix + "uctl_inst.log"),
            root / "run/in" / (prefix + "uctl_iram_init.hex"))
        finishes.append(finish)
        row = compute_performance(name, path, pairs, start, n, used_upus)
        rows.append(row)
        accepted = all(beat.rdy == 1 for beat in trace if beat.vld)
        timing_ok = (len(pairs) == n and all(gap == 1 for gap in row["gaps"])
                     and row["first_out_cyc"] >= start and finish - row["last_out_cyc"] >= 40
                     and trace[-1].cyc >= finish and observed >= finish)
        channel_pass = accepted and timing_ok
        if expected is not None:
            if parse_ref_hex(root / "run/out" / reference) != expected:
                raise ValueError(f"{name}：生成参考与本次独立 C 不一致")
            compared = compare(expected, pairs, name)
            comparisons.append(compared)
            channel_pass = channel_pass and compared["pass"]
        # 当前模型只输出 UPT0 的 DO 日志；UPT1 保持原 DI 结果流边界。
        if not prefix:
            forwarded = parse_dsw_log(root / "run/out/dsw_do28.log")
            if get_vld_data(forwarded) != pairs or any(beat.vld and not beat.rdy for beat in forwarded):
                raise ValueError("Heavy：DO28 的完整结果与 DI0 不一致或未被日志接受")
            if get_vld_data(parse_dsw_log(root / "run/out/dsw_do27.log")):
                raise ValueError("Heavy：出现合同以外的 MWA 有效流")
        print(f"{name}: DI valid/ready={accepted}；WS_SIMEND={finish}；尾部观察={trace[-1].cyc - row['last_out_cyc'] if pairs else 0} 拍")
        if not args.no_perf:
            print_performance_row(row)
        if args.dump:
            (root / "run/out" / (prefix + "dep_vld.hex")).write_text(
                "".join(f"{word:08x}\n" for _, word in pairs), encoding="utf-8", newline="\n")
        all_pass = all_pass and channel_pass
        report.append(f"{name}：{'PASS' if channel_pass else 'FAIL'}，{len(pairs)}/{n} 项，"
                      f"upu count={row['upu_count']}，端到端 {row['e2e_delay']} 拍，"
                      f"相邻结果间隔 {row['net_throughput']} 拍/项，WS_SIMEND={finish}。")
    if len(set(finishes)) != 1:
        raise ValueError(f"两套 UCTL 未在同一拍到达 WS_SIMEND：{finishes}")
    print("=== SUMMARY ===")
    print("channels      : 2")
    for key, label in (("match", "bit_match"), ("mismatch", "bit_mismatch"),
                       ("extra", "extra_beats"), ("missing", "missing_beats")):
        if expected is not None:
            print(f"{label:14}: {sum(result[key] for result in comparisons)}")
    label = "PERFORMANCE" if args.perf else "RESULT"
    print(f"{label:14}: {'PASS' if all_pass else 'FAIL'}")
    if not args.no_report:
        scope = ("本次验收对象为 DI 的完整有序结果流与日志 valid/ready。Heavy 额外核对可见 DO28。"
                 "UPT1 无 DO 日志；本例无输出地址或返回值。端到端终点为末 DI 有效拍+2，"
                 "不表示物理 RAM 写入、内部 FIFO 排空或实体硬件。")
        (root / "run/out/check_report.md").write_text(
            "# l1_dep 本次日志检查\n\n" + "\n\n".join(report) + "\n\n" + scope +
            f"\n\n{label}：{'PASS' if all_pass else 'FAIL'}\n", encoding="utf-8", newline="\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}")
        print("RESULT: FAIL")
        raise SystemExit(1)
