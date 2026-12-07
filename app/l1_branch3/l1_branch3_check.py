#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
# Revision: 2026/11/17，公共无参数检查及仓库根目录运行时将check-result.json写入run/out，避免写入仓库根目录。
"""var：同次 noVCD 检查 Heavy一拍/UPT0 与 Medm一拍/UPT1；保留原Medm VCD诊断。
Revision: r0p18, Codex, 2026/10/26. 合并公共检查入口，独立 C、完整日志业务语义、逐实现 UPU 数量。
Revision: r0p19, Codex, 2026/10/26. 兼容公共模型日志，最终汇总合计两个实现的匹配数量。
Revision: r0p20, Codex, 2026/10/27. Heavy七核每拍提交、运行时长度与七项预读，完整流和稳态间隔验收。
Revision: r0p21, Codex, 2026/10/27. Heavy六核合并与首尾压缩，核对双输入/双输出新连线及准备流。
Revision: r0p22, Codex, 2026/10/27. Heavy五核正式化，完整special/raw、emit/候选和MAC地址/纯j返回验收。
Revision: r0p23, Codex, 2026/10/27. Medm四核Q直达正式化，保留独立C与完整流，核对双一拍排程。
Revision: r0p24, Codex, 2026/10/28. 两版统一直接比较与循环，独立C/完整帧及首尾保持，核Medm回环。
Revision: r0p25, Codex, 2026/10/28. 默认无VCD检查从本次日志记录实际模型命令，缺命令时不推定模型身份。
日志回放表示选路请求与源端接受，不表示物理 RAM 已写入或内部 FIFO 已空。
"""
from __future__ import annotations
import prog_hex

import argparse
import os
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Sequence


class CheckError(ValueError):
    """检查失败时保留原有错误码和错误信息。"""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise CheckError(code, message)


@dataclass(frozen=True)
class Window:
    """包含首尾拍的观察区间。"""

    start: int
    end: int

    def __post_init__(self) -> None:
        require(type(self.start) is int and type(self.end) is int
                and 0 <= self.start <= self.end, "CONTRACT", "invalid observation window")


@dataclass(frozen=True)
class Event:
    cycle: int
    value: int

    def __post_init__(self) -> None:
        require(type(self.cycle) is int and self.cycle >= 0 and type(self.value) is int,
                "CONTRACT", "event needs an integer cycle and value")


@dataclass(frozen=True)
class SequenceDifference:
    """记录首个数值差异或缺少、多出的元素。"""

    kind: str
    index: int
    expected: object
    actual: object
    expected_count: int
    actual_count: int


def first_sequence_difference(expected: Sequence, actual: Sequence) -> SequenceDifference | None:
    """先比较共同前缀，再判断尾部缺项或多项。"""
    expected_count, actual_count = len(expected), len(actual)
    common = min(expected_count, actual_count)
    for index in range(common):
        if expected[index] != actual[index]:
            return SequenceDifference("value", index, expected[index], actual[index],
                                      expected_count, actual_count)
    if expected_count > common:
        return SequenceDifference("missing", common, expected[common], None,
                                  expected_count, actual_count)
    if actual_count > common:
        return SequenceDifference("extra", common, None, actual[common],
                                  expected_count, actual_count)
    return None


def exact_sequence(expected: Sequence, actual: Sequence, *, label: str) -> None:
    difference = first_sequence_difference(expected, actual)
    if difference is None:
        return
    if difference.expected_count != difference.actual_count:
        raise CheckError("COUNT",
                         f"{label}: expected {difference.expected_count} items, actual {difference.actual_count}; "
                         f"first difference at item {difference.index} ({difference.kind}): "
                         f"expected {difference.expected!r}, actual {difference.actual!r}")
    raise CheckError("MISMATCH",
                     f"{label}[{difference.index}]: expected {difference.expected!r}, actual {difference.actual!r}")


def check_completion(events: Sequence[Event], finish_cycle: int | None,
                     window: Window, *, quiet_cycles: int) -> None:
    """按调用方已确认的完成拍，检查观察区间和完成后的静默。"""
    require(type(finish_cycle) is int, "MISSING_DONE", "required completion was not observed")
    require(type(quiet_cycles) is int and quiet_cycles >= 0, "CONTRACT", "invalid quiet interval")
    require(window.start <= finish_cycle <= window.end
            and finish_cycle + quiet_cycles <= window.end,
            "DONE_WINDOW", "completion or required quiet interval lies outside observation")
    for index, event in enumerate(events):
        require(window.start <= event.cycle <= window.end, "EVENT_WINDOW", f"event {index} outside observation")
        require(event.cycle <= finish_cycle, "AFTER_DONE",
                f"event {index} at {event.cycle} after completion {finish_cycle}")



# # 公共接口修订：2026/10/22，Codex。检查器按注册名命名，产物保存实际检查器。无参数公共运行、同目录最简C、标准回归字段和逐例产物保留。
# """l1_new_branch3 的独立 C/真实端口/物理 bank/完成检查；不产生设备期望数据。
# Revision: r0p0, Agent, 2026/10/14.
# Revision: r0p1, Agent, 2026/10/14. 启动优化后PC；四UPT原生UPU7装载核验。
# Revision: r0p2, Agent, 2026/10/14. 核UPU5原值转发和UPU6一次+10的逐帧位模式。
# Revision: r0p3, Agent, 2026/10/14. 核停止反馈、实际到达窗口、有限尾流和counter停止。
# Revision: r0p4, Agent, 2026/10/14. 公共无参数检查接口及 RESULT、比较数量和性能输出。
# Revision: r0p5, Agent, 2026/10/14. 缺少本次输入时明确运行目录及本例准备入口。
# Revision: r0p6, Agent, 2026/10/14. 区分源读取M帧与分类/准备/写回W帧，核AND停止及丢弃排空。
# Revision: r0p7, Agent, 2026/10/14. 启动43拍的指令相位及早写口/空路径。
# Revision: r0p8, Agent, 2026/10/14. 从公共镜像运行原C；默认使用VCD写沿回放，完整RAM导出为显式诊断。
# Revision: r0p9, Agent, 2026/10/14. 三Medm融合的逐项beta/旧j/加10、晚侧载返回及闲置核检查。
# Revision: r0p10, Agent, 2026/10/14. 源直接判4的两帧预读、原始MRD双目的接受和确切填充地址。
# Revision: r0p11, Agent, 2026/10/14. 参数12拍双捕获、41拍启动及最后返回布局。
# Revision: r0p12, Agent, 2026/10/14. 净吞吐按首末输出平均间隔计算，连续普通输出间隔单列。
# Revision: r0p13, Agent, 2026/10/14. 源地址上界比较、28拍启动、无Medm计数器及全MRA填充核验。
# Revision: r0p14, Agent, 2026/10/15. 18拍启动、signed直接分流、参数单次读取及双侧混合捕获。
# Revision: r0p15, Agent, 2026/10/15. 参数C3发/C10捕获、16拍启动及全部DSW配置沿核验。
# Revision: r0p16, Agent, 2026/10/15. 二词分类帧、带bank地址状态、完整零mask填充及两返回减bank验证。
# Revision: r0p17, Codex, 2026/10/23. 检查函数在本文件内定义，移除外部检查模块依赖，保留原判据和错误码。
# """
#

# 原检查器的公共常量和 VCD 诊断函数（Medm 已改为 UPT1）。
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
BASE = "tb_upc_top.DUT.upt1."
CORES = (4, 5, 6, 7)
SOURCE_START = 16
PARAM_CAPTURE = 10
BOOT_GUARD = {4: 11, 5: 11, 7: 22}
BODY = {4: 17, 5: 24, 7: 31}
CLASS_LAST = BODY[5]+3
FUSED_LAST = BODY[7]+3
FUSED_RETURN = BODY[7]+6
EMPTY_FUSED_RETURN = FUSED_RETURN+9
IDLE = {4: 21, 5: 29, 6: 0, 7: 40}


def read_vcd(path: Path) -> list[tuple[int, dict, dict]]:
    """只保留本例所需信号；每个时间戳分别保留沿前/沿后值。"""
    stack, names, widths = [], {}, {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            words = line.split()
            if not words:
                continue
            if words[0] == "$scope":
                stack.append(words[2])
            elif words[0] == "$upscope":
                stack.pop()
            elif words[0] == "$var":
                name = ".".join((stack[1:] if stack[:1] == ["TOP"] else stack) + [words[4]])
                if (name in ("tb_upc_top.DUT.clk", "tb_upc_top.DUT.rst_n")
                    or re.fullmatch(re.escape(BASE) + r"u_udm\.BANK_ARB\[\d+\]\.u_mb\.mem_(cs|rwn|waddr|wdata|raddr)", name)
                    or re.fullmatch(re.escape(BASE) + r"u_udm\.p\d+_(mra|mwa|mwd|mrd)_(data|vld|rdy)", name)
                    or re.fullmatch(re.escape(BASE) + r"u_upu[4-7]\.(pc|iram_rdata|alu[01]_(out0(_vld)?|stat)|sfr_cnt0_(end|misc)|sfr_stat_(mask|clsl)|cnt0_out|stat_(check|bus)|regf_rd[0-5](_vld)?|sfr_2gpr_[01](_vld)?|inst_2gpr_[01]_sel|di[01]_(data|vld|rdy|fifo_(cnt|rd|rd_vld|of|wr|wdata))|do[01]_(vld|fifo_cnt|fifo_of)|u_regf\.regfdbg[0-6]|u_cnt0\.(cnt_active|cnt_stop_rise|cnt_run_rise|cnt|co))", name)
                    or re.fullmatch(re.escape(BASE) + r"u_dsw\.u_cp\.(pc|iram_rdata|sfr_do_[0-9a-d])", name)):
                    names[name] = words[3]
                    widths[words[3]] = int(words[2])
            elif words[0] == "$enddefinitions":
                break
        require("tb_upc_top.DUT.clk" in names, "TRACE", "缺少共同 clock")
        require("tb_upc_top.DUT.rst_n" in names, "TRACE", "缺少共同 reset")
        values, pending, timestamp, frames = {}, {}, None, []

        def flush():
            if timestamp is None:
                return
            before = {name: values.get(code) for name, code in names.items()}
            values.update(pending)
            after = {name: values.get(code) for name, code in names.items()}
            frames.append((timestamp, before, after))

        for line in handle:
            words = line.split()
            if not words:
                continue
            item = words[0]
            if item.startswith("#"):
                flush()
                timestamp, pending = int(item[1:]), {}
            elif item.startswith("b") and len(words) == 2 and words[1] in widths:
                bits, code = item[1:], words[1]
                require(bool(re.fullmatch(r"[01xz]+", bits)), "TRACE", "非法 VCD 向量")
                pending[code] = None if "x" in bits or "z" in bits else int(bits, 2)
            elif len(item) > 1 and item[0] in "01xz" and item[1:] in widths:
                pending[item[1:]] = int(item[0]) if item[0] in "01" else None
        flush()
    return frames


def value(state, name):
    result = state.get(name)
    require(result is not None, "ACTIVE_X", f"活动信号未知或缺失: {name}")
    return result


def decode_address(address, padding_limit=32):
    mode = address >> 26
    mask = (address >> 10) & 0xffff
    if mode == 0 and mask == 0:
        # W0/W1、禁止写出的 W2 可携带 0/1/j；mode00 零 mask 不选择 bank。
        require(address <= padding_limit, "ADDRESS", f"超出本例填充范围的空 bank 地址 {address:08x}")
        return None
    require(mode in (0, 1) and mask != 0 and mask & (mask - 1) == 0,
            "ADDRESS", f"非法模式/bank 地址 {address:08x}")
    return mask.bit_length() - 1, address & 1023


def read_bank(workspace: Path, bank: int, prefix: str = "upt1_") -> list[int]:
    path = workspace / f"run/in/{prefix}udm_mb{bank}_init.hex"
    words = path.read_text(encoding="utf-8").split()
    require(len(words) == 1024 and all(re.fullmatch(r"[0-9a-fA-F]{1,8}", word) for word in words),
            "INPUT", f"本次bank{bank}初始镜像缺字或含未知值: {path}")
    return [int(word, 16) for word in words]


def run_c_reference(workspace: Path, data: dict) -> list[str]:
    """同一原始输入调用原C的branch3；临时驱动不实现业务算法。"""
    require(sys.platform == "linux", "REFERENCE", "标准C参考须使用已核实的WSL环境")
    source = Path(__file__).resolve().with_name("l1_branch3.c")
    require(source.is_file(), "REFERENCE", f"缺少同目录原C: {source}")
    driver = r'''
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "SOURCE_INCLUDE"
int main(void)
{
    enum { IN_LEN = 32 };
    int len;
    int32_t input[IN_LEN], output[IN_LEN];
    _Static_assert(sizeof(int32_t) == 4 && sizeof(int) == 4, "32-bit reference required");
    if (scanf("%d", &len) != 1 || len > IN_LEN) return 2;
    uint32_t word;
    for (int i = 0; i < IN_LEN; i++) {
        if (scanf("%" SCNx32, &word) != 1) return 2;
        memcpy(&input[i], &word, sizeof(word));
    }
    for (int i = 0; i < IN_LEN; i++) {
        if (scanf("%" SCNx32, &word) != 1) return 2;
        memcpy(&output[i], &word, sizeof(word));
    }
    int returned = l1_branch3(input, output, len);
    printf("%d %d\n", returned, returned);
    for (int i = 0; i < IN_LEN; i++) printf("%08" PRIx32 "\n", (uint32_t)output[i]);
    for (int i = 0; i < IN_LEN; i++) printf("%08" PRIx32 "\n", (uint32_t)input[i]);
    return 0;
}
'''.replace('SOURCE_INCLUDE', source.as_posix())
    payload = str(data["len"])+"\n"+"\n".join(f"{word:08x}" for word in data["input"]+data["output_initial"])+"\n"
    with tempfile.TemporaryDirectory(prefix="codex_branch3_reference_", dir="/tmp") as temporary:
        temporary = Path(temporary)
        driver_path, executable = temporary / "driver.c", temporary / "reference"
        driver_path.write_text(driver, encoding="utf-8")
        command = ["/usr/bin/gcc", "-DL1_REFERENCE_ONLY", "-std=c11", "-O2", "-Wall", "-Wextra", "-fsanitize=undefined",
                   "-fno-sanitize-recover=all", str(driver_path), "-o", str(executable)]
        built = subprocess.run(command, capture_output=True, text=True, timeout=60)
        require(built.returncode == 0, "REFERENCE", f"原C编译失败: {built.stderr}")
        result = subprocess.run([str(executable)], input=payload, capture_output=True, text=True, timeout=60)
        require(result.returncode == 0, "REFERENCE", f"原C执行失败: {result.stderr}")
    (workspace / "run/out").mkdir(parents=True, exist_ok=True)
    (workspace / "run/out/c_reference.log").write_text(f"source: {source}\n"+result.stdout, encoding="utf-8")
    print(f"C reference    : {source} (本次原始输入，直接调用branch3)")
    return result.stdout.split()


def check_ram_diagnostics(workspace: Path, expected_banks: dict[int, list[int]]) -> None:
    """显式诊断模式保留原只读观察器的完整RAM核验，不自动消费旧导出。"""
    loaded = {}
    for line in (workspace / "run/out/medm7_iram.txt").read_text(encoding="utf-8").splitlines():
        upt, index, word = line.split()
        key = int(upt), int(index)
        require(key not in loaded and re.fullmatch(r"[0-9a-fA-F]{16}", word) is not None,
                "IRAM_LOAD", "UPU7装载未知/重复指令")
        loaded[key] = int(word, 16)
    require(len(loaded) == 4096, "IRAM_LOAD", "四UPT的UPU7镜像导出不足")
    for upt in range(4):
        name = "upu7_cp_iram_init.hex" if upt == 0 else f"upt{upt}_upu7_cp_iram_init.hex"
        image = [int(word, 16) for word in (workspace / "run/in" / name).read_text().split()]
        exact_sequence(image, [loaded[upt, index] for index in range(1024)], label=f"UPT{upt} UPU7原生镜像装载")
    final = {}
    for line in (workspace / "run/out/upt1_final_memory.txt").read_text(encoding="utf-8").splitlines():
        bank, index, word = line.split()
        key = int(bank), int(index)
        require(key not in final and re.fullmatch(r"[0-9a-fA-F]{8}", word) is not None,
                "FINAL_MEMORY", "重复/未知bank数据")
        final[key] = int(word, 16)
    require(len(final) == 3072, "FINAL_MEMORY", "三bank完整导出不足")
    for bank, expected in expected_banks.items():
        exact_sequence(expected, [final[bank, i] for i in range(1024)], label=f"bank{bank}直接RAM导出")


def check_medm_vcd(workspace: Path, *, full_ram_diagnostics: bool = False) -> dict:
    initial_banks = {bank: read_bank(workspace, bank) for bank in (0, 8, 9)}
    length_word = initial_banks[9][2]
    data = {"len": length_word-(1 << 32) if length_word & (1 << 31) else length_word,
            "input": initial_banks[0][32:64], "output_initial": initial_banks[8][:32]}
    tokens = run_c_reference(workspace, data)
    require(len(tokens) == 66, "REFERENCE", "C 参考输出不完整")
    ret, q = map(int, tokens[:2])
    expected = [int(x, 16) for x in tokens[2:34]]
    original = [int(x, 16) for x in tokens[34:]]
    exact_sequence(data["input"], original, label="C 输入保持")
    require(ret == q, "REFERENCE", "C return/j_out 不一致")
    n = max(0, data["len"])
    require(0 <= n <= 32 and 0 <= q <= n, "CONTRACT", "不在本例参数域")
    # W 只作计量：触发 break 的 4 算入源实际判断，不代做设备过滤。
    w = next((i + 1 for i in range(n) if data["input"][i] == 4), n)
    has_stop = any(x == 4 for x in data["input"][:n])
    # 当前源RX1直接接MRD：第i源帧判断input[i-2]，最多两项年轻预读。
    # 只生成期望服务范围用于验收；主机不按此结果修改设备输入或帧。
    m = min(n, w + 2) if has_stop else n
    idle = IDLE.copy()
    if n == 0:
        idle[7] = BODY[7]+18
    frames = read_vcd(workspace / "tb_upc_top.vcd")
    edges = [(t, a, b) for t, a, b in frames
             if a.get("tb_upc_top.DUT.clk") == 0 and b.get("tb_upc_top.DUT.clk") == 1
             and a.get("tb_upc_top.DUT.rst_n") == 1]
    require(len(edges) > 250, "TRACE", "观察不足以覆盖最大长度及静默")
    origin = edges[0][0]
    period = edges[1][0] - origin
    require(origin == 38000 and period == 10000, "TRACE", "当前模型 C 坐标发生变化")
    writes, requests, physical_reads, source_mra_words, parameter_mra_words = [], [], [], [], []
    port_writes, writer_port_words, pcs, steps = [], [], {k: [] for k in CORES}, {k: [] for k in CORES}
    busy_cycles, param_capture, boot_guards = [], {}, {}
    images = {core: prog_hex.words(workspace, "cp", upt=1, index=core)
              for core in CORES}
    dsw_image = prog_hex.words(workspace, "dsw", upt=1)
    dsw_configuration = []
    fifo_peak = {core: [0, 0] for core in CORES}
    data_frames = {5: 0, 7: 0}
    rx_words = {(core, lane): [] for core in CORES for lane in (0, 1)}
    end_windows = {core: [] for core in (5, 7)}
    source_decisions, counter_stop_cycles = [], []
    for cycle, (timestamp, before, after) in enumerate(edges):
        require(timestamp == origin + cycle * period, "TRACE", "共同 clock 缺拍")
        dsw_prefix = BASE+"u_dsw.u_cp."
        dsw_pc = value(before, dsw_prefix+"pc")
        dsw_word = dsw_image[dsw_pc]
        require(value(before, dsw_prefix+"iram_rdata") == dsw_word,
                "DSW_INSTRUCTION", "DSW动态指令与本次镜像不一致")
        if dsw_word >> 63 == 0:
            destination, source = (dsw_word >> 32) & 31, (dsw_word >> 37) & 31
            if source == 0 and 16 <= destination <= 29:
                register, literal = destination-16, dsw_word & 0xffffffff
                require(value(after, dsw_prefix+f"sfr_do_{register:x}") == literal,
                        "DSW_CONFIG", "DSW配置沿后值未正常生效")
                dsw_configuration.append((cycle, register, literal))
        for bank in range(16):
            prefix = BASE + f"u_udm.BANK_ARB[{bank}].u_mb.mem_"
            cs = value(before, prefix + "cs")
            rwn = value(before, prefix + "rwn")
            if cs and not rwn:
                writes.append((cycle, bank, value(before, prefix + "waddr"), value(before, prefix + "wdata")))
        for port in range(16):
            prefix = BASE + f"u_udm.p{port}_"
            if value(before, prefix + "mra_vld"):
                address = value(before, prefix + "mra_data")
                decoded = decode_address(address, 64 if port == 0 else 32)
                if port == 0:
                    source_mra_words.append((cycle, address))
                elif port == 9:
                    parameter_mra_words.append((cycle, address))
                if decoded:
                    require(value(before, prefix + "mra_rdy") == 1, "STALL", "MRA 停顿")
                    requests.append((cycle, port, address >> 26, *decoded))
            if value(before, prefix + "mwa_vld"):
                address = value(before, prefix + "mwa_data")
                if port == 8:
                    data_valid = value(before, prefix+"mwd_vld")
                    writer_port_words.append((cycle, address, data_valid,
                                              value(before, prefix+"mwd_data") if data_valid else None))
                decoded = decode_address(address)
                if decoded:
                    require(value(before, prefix + "mwa_rdy") == 1
                            and value(before, prefix + "mwd_vld") == 1,
                            "PAIR", "合法 MWA 未有同拍 MWD")
                    port_writes.append((cycle, port, address, value(before, prefix + "mwd_data")))
        busy = False
        for core in CORES:
            start = BODY.get(core)
            prefix = BASE + f"u_upu{core}."
            pc = value(before, prefix + "pc")
            require(pc < len(images[core]) and value(before, prefix+"iram_rdata") == images[core][pc],
                    "INSTRUCTION", f"UPU{core} C{cycle} PC{pc} 与本次镜像不一致")
            pcs[core].append(pc)
            if (start is not None and (start <= pc < start + 3
                    or core == 5 and pc in (CLASS_LAST, CLASS_LAST+1)
                    or core == 7 and pc in (FUSED_LAST, FUSED_LAST+1))):
                steps[core].append((cycle, pc))
            if ((core == 5 and pc in (BODY[5]+1, CLASS_LAST))
                    or (core == 7 and pc in (BODY[7]+1, FUSED_LAST))):
                # 身份由三拍主体序号确定，不依实际值匹配；尾项也核对。
                index = data_frames[core]
                require(0 <= index < w, "DATA_IDENTITY", "数据帧索引越界")
                x = data["input"][index]
                require(value(before, prefix + "alu1_out0_vld") == 1,
                        "DATA_VALID", f"UPU{core} input[{index}] 发布无效")
                if core == 5:
                    exact_sequence([x, 0, x],
                        [value(before, prefix+"u_regf.regfdbg0"),
                         value(before, prefix+"u_regf.regfdbg6"),
                         value(before, prefix+"alu1_out0")],
                        label=f"UPU5 input[{index}] x+0原值转发")
                    exact_sequence([int(x == 5), int(x == 4), int(x in (4, 5))],
                        [value(before, prefix+"u_regf.regfdbg4"), value(before, prefix+"u_regf.regfdbg5"),
                         value(before, prefix+"alu0_out0")], label=f"UPU5 input[{index}] special发布")
                else:
                    exact_sequence([x, 10, (x+10) & 0xffffffff],
                        [value(before, prefix+"u_regf.regfdbg1"),
                         value(before, prefix+"u_regf.regfdbg4"),
                         value(before, prefix+"alu1_out0")],
                        label=f"UPU7 input[{index}] 一次x+10直发")
                    emit = int(x not in (4, 5))
                    old_j = sum(v not in (4, 5) for v in data["input"][:index])
                    exact_sequence([emit, (1 << 18)+old_j, (1-emit) << 18, (emit << 18)+old_j],
                        [value(before, prefix+"u_regf.regfdbg0"), value(before, prefix+"u_regf.regfdbg2"),
                         value(before, prefix+"u_regf.regfdbg3"), value(before, prefix+"alu0_out0")],
                        label=f"UPU7 input[{index}] emit/地址状态/禁止bank位/旧j写对")
                data_frames[core] += 1
            if core == 7 and pc == FUSED_LAST+1:
                require(value(after, prefix+"u_regf.regfdbg2") == (1 << 18)+q
                        and value(before, prefix+"alu0_out0_vld") == 1
                        and value(before, prefix+"alu0_out0") == 0,
                        "LAST_J", "最后F2未保存最终地址状态或未明确零mask")
            if core == 7 and pc == FUSED_RETURN-1:
                require(value(after, prefix+"u_regf.regfdbg4") == 1 << 18
                        and value(before, prefix+"alu0_out0") == 0,
                        "RETURN_BASE", "末项准备未生成bank8常量或地址lane非零mask")
            if core == 7 and pc in (FUSED_RETURN, EMPTY_FUSED_RETURN,
                                    FUSED_RETURN+1, EMPTY_FUSED_RETURN+1):
                second = int(pc in (FUSED_RETURN+1, EMPTY_FUSED_RETURN+1))
                exact_sequence([(1 << 19)+second, q],
                    [value(before, prefix+"alu0_out0"), value(before, prefix+"alu1_out0")],
                    label=f"RET{second}地址与同一Q")
                require(value(before, prefix+"alu0_out0_vld") == 1
                        and value(before, prefix+"alu1_out0_vld") == 1,
                        "RETURN_VALID", "两返回中有无效结果")
                require(value(after, prefix+"u_regf.regfdbg2") == (q if second else (1 << 18)+q),
                        "RETURN_J", "A保存至RET1前及最终Q转换时刻错误")
                require(value(after, prefix+"u_regf.regfdbg1") == 1 << 19,
                        "RETURN_ADDRESS", "RET0未保存bank9供RET1使用")
            if core == 4 and pc == start + 2:
                index = len(source_decisions)
                require(index < m, "SOURCE_STOP", "源核多发帧")
                feedback_index = index - 2
                expected_negative = int(feedback_index >= 0 and data["input"][feedback_index] == 4)
                valid = value(before, prefix + "alu1_out0_vld")
                require(valid == int(feedback_index >= 0), "FEEDBACK", "停止ALU有效拍与两帧原始取数延迟不一致")
                if feedback_index >= 0:
                    x = data["input"][feedback_index]
                    exact_sequence([0, int(x == 4)],
                        [value(before, prefix+"regf_rd3"), value(before, prefix+"regf_rd4")],
                        label=f"源帧{index}直接判断input[{feedback_index}]")
                    require(value(before, prefix+"regf_rd3_vld") == 1
                            and value(before, prefix+"regf_rd4_vld") == 1, "FEEDBACK", "停止比较使用无效读口")
                    require(value(before, prefix+"alu1_out0") == (0xffffffff if expected_negative else 0),
                            "FEEDBACK", "0-eq4的停止差值错误")
                require((value(before, prefix+"alu1_stat") >> 1) & 1 == expected_negative,
                        "FEEDBACK", "停止negative或暖流negative清除错误")
                check_bit = value(before, prefix+"stat_check")
                exact_sequence([33+index, 32+n, int(index < n-1)],
                    [value(before, prefix+"regf_rd0"), value(before, prefix+"regf_rd1"),
                     value(before, prefix+"alu0_out0")],
                    label=f"源帧{index}下一偏移与32+len上界比较")
                require(value(before, prefix+"regf_rd0_vld") == 1
                        and value(before, prefix+"regf_rd1_vld") == 1
                        and value(before, prefix+"alu0_out0_vld") == 1,
                        "SOURCE_END", "地址上界比较使用无效读口或未发布结果")
                len_end = int(index == n-1)
                require(value(before, prefix+"alu0_stat") & 1 == len_end,
                        "SOURCE_END", "LTU的zero未准确标识最后一项")
                require(value(before, prefix+"sfr_stat_mask") == 0x408
                        and value(before, prefix+"sfr_stat_clsl") & 1 == 0
                        and check_bit == int(bool(value(before, prefix+"stat_bus") & 0x408)),
                        "SOURCE_STOP", "当前STAT未按地址到界/negative做OR")
                require(check_bit == int(index == m-1), "SOURCE_STOP", "源核停止时刻错误")
                source_decisions.append({"cycle": cycle, "frame": index,
                    "feedback_index": feedback_index if feedback_index >= 0 else None,
                    "feedback_negative": expected_negative,
                    "next_offset": 33+index, "end_address": 32+n,
                    "len_end": len_end, "stop": check_bit})
            if core in end_windows and pc == start:
                index = len(end_windows[core])
                require(index < w, "STREAM_END", "末项窗口数量越界")
                lane = 0 if core == 5 else 1
                next_valid = value(before, prefix+f"di{lane}_vld")
                expected_valid = int(index < (m if core == 5 else w)-1)
                expected_continue = int(index < w-1)
                require(next_valid == expected_valid, "STREAM_END", f"UPU{core}帧{index}下一项有效窗口不成立")
                if core == 5:
                    zero = value(before, prefix+"alu1_stat") & 1
                    require(zero == int(data["input"][index] != 4)
                            and value(before, prefix+"sfr_stat_mask") == 0x40200
                            and value(before, prefix+"sfr_stat_clsl") & 1 == 1,
                            "CLASS_STOP", "分类的EQ4 zero/AND配置不成立")
                    require(value(before, prefix+"stat_check") == (zero & next_valid),
                            "CLASS_STOP", "分类未按x!=4且有下一输入判断")
                require(value(before, prefix+"stat_check") == expected_continue,
                        "STREAM_END", f"UPU{core}帧{index}应继续/结束的状态错误")
                end_windows[core].append({"cycle": cycle, "frame": index,
                    "next_valid": next_valid, "continue": expected_continue})
            if core == 4 and value(before, prefix+"u_cnt0.cnt_stop_rise"):
                counter_stop_cycles.append(cycle)
                require(value(after, prefix+"u_cnt0.cnt_active") == 0,
                        "COUNTER", "stop上升沿后counter仍活动")
            require(value(after, prefix+"u_cnt0.cnt_active") == 0,
                    "COUNTER", "当前Medm程序不应启动长度计数器")
            if core in BOOT_GUARD and pc == BOOT_GUARD[core]:
                positive = int(n > 0)
                require(value(before, prefix+"alu0_out0_vld") == 1,
                        "BOOT_GUARD", "signed守卫结果无效")
                if core in (4, 5):
                    expected_mask = 0x408 if core == 4 else 8
                    require(value(before, prefix+"alu0_out0") == positive
                            and value(before, prefix+"sfr_stat_mask") == expected_mask
                            and value(before, prefix+"sfr_stat_clsl") & 1 == 0
                            and value(before, prefix+"stat_check") == 1-positive,
                            "BOOT_GUARD", "LTS zero直接分流或OR配置错误")
                    if core == 4:
                        require(value(before, prefix+"alu1_out0_vld") == 1
                                and value(before, prefix+"alu1_out0") == 1
                                and (value(before, prefix+"alu1_stat") >> 1) & 1 == 0
                                and value(after, prefix+"u_regf.regfdbg1") == 1,
                                "BOOT_STEP", "EQ(32,32)未正常生成一步或negative干扰守卫")
                    destination = IDLE[core] if not positive else pc+1
                else:
                    require(value(before, prefix+"alu0_out0") == (0xffffffff if positive else 0)
                            and value(before, prefix+"stat_check") == positive,
                            "BOOT_GUARD", "融合signed守卫错误")
                    destination = BODY[7]+10 if not positive else pc+1
                require(value(after, prefix+"pc") == destination,
                        "BOOT_GUARD", "signed守卫真假后继错误")
                boot_guards[core] = {"cycle": cycle, "positive": positive, "next_pc": destination}
            if pc == PARAM_CAPTURE+1:
                param_capture[core] = value(before, prefix + "u_regf.regfdbg0")
                register, constant = (6, 32) if core == 4 else (2, 1)
                require(value(before, prefix+f"u_regf.regfdbg{register}") == constant,
                        "PARAM_CONST", "len捕获沿未同时保存本核所需常量")
            for lane in (0, 1):
                if value(before, prefix+f"di{lane}_vld"):
                    require(value(before, prefix+f"di{lane}_rdy") == 1, "STALL", "RX外部停顿")
                if value(before, prefix+f"di{lane}_fifo_wr"):
                    rx_words[core, lane].append((cycle, value(before, prefix+f"di{lane}_fifo_wdata")))
                require(value(before, prefix + f"di{lane}_fifo_of") == 0, "FIFO", "RX 溢出")
                require(value(before, prefix + f"do{lane}_fifo_of") == 0, "FIFO", "TX 溢出")
                fifo_peak[core][lane] = max(fifo_peak[core][lane], value(after, prefix + f"di{lane}_fifo_cnt"))
                busy |= bool(value(after, prefix + f"di{lane}_fifo_cnt"))
                busy |= bool(value(after, prefix + f"do{lane}_fifo_cnt"))
                busy |= bool(value(after, prefix + f"do{lane}_vld"))
                busy |= bool(value(after, prefix + f"alu{lane}_out0_vld"))
            # 末态 PC、RX 队列和 SFR 已接受输出分别检查；PC 自环不充当排空。
            busy |= any(value(after, prefix + f"sfr_2gpr_{lane}_vld") for lane in (0, 1)
                        if value(after, prefix + f"inst_2gpr_{lane}_sel") in (14, 15))
            busy |= bool(value(after, prefix+"u_cnt0.cnt_active"))
        for port in range(16):
            prefix = BASE + f"u_udm.p{port}_"
            busy |= any(value(after, prefix + signal + "_vld") for signal in ("mra", "mwa", "mwd", "mrd"))
        if busy:
            busy_cycles.append(cycle)

    # 当前模型真实 bank 读口在下降沿服务；沿前 mem_cs/rwn/raddr 是本次读取。
    for timestamp, before, after in frames:
        if (before.get("tb_upc_top.DUT.clk") != 1 or after.get("tb_upc_top.DUT.clk") != 0
                or before.get("tb_upc_top.DUT.rst_n") != 1):
            continue
        cycle = (timestamp-origin)/period
        for bank in range(16):
            prefix = BASE + f"u_udm.BANK_ARB[{bank}].u_mb.mem_"
            if value(before, prefix+"cs") and value(before, prefix+"rwn"):
                physical_reads.append((cycle, bank, value(before, prefix+"raddr")))
    exact_sequence([w, w], list(data_frames.values()), label="原值转发与加10的帧数")
    exact_sequence([(9, 2)]+[(0, 32+i) for i in range(m)],
                          [item[1:] for item in physical_reads], label="全部物理 bank 读")
    exact_sequence([data["len"] & 0xffffffff] * len(BODY),
                          [param_capture.get(core) for core in BODY], label="设备 len 捕获")
    exact_sequence(list(BODY), list(boot_guards), label="三参与核signed守卫")
    exact_sequence([(PARAM_CAPTURE-3, 0x04080002)], parameter_mra_words,
                          label="参数MRA完整有效序列，恰好一次")
    expected_dsw = [(row, ((word >> 32) & 31)-16, word & 0xffffffff)
                    for row, word in enumerate(dsw_image)
                    if word >> 63 == 0 and (word >> 37) & 31 == 0
                    and 16 <= (word >> 32) & 31 <= 29]
    exact_sequence(expected_dsw, dsw_configuration, label="全部DSW配置生效的真实拍次")
    exact_sequence([(9, 1, 9, 2)] + [(0, 0, 0, 32+i) for i in range(m)],
                          [item[1:] for item in requests], label="全部合法 MRA 请求")
    expected_writes = [(8, i, expected[i]) for i in range(q)] + [(9, 0, q), (9, 1, ret)]
    exact_sequence(expected_writes, [item[1:] for item in writes], label="全部物理写事务")
    replayed = {bank: words.copy() for bank, words in initial_banks.items()}
    for cycle, bank, index, word in writes:
        require(0 <= index < 1024, "MEMORY", "物理bank写地址越界")
        if bank in replayed:
            replayed[bank][index] = word
    expected_banks = {bank: words.copy() for bank, words in initial_banks.items()}
    expected_banks[8][:32] = expected
    expected_banks[9][:2] = [q, ret]
    for bank, words in expected_banks.items():
        exact_sequence(words, replayed[bank], label=f"bank{bank}实际写沿回放及完整保护区")
    if full_ram_diagnostics:
        check_ram_diagnostics(workspace, expected_banks)
    exact_sequence([(8, (1 << 18) + i, expected[i]) for i in range(q)]
                          + [(8, 1 << 19, q), (8, (1 << 19) + 1, ret)],
                          [item[1:] for item in port_writes], label="完整 MWA/MWD 对齐")
    for core in CORES:
        start = BODY.get(core)
        count = m if core == 4 else w
        expected_pcs = [start + phase for _ in range(count) for phase in range(3)] if start is not None else []
        if core == 5 and w:
            expected_pcs[-2:] = [CLASS_LAST, CLASS_LAST+1]
        if core == 7 and w:
            expected_pcs[-2:] = [FUSED_LAST, FUSED_LAST+1]
        exact_sequence(expected_pcs, [pc for _, pc in steps[core]], label=f"UPU{core} 动态三拍主体")
        require(all(b-a == 1 for (a, _), (b, _) in zip(steps[core], steps[core][1:])),
                "STALL", f"UPU{core} 主体有气泡")
        require(pcs[core][-1] == idle[core], "RETIRE", f"UPU{core} 未进入实际末态")
    # 原始读取M项全部由分类RX接受；仅W项形成计算帧，年轻项进入弃用槽排空。
    control, payload, beta, prepared = [], [], [], []
    alive = True
    for x in data["input"][:w]:
        eq5, eq4 = int(x == 5), int(x == 4)
        alive = alive and not eq4
        emit = int(alive and not eq5)
        control += [eq5, eq5+eq4]
        payload += [eq4, x]
        beta.append(emit << 18)
        prepared.append((x+10) & 0xffffffff)
    parameter = [data["len"] & 0xffffffff]
    expected_rx = {(4, 0): parameter, (4, 1): data["input"][:m],
        (5, 0): parameter+data["input"][:m], (5, 1): [],
        (6, 0): [], (6, 1): [],
        (7, 0): parameter+control, (7, 1): payload}
    for key, words in expected_rx.items():
        exact_sequence(words, [word for _, word in rx_words[key]],
                              label=f"UPU{key[0]} RX{key[1]}完整接受")
    exact_sequence(rx_words[4, 1], rx_words[5, 0][1:], label="MRD原始x广播同拍双目的接受")
    exact_sequence([w]*2, [len(end_windows[k]) for k in (5, 7)], label="分类/融合核末项窗口数")
    expected_writer_words = []
    next_j = 0
    for index, x in enumerate(data["input"][:w]):
        emit = int(x not in (4, 5))
        special_bits = (1-emit) << 18
        cycle = SOURCE_START+18+3*index
        expected_writer_words += [(cycle, emit, 1, special_bits),
                                  (cycle+1, (emit << 18)+next_j, 1, (x+10) & 0xffffffff)]
        next_j += emit
        expected_writer_words.append((cycle+2, 0, 1, (1 << 18)+next_j))
    if w:
        tail_cycle = SOURCE_START+18+3*(w-1)+3
        expected_writer_words += [(tail_cycle, 0, 1, 1 << 18),
                                  (tail_cycle+1, 1 << 19, 1, q),
                                  (tail_cycle+2, (1 << 19)+1, 1, ret),
                                  (tail_cycle+3, 0, 0, None)]
    else:
        expected_writer_words = [(31, 1 << 19, 1, 0), (32, (1 << 19)+1, 1, 0), (33, 0, 0, None)]
    exact_sequence(expected_writer_words, writer_port_words,
                          label="全部MWA/MWD及确切零mask填充，含暖拍/尾部")
    require(not counter_stop_cycles, "COUNTER", "当前源以地址上界停止，不应有counter停止事件")
    if m:
        source_address_cycles = [cycle-1 for cycle,pc in steps[4] if pc == BODY[4]]
        exact_sequence([SOURCE_START+3*i for i in range(m)], source_address_cycles,
                              label="新读地址组合拍及固定三拍间隔")
        exact_sequence([SOURCE_START+4+3*i for i in range(m)], [c for c,p,*_ in requests if p == 0],
                              label="实际MRA接受拍")
        exact_sequence([(SOURCE_START+4+3*i+phase, address)
            for i in range(m) for phase,address in enumerate((0x420+i,33+i,int(i < n-1)))],
            source_mra_words, label="全部源MRA地址及偏移填充（零mask不选bank）")
        require(source_address_cycles[-1] < source_decisions[-1]["cycle"]-1,
                "SOURCE_STOP", "停止决定后仍生成新地址")
    # 以最后活动的下一拍为退休边界，且之后所有核维持末态、通路无有效在途。
    finish = max(busy_cycles, default=-1) + 1
    require(finish > writes[-1][0] and len(edges)-1-finish >= 16, "RETIRE", "写可见后未有足够静默")
    require(all(all(pc == idle[core] for pc in pcs[core][finish:]) for core in CORES),
            "RETIRE", "退休后离开末态")
    check_completion([Event(c, 0) for c, *_ in writes + requests], finish,
                            Window(0, len(edges)-1), quiet_cycles=16)
    require(finish == (SOURCE_START+21+3*w if w else 33), "PERFORMANCE", "完整周期偏离已对齐的排程")
    core_start = steps[4][0][0] - 1 if n else None  # P0 组合结果在执行沿前一拍建立
    output_cycles = [cycle for cycle, bank, _, _ in writes if bank == 8]
    output_input_indices = [i for i, x in enumerate(data["input"][:w]) if x not in (4, 5)]
    ordinary_output_intervals = [
        output_cycles[i+1] - output_cycles[i] for i in range(len(output_cycles)-1)
        if output_input_indices[i+1] == output_input_indices[i] + 1
    ]
    result = {
        "pass": True, "len": data["len"], "business_inputs_W": w, "outputs_Q": q,
        "bit_match": len(expected)+2, "bit_mismatch": 0,
        "comparison_scope": "完整32项输出（含保持尾部）及两个返回值；保护区和协议另行检查",
        "data_path": "UPU5 special/x two-word -> UPU7 address-state/x+10/j/write", "data_path_frames": data_frames,
        "active_medm": list(BODY),
        "physical_input_reads": m, "speculative_input_reads": m-w,
        "discarded_input_frames": m-w, "compute_input_frames": w,
        "parameter_reads": 1, "output_writes": q, "return_writes": 2,
        "parameter_mra_words": parameter_mra_words, "parameter_capture_cycle": PARAM_CAPTURE,
        "boot_guards": boot_guards,
        "dsw_configuration": dsw_configuration,
        "writer_port_words": writer_port_words,
        "source_decisions": source_decisions, "counter_stop_cycles": counter_stop_cycles,
        "source_stop_cycle": source_decisions[-1]["cycle"] if m else None,
        "last_new_address_cycle": source_address_cycles[-1] if m else None,
        "stream_end_windows": end_windows,
        "rx_accepted_words": {f"UPU{core}.RX{lane}": len(words) for (core,lane),words in rx_words.items()},
        "start_cycle": 0, "finish_cycle": finish, "e2e_delay": finish,
        "e2e_throughput": finish/w if w else None,
        "e2e_throughput_unit": "cycle/business_input = T/W",
        "cycle_per_output": finish/q if q else None,
        "net_throughput": ((output_cycles[-1] - output_cycles[0]) / (len(output_cycles)-1)
                           if len(output_cycles) > 1 else None),
        "net_throughput_unit": "cycle/output = (last_output_cycle-first_output_cycle)/(Q-1)",
        "ordinary_output_interval": (sum(ordinary_output_intervals) / len(ordinary_output_intervals)
                                     if ordinary_output_intervals else None),
        "ordinary_output_interval_unit": "cycle/output; mean interval for consecutive ordinary inputs",
        "ordinary_output_intervals": ordinary_output_intervals,
        "output_intervals": [b-a for a,b in zip(output_cycles,output_cycles[1:])],
        "core_start_cycle": core_start, "core_delay": finish-core_start if n else None,
        "input_request_cycles": [c for c,p,*_ in requests if p==0],
        "physical_reads": physical_reads,
        "physical_writes": writes, "quiet_observed_cycles": len(edges)-1-finish,
        "body_first_cycles": {k: steps[k][0][0] if steps[k] else None for k in CORES},
        "body_last_cycles": {k: steps[k][-1][0] if steps[k] else None for k in CORES},
        "rx_fifo_peak": fifo_peak,
        "cycle_origin_ps": origin, "cycle_period_ps": period,
        "evidence": "independent original C + all legal port transactions + physical bank writes + bank0/8/9 replay + retirement",
        "memory_evidence": "公共VCD物理写沿与初态回放；不等同于直接RAM导出或实体硬件证明",
        "full_ram_diagnostics": full_ram_diagnostics,
    }
    return result


def vcd_frames(path, wanted):
    """流式读取公共VCD，保留同一时间戳收敛前后的实际值。"""
    names, codes, stack = {}, set(), []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            words=line.split()
            if not words:continue
            if words[0]=='$scope':stack.append(words[2])
            elif words[0]=='$upscope':stack.pop()
            elif words[0]=='$var':
                name='.'.join((stack[1:] if stack[:1]==['TOP'] else stack)+[words[4]])
                if name in wanted:names[name]=words[3];codes.add(words[3])
            elif words[0]=='$enddefinitions':break
        missing=wanted-names.keys()
        require(not missing, 'TRACE', f'公共VCD缺少所需信号: {sorted(missing)[:5]}')
        values,pending,timestamp={}, {}, None
        for line in stream:
            words=line.split()
            if not words:continue
            item=words[0]
            if item.startswith('#'):
                if timestamp is not None:
                    before={name:values.get(code) for name,code in names.items()}
                    values.update(pending)
                    yield timestamp,before,{name:values.get(code) for name,code in names.items()}
                timestamp,pending=int(item[1:]),{}
            elif item.startswith('b') and len(words)==2 and words[1] in codes:
                bits=item[1:]
                require(bool(re.fullmatch(r'[01xz]+',bits)), 'TRACE', '非法VCD向量')
                pending[words[1]]=None if 'x' in bits or 'z' in bits else int(bits,2)
            elif len(item)>1 and item[0] in '01xz' and item[1:] in codes:
                pending[item[1:]]=int(item[0]) if item[0] in '01' else None
        if timestamp is not None:
            before={name:values.get(code) for name,code in names.items()}
            values.update(pending)
            yield timestamp,before,{name:values.get(code) for name,code in names.items()}


def check_heavy_vcd(workspace,full_ram_diagnostics=False):
    BASE = 'tb_upc_top.DUT.upt0.'
    banks={b:read_bank(workspace,b,prefix='') for b in range(16)}
    length=banks[9][2];length=length-(1<<32) if length&(1<<31) else length
    data=dict(len=length,input=banks[0][32:64],output_initial=banks[8][:32])
    require(length<=32,'CONTRACT','长度超过32项驻留域')
    tokens=run_c_reference(workspace,data)
    require(len(tokens)==66,'REFERENCE','原C结果数量错误')
    ret,q=map(int,tokens[:2]);expected=[int(x,16) for x in tokens[2:34]]
    require([int(x,16) for x in tokens[34:]]==data['input'],'REFERENCE','C修改了原输入')
    n=max(length,0);w=next((i+1 for i in range(n) if data['input'][i]==4),n)
    m=min(n,w+2) if any(x==4 for x in data['input'][:n]) else n
    target={b:row.copy() for b,row in banks.items()};target[8][:32]=expected;target[9][:2]=[q,ret]
    prefix=BASE+'u_udm.'
    wanted={'tb_upc_top.DUT.clk','tb_upc_top.DUT.rst_n'}
    for b in range(16):
        wanted.update(prefix+f'BANK_ARB[{b}].u_mb.mem_'+x for x in ('cs','rwn','waddr','wdata','raddr'))
    for p in range(16):
        wanted.update(prefix+f'p{p}_{kind}_{suffix}' for kind in ('mra','mrd','mwa','mwd') for suffix in ('data','vld','rdy'))
    queues=[];ports=[]
    for u in range(8):
        base=BASE+f'u_upu{u}.'
        ports.extend(base+f'{kind}{lane}_vld' for kind in ('di','do') for lane in (0,1))
        for kind in ('rx','tx') if u<4 else ('di','do'):
            for lane in (0,1):
                queues.append(base+('u_hevy_dp.' if u<4 else '')+f'u_{kind}{lane}_fifo.fifo_cnt')
    streams={(0,0):[],(0,1):[],(1,0):[],(2,0):[],(3,0):[]}
    for u,lane in streams:
        wanted.update(BASE+f'u_upu{u}.do{lane}_{x}' for x in ('vld','data','rdy'))
    wanted.update(queues+ports)
    memory={b:row.copy() for b,row in banks.items()};writes=[];requests=[]
    cycle=-1;last_activity=-1;end=-1
    for timestamp,before,after in vcd_frames(workspace/'tb_upc_top.vcd',wanted):
        if before.get('tb_upc_top.DUT.clk')!=0 or after.get('tb_upc_top.DUT.clk')!=1:continue
        if before.get('tb_upc_top.DUT.rst_n')!=1:continue
        cycle+=1;end=cycle;get=lambda name:value(before,name)
        for bank in range(16):
            pre=prefix+f'BANK_ARB[{bank}].u_mb.mem_'
            if get(pre+'cs') and not get(pre+'rwn'):
                index,word=get(pre+'waddr'),get(pre+'wdata')
                require(0<=index<1024,'MEMORY','实际写地址越界')
                writes.append((cycle,bank,index,word));memory[bank][index]=word
        active=False
        for p in range(16):
            for kind in ('mra','mrd','mwa','mwd'):
                pre=prefix+f'p{p}_{kind}_'
                if get(pre+'vld'):
                    active=True;require(get(pre+'rdy')==1,'ACCEPT','有效事务未被接受')
            for kind in ('mra','mwa'):
                pre=prefix+f'p{p}_{kind}_'
                if not get(pre+'vld'):continue
                address=get(pre+'data')
                if kind=='mra' and address==0x04080002:
                    requests.append((p,address));continue
                require(address>>26==0,'ADDRESS','非本例合法地址模式')
                mask=(address>>10)&0xffff
                if mask:
                    require(mask&(mask-1)==0,'ADDRESS','非本例广播地址')
                    if kind=='mra':requests.append((p,address))
                    else:require(get(prefix+f'p{p}_mwd_vld')==1,'PAIR','合法MWA缺同拍MWD')
                else:require(address<=64,'ADDRESS','非本例零mask填充')
        for (u,lane),sequence in streams.items():
            pre=BASE+f'u_upu{u}.do{lane}_'
            if get(pre+'vld'):
                require(get(pre+'rdy')==1,'ACCEPT','Heavy有效输出未接受')
                sequence.append((cycle,get(pre+'data')))
        if active or any(get(x) for x in ports+queues):last_activity=cycle
    wanted_streams={(0,0):[int(x==4) for x in data['input'][:w]],
                    (0,1):data['input'][:w],(1,0):[int(x==5) for x in data['input'][:m]],
                    (2,0):[int(x in (4,5)) for x in data['input'][:w]],
                    (3,0):[(x+10)&0xffffffff for x in data['input'][:w]]}
    for key,wanted_values in wanted_streams.items():
        actual=[x for _,x in streams[key]]
        require(actual==wanted_values,'CORE',f'Heavy{key}前缀不符 expected={wanted_values} actual={actual}')
    require(requests==[(9,0x04080002)]+[(0,0x400+32+i) for i in range(m)],'READ','参数、有限预读或物理服务范围不符')
    expected_writes=[(8,i,expected[i]) for i in range(q)]+[(9,0,q),(9,1,ret)]
    require([(b,i,x) for _,b,i,x in writes]==expected_writes,'WRITE','物理写入、返回或额外副作用不符')
    require(memory==target,'MEMORY','原C完整输出或16bank保护区不符')
    require(end-last_activity>=16,'RETIRE','末尾端口/队列静默不足')
    simulation_log = (workspace/'simulation.log' if (workspace/'simulation.log').is_file()
        else workspace/'run/out/run_sim.log')
    require('>> Simulation End' in simulation_log.read_text(),'END','模型未正常结束')
    out=[c for c,b,_,_ in writes if b==8];done=max(writes[-1][0],last_activity)+1
    emitted=[i for i,x in enumerate(data['input'][:w]) if x not in (4,5)]
    ordinary=[out[j+1]-out[j] for j in range(len(out)-1) if emitted[j+1]==emitted[j]+1]
    return dict(**{'pass':True},bit_match=34,bit_mismatch=0,q=q,
                business_inputs_W=w,source_reads_M=m,e2e_delay=done,e2e_throughput=done/w if w else None,
                net_throughput=(out[-1]-out[0])/(len(out)-1) if len(out)>1 else None,
                ordinary_output_interval=sum(ordinary)/len(ordinary) if ordinary else None,
                physical_writes=writes,requests=requests,quiet_cycles=end-last_activity,
                core_streams={str(k):v for k,v in streams.items()},
                evidence='独立原C、Heavy分类和加10精确前缀、全部实际请求/物理写、16bank保护区及队列静默')



# 默认 noVCD 检查：本例固定布局、原生路由，Heavy五核与Medm四核均每拍一项。
IMPLEMENTATIONS = (
    ("Heavy / UPT0", "", ((0, 0), (0, 2), (0, 4), (0, 6), (0, 7))),
    ("Medm / UPT1", "upt1_", ((1, 4), (1, 5), (1, 6), (1, 7))),
)


def load_port_log(path: Path) -> list[tuple[int, int, int | None, int | None]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        require(len(fields) == 4 and fields[1] in ("0", "1"),
                "LOG", f"接口日志行不完整或 valid 未知：{path}: {line}")
        cycle, valid = int(fields[0]), int(fields[1])
        word = int(fields[2], 16) if re.fullmatch(r"[0-9a-fA-F]{1,8}", fields[2]) else None
        ready = int(fields[3]) if fields[3] in ("0", "1") else None
        require(cycle == len(rows), "LOG", f"日志周期缺拍/重复：{path}: {cycle}")
        if valid:
            require(word is not None and ready == 1, "ACCEPT",
                    f"有效数据未知或日志源端未接受：{path}: C{cycle}")
        rows.append((cycle, valid, word, ready))
    require(len(rows) >= 32, "LOG", f"日志观察长度不足：{path}")
    return rows


def accepted(rows):
    return [(cycle, word) for cycle, valid, word, _ in rows if valid]


def load_instruction_log(workspace: Path, prefix: str, unit: str):
    image = [int(word, 16) for word in
             (workspace / f"run/in/{prefix}{unit}_iram_init.hex").read_text(encoding="utf-8").split()]
    rows = []
    path = workspace / f"run/out/{prefix}{unit}_inst.log"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        require(len(fields) == 3, "INSTRUCTION", f"指令日志格式错误：{path}: {line}")
        cycle, pc, word = int(fields[0]), int(fields[1]), int(fields[2], 16)
        require(cycle == len(rows) and 0 <= pc < len(image) and image[pc] == word,
                "INSTRUCTION", f"动态指令与本次镜像不一致：{path}: C{cycle}/PC{pc}")
        rows.append((cycle, pc, word))
    require(bool(rows), "INSTRUCTION", f"缺少指令：{path}")
    return rows


def routed_source_events(di_logs, dsw_instructions):
    """按实际执行的 SDO 配置标注 DI 源数据的已选目的；不推定无日志目的已接受。"""
    require(all(len(rows) == len(dsw_instructions) for rows in di_logs.values()),
            "LOG", "DSW 源端与指令日志观察窗不同")
    route, result = 0, {destination: [] for destination in range(74)}
    for cycle, _pc, word in dsw_instructions:
        if word >> 63 == 0:
            source, destination = (word >> 37) & 31, (word >> 32) & 31
            if source == 0 and 16 <= destination <= 29:
                shift = (destination - 16) * 32
                route = (route & ~(0xffffffff << shift)) | ((word & 0xffffffff) << shift)
        for destination in range(74):
            selection = (route >> (6 * destination)) & 63
            if 1 <= selection <= 38:
                row = di_logs[selection - 1][cycle]
                if row[1]:
                    result[destination].append((cycle, row[2]))
    return result


def check_log_implementation(workspace: Path, name: str, prefix: str, used_upus,
                             data: dict, expected: list[int], q: int, ret: int) -> dict:
    n = max(data["len"], 0)
    w = next((i + 1 for i in range(n) if data["input"][i] == 4), n)
    has_stop = w > 0 and data["input"][w - 1] == 4
    m = min(n, w + 2) if has_stop else n
    x_prefix = data["input"][:w]
    raw = data["input"][:m]
    di = {index: load_port_log(workspace / f"run/out/{prefix}dsw_di{index}.log")
          for index in range(38)}
    instructions = load_instruction_log(workspace, prefix, "dsw")
    uctl = load_instruction_log(workspace, prefix, "uctl")
    require(len(uctl) == len(instructions), "LOG", f"{name} UCTL/DSW 观察窗不同")
    routed = routed_source_events(di, instructions)
    words = lambda sequence: [word for _, word in sequence]
    exact_sequence([data["len"] & 0xffffffff], words(accepted(di[29])), label=f"{name} len设备返回")
    exact_sequence(raw, words(accepted(di[20])), label=f"{name} 全部M项设备返回")
    for port in range(16):
        if port not in (0, 9):
            exact_sequence([], accepted(di[20 + port]), label=f"{name} 不应活动的MRD{port}")
    # 默认检查来源端的有效与ready；同拍的每一条已选路地址/数据都保留，不裁掉填充拍。
    reads = []
    legal_writes = []
    for port in range(16):
        mwa, mwd, mra = (routed[24 + 3 * port + channel] for channel in range(3))
        if port != 8:
            exact_sequence([], mwa, label=f"{name} 非写口p{port}.MWA")
            exact_sequence([], mwd, label=f"{name} 非写口p{port}.MWD")
        if port == 9:
            exact_sequence([0x04080002], words(mra), label=f"{name} 单次len请求")
        elif port == 0:
            expected_mra = [address for i in range(m) for address in
                            (0x420 + i, 33 + i, int(i < n - 1))]
            exact_sequence(expected_mra, words(mra), label=f"{name} 完整读址及零mask填充")
            require(all(b[0] - a[0] == 1 for a, b in zip(mra, mra[1:])),
                    "SCHEDULE", f"{name} 三拍读址帧有气泡")
        else:
            exact_sequence([], mra, label=f"{name} 非读口p{port}.MRA")
        for cycle, address in mra:
            decoded = decode_address(address, padding_limit=64 if port == 0 else 32)
            if decoded:
                reads.append((cycle, port, *decoded))
    exact_sequence([(9, 9, 2)] + [(0, 0, 32 + i) for i in range(m)],
                   [event[1:] for event in sorted(reads)], label=f"{name} 合法读取范围及顺序")

    # 核对参数广播、原始返回、分类和候选在本次路由中的对应关系。
    parameter = [data["len"] & 0xffffffff]
    exact_sequence(parameter, words(routed[8]), label=f"{name} 供数核参数路径")
    exact_sequence(raw, words(routed[9]), label=f"{name} 原始返回到供数核路径")
    if prefix == "":
        expectations = {
            0: [int(x == 4) for x in x_prefix],
            1: x_prefix,
            2: [int(x == 5) for x in raw],
            4: [int(x in (4, 5)) for x in x_prefix],
            6: [(x + 10) & 0xffffffff for x in x_prefix],
        }
        for index, wanted in expectations.items():
            exact_sequence(wanted, words(accepted(di[index])), label=f"{name} Heavy DI{index}完整前缀")
        exact_sequence(raw, words(routed[0]), label=f"{name} 原始返回到UPU0路径")
        exact_sequence(raw, words(routed[2]), label=f"{name} 原始返回到UPU1路径")
        exact_sequence(parameter + expectations[4], words(routed[14]), label=f"{name} 写侧special参数/前缀")
        exact_sequence(expectations[6], words(routed[15]), label=f"{name} 写侧候选前缀")
    else:
        control = [item for x in x_prefix for item in (int(x == 5), int(x in (4, 5)))]
        payload = [item for x in x_prefix for item in (int(x == 4), x)]
        exact_sequence(parameter + raw, words(routed[10]), label=f"{name} 分类核参数/完整原始返回路径")
        exact_sequence(parameter + control, words(routed[14]), label=f"{name} 分类双字控制前缀")
        exact_sequence(payload, words(routed[15]), label=f"{name} 分类双字载荷前缀")
    # 参与核未选路的另一ALU输出可以有准备/状态运输；闲置核按完整UPU判断。
    active_sources = {2 * core + lane for _upt, core in used_upus for lane in (0, 1)}
    for index in set(range(16)) - active_sources:
        exact_sequence([], accepted(di[index]), label=f"{name} 闲置UPU输出DI{index}")

    # 三拍帧包括两个零mask槽和普通/特殊项候选；保留全部尾部，拒绝多余输出。
    writer = []
    mwa = dict(routed[48])
    mwd = dict(routed[49])
    require(len(mwa) == len(routed[48]) and len(mwd) == len(routed[49]),
            "PAIR", f"{name} 同周期重复请求")
    for cycle in sorted(set(mwa) | set(mwd)):
        require(cycle in mwa, "PAIR", f"{name} MWD缺少同拍MWA：C{cycle}")
        address, word = mwa[cycle], mwd.get(cycle)
        decoded = decode_address(address)
        if decoded:
            require(word is not None, "PAIR", f"{name} 合法地址缺同拍MWD：C{cycle}")
            legal_writes.append((cycle, *decoded, word))
        writer.append((cycle, address, word))
    expected_writer = []
    next_j = 0
    for x in x_prefix:
        emit = int(x not in (4, 5))
        special = (1 - emit) << 18
        expected_writer += [(emit, special), ((emit << 18) + next_j, (x + 10) & 0xffffffff)]
        next_j += emit
        expected_writer.append((0, (1 << 18) + next_j))
    if w:
        expected_writer += [(0, 1 << 18)]
    expected_writer += [(1 << 19, q), ((1 << 19) + 1, ret), (0, None)]
    exact_sequence(expected_writer, [(address, word) for _, address, word in writer],
                   label=f"{name} 完整写帧、零mask及返回")
    require(all(b[0] - a[0] == 1 for a, b in zip(writer, writer[1:])),
            "SCHEDULE", f"{name} 三拍写帧或尾部出现气泡")
    expected_writes = [(8, i, expected[i]) for i in range(q)] + [(9, 0, q), (9, 1, ret)]
    exact_sequence(expected_writes, [event[1:] for event in legal_writes],
                   label=f"{name} Q项压紧输出与两个返回请求")
    replayed = data["output_initial"].copy()
    for _cycle, bank, index, word in legal_writes:
        if bank == 8:
            replayed[index] = word
    exact_sequence(expected, replayed, label=f"{name} 日志请求回放的完整32项输出")

    # UPT0 已有少量目的端日志时，直接核对该目的端的值及接受，额外证据不外推到UPT1。
    observed_destinations = []
    for path in sorted((workspace / "run/out").glob(f"{prefix}dsw_do*.log")):
        match = re.fullmatch(re.escape(prefix) + r"dsw_do(\d+)\.log", path.name)
        if not match:
            continue
        destination = int(match[1])
        require(destination in routed, "LOG", f"未知目的端日志：{path}")
        destination_rows = load_port_log(path)
        require(len(destination_rows) == len(instructions), "LOG", f"目的端观察窗不完整：{path}")
        exact_sequence(routed[destination], accepted(destination_rows),
                       label=f"{name} 已有DO{destination}目的端日志")
        observed_destinations.append(destination)

    end_cycle = legal_writes[-1][0]
    last_activity = max((cycle for rows in di.values() for cycle, _ in accepted(rows)), default=-1)
    observation_end = len(instructions) - 1
    require(observation_end - last_activity >= 16, "DONE_WINDOW", f"{name} 日志尾部静默不足16拍")
    simend = [cycle for cycle, _pc, word in uctl
              if word >> 63 == 0 and (word >> 37) & 31 == 15]
    require(bool(simend) if not prefix else not simend, "END",
            f"{name} 仿真结束归属错误：只有UPT0应发WS_SIMEND")
    if simend:
        require(simend[0] > last_activity + 16, "END", f"{name} UCTL过早结束")
    output_cycles = [cycle for cycle, bank, _, _ in legal_writes if bank == 8]
    emitted = [i for i, x in enumerate(x_prefix) if x not in (4, 5)]
    ordinary = [output_cycles[i + 1] - output_cycles[i] for i in range(len(output_cycles) - 1)
                if emitted[i + 1] == emitted[i] + 1]
    start_cycle = uctl[0][0]
    elapsed = end_cycle - start_cycle
    return {
        "name": name, "pass": True, "upu_count": len(set(used_upus)), "used_upus": used_upus,
        "len": data["len"], "business_inputs_W": w, "source_reads_M": m,
        "outputs_Q": q, "return_values": [q, ret], "bit_match": 34, "bit_mismatch": 0,
        "read_requests": sorted(reads), "write_requests": legal_writes,
        "complete_writer_stream": writer, "observed_destinations": observed_destinations,
        "start_cycle": start_cycle, "finish_cycle": end_cycle, "e2e_delay": elapsed,
        "e2e_throughput": elapsed / w if w else None,
        "first_output_cycle": output_cycles[0] if output_cycles else None,
        "last_output_cycle": output_cycles[-1] if output_cycles else None,
        "net_throughput": ((output_cycles[-1] - output_cycles[0]) / (q - 1) if q > 1 else None),
        "ordinary_output_interval": sum(ordinary) / len(ordinary) if ordinary else None,
        "last_log_activity_cycle": last_activity, "observation_end": observation_end,
        "quiet_cycles": observation_end - last_activity,
        "evidence": "独立C、本次镜像、完整源日志、实际路由指令、地址/数据配对和DSW源端接受；已有DO日志另核目的端接受",
        "performance_endpoint": "UPU7的两个返回地址/数据在DSW DI14/15日志同拍有效且ready=1",
        "limitations": "没有目的端日志的通路只证明源端接受及已配置路由；不证明每个多播目的接受、物理RAM写沿或内部FIFO全空",
    }


def check_heavy_ii1(workspace: Path, name: str, prefix: str, used_upus,
                    data: dict, expected: list[int], q: int, ret: int) -> dict:
    """五核Heavy：保留全部事务与数值判据，核对独立比较、NOR控制和MAC地址的完整协议。"""
    n = max(data["len"], 0)
    w = next((i+1 for i in range(n) if data["input"][i] == 4), n)
    stopped = bool(w and data["input"][w-1] == 4)
    m = min(n, w+7) if stopped else n
    x_prefix, raw = data["input"][:w], data["input"][:m]
    parameter = [data["len"] & 0xffffffff]
    di = {i: load_port_log(workspace/f"run/out/dsw_di{i}.log") for i in range(38)}
    instructions = load_instruction_log(workspace, "", "dsw")
    uctl = load_instruction_log(workspace, "", "uctl")
    require(len(uctl) == len(instructions), "LOG", f"{name} 观察窗不同")
    routed = routed_source_events(di, instructions)
    words = lambda events: [word for _, word in events]
    exact_sequence(parameter, words(accepted(di[29])), label="Heavy参数返回")
    exact_sequence(raw, words(accepted(di[20])), label="Heavy全部原始返回")
    for port in set(range(16))-{0, 9}:
        exact_sequence([], accepted(di[20+port]), label=f"Heavy非业务MRD{port}")
    reads = []
    for port in range(16):
        mwa, mwd, mra = (routed[24+3*port+c] for c in range(3))
        if port != 8:
            exact_sequence([], mwa, label=f"Heavy非写口p{port}.MWA")
            exact_sequence([], mwd, label=f"Heavy非写口p{port}.MWD")
        wanted = [0x04080002] if port == 9 else list(range(0x420, 0x420+m)) if port == 0 else []
        exact_sequence(wanted, words(mra), label=f"Heavy完整p{port}.MRA")
        for cycle, address in mra:
            decoded = decode_address(address)
            require(decoded is not None, "ADDRESS", "Heavy不应发布空读地址")
            reads.append((cycle, port, *decoded))
    read_stream = routed[26]
    if m:
        require(all(b[0]-a[0] == 1 for a, b in zip(read_stream, read_stream[1:])),
                "SCHEDULE", "Heavy输入请求不是每拍一项")
        first_read = read_stream[0][0]
        exact_sequence([(first_read+2+i, x) for i, x in enumerate(raw)], accepted(di[20]),
                       label="Heavy读请求与实际返回的逐项对应")
    else:
        first_read = None
    source_addresses = ([1, 16, 1, 1, 2, 2, 2]+list(range(0x420, 0x420+m))) if n else [1]
    exact_sequence(source_addresses, words(accepted(di[9])), label="Heavy源端准备及全部读址")
    if n:
        packed = ((n-1) << 16) & 0xffffffff
        source_words = [0x04080002, 1, n-1, packed, packed, 1]
        source_words += [int(x != 4) for x in raw]
    else:
        source_words = [0x04080002, 0]
    exact_sequence(source_words, words(accepted(di[8])), label="Heavy参数及全部源端状态运输")

    emit = [int(x not in (4, 5)) for x in x_prefix]
    masks = [(1-flag) << 18 for flag in emit]
    candidates = [(x+10) & 0xffffffff for x in x_prefix]
    streams = {0: [int(x == 4) for x in x_prefix], 1: x_prefix,
               4: [0xffffffff if flag else 0xfffffffe for flag in emit], 5: candidates, 15: [q, ret]}
    for index, wanted in streams.items():
        exact_sequence(wanted, words(accepted(di[index])), label=f"Heavy完整DI{index}")
    paths = {0: raw, 3: [], 2: [], 4: streams[0], 5: x_prefix, 6: [],
             8: parameter, 9: raw, 12: parameter+candidates, 13: [q, ret],
             14: parameter+streams[4], 15: []}
    for destination, wanted in paths.items():
        exact_sequence(wanted, words(routed[destination]), label=f"Heavy选路DO{destination}")
    if w:
        for index in (0, 1, 4, 5):
            count = w
            latency = {0: 9, 1: 9, 4: 20, 5: 17}[index]
            exact_sequence([first_read+latency+i for i in range(count)],
                           [cycle for cycle, _ in accepted(di[index])],
                           label=f"Heavy同项前缀DI{index}相位")
    exact_sequence([], accepted(di[2]), label="Heavy闲置UPU1.DO0")
    exact_sequence([], accepted(di[3]), label="Heavy闲置UPU1.DO1")
    exact_sequence([], accepted(di[6]), label="Heavy闲置UPU3.DO0")
    exact_sequence([], accepted(di[7]), label="Heavy闲置UPU3.DO1")
    exact_sequence([], accepted(di[10]), label="Heavy闲置UPU5.DO0")
    exact_sequence([], accepted(di[11]), label="Heavy闲置UPU5.DO1")

    # 每个判断项一对地址/数据，包括4/5的零mask帧；两个返回同样完整配对。
    mwa, mwd = routed[48], routed[49]
    exact_sequence([c for c, _ in mwa], [c for c, _ in mwd], label="Heavy全部写通道同拍配对")
    expected_writer, next_j = [], 0
    for x, flag, mask in zip(x_prefix, emit, masks):
        expected_writer.append(((0x40000+next_j)-mask, (x+10) & 0xffffffff))
        next_j += flag
    expected_writer += [(0x80000, q), (0x80001, ret)]
    writer = [(c, address, word) for (c, address), (_c, word) in zip(mwa, mwd)]
    exact_sequence(expected_writer, [(a, d) for _c, a, d in writer], label="Heavy完整一拍帧与两个返回")
    exact_sequence([d for _c, _a, d in writer], words(accepted(di[12])), label="Heavy数据转发完整输出")
    exact_sequence([a for _c, a, _d in writer], words(accepted(di[14])), label="Heavy地址核完整输出")
    body_cycles = [c for c, _a, _d in writer[:w]]
    require(all(b-a == 1 for a, b in zip(body_cycles, body_cycles[1:])),
            "THROUGHPUT", "Heavy业务提交不是每拍一项")
    if w:
        require(body_cycles[0] == first_read+26, "SCHEDULE", "Heavy首项地址/候选相位错误")
    require(writer[-1][0] == writer[-2][0]+1, "RETURN", "Heavy两个返回未连续发布")
    legal_writes = []
    for cycle, address, word in writer:
        decoded = decode_address(address)
        if decoded is not None:
            legal_writes.append((cycle, *decoded, word))
    exact_sequence([(8, i, expected[i]) for i in range(q)]+[(9, 0, q), (9, 1, ret)],
                   [row[1:] for row in legal_writes], label="Heavy完整压紧输出与返回")
    replay = data["output_initial"].copy()
    for _c, bank, index, word in legal_writes:
        if bank == 8:
            replay[index] = word
    exact_sequence(expected, replay, label="Heavy与独立C的完整32项输出")

    # 读取本次指令流，防止只用旧日志或不同程序的输出代替本次产物。
    for core in (0, 1, 2, 3):
        cp_image = prog_hex.words(workspace, "cp", upt=0, index=core)
        dp_image = prog_hex.words(workspace, "dp", upt=0, index=core)
        lines = [line.split() for line in (workspace/f"run/out/upu{core}_inst.log").read_text().splitlines()
                 if line.strip() and not line.startswith("#")]
        require(len(lines) == len(instructions), "INSTRUCTION", f"Heavy UPU{core}指令观察窗不全")
        for cycle, fields in enumerate(lines):
            require(len(fields) == 5, "INSTRUCTION", f"Heavy UPU{core}指令格式错误")
            c, pc, code, dp, dcode = fields
            require(int(c) == cycle and cp_image[int(pc)] == int(code,16) and dp_image[int(dp)] == int(dcode,16),
                    "INSTRUCTION", f"Heavy UPU{core}指令与本次镜像不符：C{cycle}")
    for core in (4, 6, 7):
        image = prog_hex.words(workspace, "cp", upt=0, index=core)
        lines = [line.split() for line in (workspace/f"run/out/upu{core}_inst.log").read_text().splitlines()
                 if line.strip() and not line.startswith("#")]
        require(len(lines) == len(instructions), "INSTRUCTION", f"Medm辅助UPU{core}观察窗不全")
        for cycle, (c, pc, code) in enumerate(lines):
            require(int(c) == cycle and image[int(pc)] == int(code,16),
                    "INSTRUCTION", f"Medm辅助UPU{core}指令与镜像不符：C{cycle}")
    observed = []
    last_destination_activity = -1
    for path in sorted((workspace/"run/out").glob("dsw_do*.log")):
        destination = int(re.fullmatch(r"dsw_do(\d+)\.log", path.name)[1])
        rows = load_port_log(path)
        require(len(rows) == len(instructions), "LOG", f"Heavy DO{destination}观察窗不全")
        exact_sequence(routed[destination], accepted(rows), label=f"Heavy实际DO{destination}接受")
        last_destination_activity = max(last_destination_activity, max((c for c, _ in accepted(rows)), default=-1))
        observed.append(destination)
    last_activity = max(last_destination_activity, max(c for rows in di.values() for c, _ in accepted(rows)))
    observation_end = len(instructions)-1
    require(observation_end-last_activity >= 16, "DONE_WINDOW", "Heavy日志尾部静默不足16拍")
    simend = [c for c, _pc, word in uctl if word >> 63 == 0 and (word >> 37) & 31 == 15]
    require(bool(simend) and simend[0] > last_activity+16, "END", "Heavy仿真结束过早或缺失")
    output_cycles = [c for c, bank, _i, _v in legal_writes if bank == 8]
    emitted = [i for i, flag in enumerate(emit) if flag]
    ordinary = [b-a for i, (a,b) in enumerate(zip(output_cycles, output_cycles[1:])) if emitted[i+1] == emitted[i]+1]
    require(all(gap == 1 for gap in ordinary), "THROUGHPUT", "Heavy连续普通项未达到每拍一项")
    start, end = uctl[0][0], writer[-1][0]
    require(end-start == (61+w if w else 31), "SCHEDULE", "Heavy直接比较首尾不符")
    return dict(name=name, **{"pass": True}, upu_count=len(set(used_upus)), used_upus=used_upus,
                len=data["len"], business_inputs_W=w, source_reads_M=m, outputs_Q=q,
                return_values=[q,ret], bit_match=34, bit_mismatch=0,
                read_requests=sorted(reads), write_requests=legal_writes, complete_writer_stream=writer,
                observed_destinations=observed, start_cycle=start, finish_cycle=end,
                e2e_delay=end-start, e2e_throughput=(end-start)/w if w else None,
                first_output_cycle=output_cycles[0] if q else None, last_output_cycle=output_cycles[-1] if q else None,
                net_throughput=(output_cycles[-1]-output_cycles[0])/(q-1) if q>1 else None,
                ordinary_output_interval=sum(ordinary)/len(ordinary) if ordinary else None,
                steady_input_interval=1 if m>1 else None, steady_commit_interval=1 if w>1 else None,
                steady_commit_count=w, last_log_activity_cycle=last_activity,
                observation_end=observation_end, quiet_cycles=observation_end-last_activity,
                evidence="独立C、完整读写和来源流、本次指令镜像、逐项配对及已有DSW目的端接受",
                performance_endpoint="p8写端所选DI14地址/DI12数据的最后返回对同拍接受",
                limitations="软件模型日志证据；不证明物理RAM写沿、内部FIFO全空、任意背压或实体硬件")


def check_medm_ii1(workspace: Path, name: str, prefix: str, used_upus,
                   data: dict, expected: list[int], q: int, ret: int) -> dict:
    """四核Medm：外部期望保持原x+10和独立C，逐项核对直接比较、原值环与Q直达。"""
    req, exact = require, exact_sequence
    n = max(data['len'], 0)
    w = next((i+1 for i in range(n) if data['input'][i] == 4), n)
    m = min(n, w+7) if w and data['input'][w-1] == 4 else n
    xs, raw = data['input'][:w], data['input'][:m]
    di = {i: load_port_log(workspace/f'run/out/{prefix}dsw_di{i}.log') for i in range(38)}
    inst = load_instruction_log(workspace, prefix, 'dsw')
    uctl = load_instruction_log(workspace, prefix, 'uctl')
    routed = routed_source_events(di, inst)
    acc = lambda i: accepted(di[i])
    words = lambda events: [v for _, v in events]
    param = [data['len'] & 0xffffffff]
    neq4 = [int(x != 4) for x in xs]
    emit = [int(x not in (4, 5)) for x in xs]
    candidates = [(x+10) & 0xffffffff for x in xs]
    qstream = [q, ret] if w else []
    for i, wanted in {10: neq4, 11: emit, 12: [], 13: candidates+[q, ret],
                      15: qstream, 20: raw, 29: param}.items():
        exact(wanted, words(acc(i)), label=f'Medm直达完整DI{i}')
    for i in list(range(8))+list(set(range(20, 36))-{20, 29}):
        exact([], acc(i), label=f'Medm无关DI{i}')
    for dest, wanted in {8: param, 9: raw, 10: param+raw, 11: [],
                         12: param+raw, 13: qstream, 14: param+emit, 15: []}.items():
        exact(wanted, words(routed[dest]), label=f'Medm直达DO{dest}完整路由')
    reads = []
    read_stream = routed[26]
    for port in range(16):
        a, d, r = (routed[24+3*port+i] for i in range(3))
        if port != 8:
            exact([], a, label=f'Medm非写口{port}地址')
            exact([], d, label=f'Medm非写口{port}数据')
        wanted = [0x04080002] if port == 9 else list(range(0x420, 0x420+m)) if port == 0 else []
        exact(wanted, words(r), label=f'Medm p{port}完整读址')
        for cycle, address in r:
            decoded = decode_address(address)
            req(decoded is not None, 'ADDRESS', 'Medm读地址无合法bank')
            reads.append((cycle, port, *decoded))
    if m:
        first = read_stream[0][0]
        exact([(first+i, 0x420+i) for i in range(m)], read_stream, label='Medm连续供数')
        exact([(first+2+i, x) for i, x in enumerate(raw)], acc(20), label='Medm全部实际返回')
    # 绑定本例现排程，准备词不作为读请求；不把这些相位当作通用硬件时延。
    address_words = ([1, 16, 1, 1, 2, 2, 2]+list(range(0x420, 0x420+m))) if n else [1]
    exact(address_words, words(acc(9)), label='Medm源端准备与完整读址')
    if n:
        packed = ((n-1) << 16) & 0xffffffff
        state_words = [0x04080002, 1, n-1, packed, packed, 1]+[int(x != 4) for x in raw]
    else:
        state_words = [0x04080002, 0]
    exact(state_words, words(acc(8)), label='Medm全部源端状态运输')
    if w:
        req(first == 26, 'SCHEDULE', 'Medm首读相位不符')
        for index, offset in ((10, 7), (11, 8), (13, 14)):
            exact([first+offset+i for i in range(w)], [c for c, _ in acc(index)[:w]],
                  label=f'Medm DI{index}逐项相位')
    mwa, mwd = routed[48], routed[49]
    exact([c for c, _ in mwa], [c for c, _ in mwd], label='Medm全部写通道同拍配对')
    writer = []
    j = 0
    for x, flag in zip(xs, emit):
        writer.append((j+flag*0x40000, (x+10) & 0xffffffff))
        j += flag
    writer += [(0x80000, q), (0x80001, ret)]
    exact(writer, list(zip(words(mwa), words(mwd))), label='Medm完整帧含零mask和两返回')
    exact([a for a, _ in writer], words(acc(14)), label='Medm地址源完整流')
    cycles = [c for c, _ in mwa[:w]]
    req(all(b-a == 1 for a, b in zip(cycles, cycles[1:])), 'THROUGHPUT', 'Medm业务提交不是每拍一项')
    req(mwa[-1][0] == mwa[-2][0]+1, 'RETURN', 'Medm两个返回不连续')
    for index in (10, 11, 13):
        clocks = [c for c, _ in acc(index)[:w]]
        req(all(b-a == 1 for a, b in zip(clocks, clocks[1:])), 'THROUGHPUT', f'Medm DI{index}不是连续前缀')
    exact([c+1 for c, _ in acc(10)], [c for c, _ in acc(11)], label='Medm判4与许可晚一拍同项接续')
    legal = [(c, *decode_address(a), d) for (c, a), (_, d) in zip(mwa, mwd) if decode_address(a) is not None]
    exact([(8, i, expected[i]) for i in range(q)]+[(9, 0, q), (9, 1, ret)],
          [row[1:] for row in legal], label='Medm压紧写与两返回')
    replay = data['output_initial'].copy()
    for _c, bank, index, value in legal:
        if bank == 8:
            replay[index] = value
    exact(expected, replay, label='Medm独立C完整32项输出')
    for core in range(4, 8):
        image = prog_hex.words(workspace, "cp", upt=prog_hex.upt_index(prefix), index=core)
        rows = [line.split() for line in (workspace/f'run/out/{prefix}upu{core}_inst.log').read_text().splitlines() if line.strip() and not line.startswith('#')]
        req(len(rows) == len(inst), 'INSTRUCTION', f'Medm UPU{core}观察窗不足')
        for c, fields in enumerate(rows):
            cyc, pc, word = int(fields[0]), int(fields[1]), int(fields[2], 16)
            req(cyc == c and image[pc] == word, 'INSTRUCTION', f'Medm UPU{core}本次镜像不同')
    for path in (workspace/'run/out').glob(f'{prefix}dsw_do*.log'):
        dest = int(re.search(r'do(\d+)', path.name).group(1))
        exact(routed[dest], accepted(load_port_log(path)), label=f'Medm已有DO{dest}接受')
    last = max(c for rows in di.values() for c, _ in accepted(rows))
    req(len(inst)-1-last >= 16, 'QUIET', 'Medm静默不足16拍')
    req(not any(word >> 63 == 0 and (word >> 37) & 31 == 15 for _, _, word in uctl), 'END', 'Medm不应结束另一UPT')
    end_cycle = mwa[-1][0]
    req(end_cycle == (49+w if w else 27), 'SCHEDULE', 'Medm末次返回不符合本例排程')
    if w:
        exact([6, 6], [end[0]-start[0] for end, start in zip(mwd[-2:], acc(15))], label='Medm两份Q直达相位')
    # 两拍/四拍实际回环与入口保存；空路径不得进入业务循环。
    for core, callpc, bodypc, period in ((5, 27, 28, 2), (6, 37, 38, 4)):
        rows = [line.split() for line in (workspace/f'run/out/{prefix}upu{core}_inst.log').read_text().splitlines()
                if line.strip() and not line.startswith('#')]
        pcs = [(int(c), int(pc), int(word,16)) for c, pc, word in rows]
        calls = [r for r in pcs if (r[2] >> 62) & 1]
        visits = [r for r in pcs if bodypc <= r[1] < bodypc+period]
        if n:
            req(len(calls) == 1 and calls[0][1] == callpc, 'CALL', f'UPU{core}入口保存不符')
            req(bool(visits) and visits[0][1] == bodypc and visits[0][0] == calls[0][0]+1,
                'CALL', f'UPU{core}未直接进入首相位')
            req(all(b[0] == a[0]+1 and b[1] == bodypc+(a[1]-bodypc+1) % period
                    for a,b in zip(visits,visits[1:])), 'LOOP', f'UPU{core}回跳有气泡或错相位')
            if core == 5:
                req(pcs[-1][1] == 33, 'LOOP', 'UPU5未有限结束')
        else:
            req(not calls and not visits, 'EMPTY', f'UPU{core}空路径误入循环')
    output_cycles = [c for c, bank, _index, _value in legal if bank == 8]
    emitted = [i for i, x in enumerate(xs) if x not in (4, 5)]
    ordinary = [output_cycles[i+1]-output_cycles[i] for i in range(len(output_cycles)-1)
                if emitted[i+1] == emitted[i]+1]
    start_cycle = uctl[0][0]
    return dict(name=name, **{'pass': True}, upu_count=len(set(used_upus)), used_upus=used_upus,
                len=data['len'], business_inputs_W=w, source_reads_M=m, outputs_Q=q,
                return_values=[q, ret], bit_match=34, bit_mismatch=0,
                read_requests=sorted(reads), write_requests=legal,
                complete_writer_stream=[(c, address, value) for (c, address), (_, value) in zip(mwa, mwd)],
                observed_destinations=sorted(int(re.search(r'do(\d+)', p.name).group(1))
                                             for p in (workspace/'run/out').glob(f'{prefix}dsw_do*.log')),
                start_cycle=start_cycle, finish_cycle=end_cycle, e2e_delay=end_cycle-start_cycle,
                e2e_throughput=(end_cycle-start_cycle)/w if w else None,
                first_output_cycle=output_cycles[0] if output_cycles else None,
                last_output_cycle=output_cycles[-1] if output_cycles else None,
                net_throughput=(output_cycles[-1]-output_cycles[0])/(q-1) if q > 1 else None,
                ordinary_output_interval=sum(ordinary)/len(ordinary) if ordinary else None,
                steady_input_interval=1 if m > 1 else None,
                steady_commit_interval=1 if w > 1 else None, steady_commit_count=w,
                last_log_activity_cycle=last, observation_end=len(inst)-1, quiet_cycles=len(inst)-1-last,
                evidence='独立C、完整源日志、路由、逐项配对、本次镜像及已有目的接受',
                performance_endpoint='p8写端所选DI14地址/DI13数据的最后返回对同拍接受',
                limitations='软件模型日志；不证明无日志目的接受、物理RAM写沿、内部FIFO全空或任意背压')


def simulation_log_path(workspace: Path) -> Path:
    current = os.environ.get("PUT_CASE_LOG")
    if current:
        simulation = Path(current).expanduser().resolve()
    else:
        simulation = next((path for path in (
            workspace / "simulation.log", workspace / "run/out/run_sim.log", workspace / "public.log")
            if path.is_file()), workspace / "simulation.log")
    require(simulation.resolve().is_relative_to(workspace.resolve()), "END",
            "模型日志不属于本次运行目录")
    return simulation.resolve()


def model_command(workspace: Path) -> str | None:
    """只记录日志里已有的模型命令，不由诊断开关推定模型身份。"""
    found = None
    for line in simulation_log_path(workspace).read_text(encoding="utf-8").splitlines():
        if not line.startswith("+ "):
            continue
        try:
            argv = shlex.split(line[2:])
        except ValueError:
            continue
        if not argv:
            continue
        executable = Path(argv[0]).name
        if argv[0].endswith(".vrl") or (executable in ("vvp", "vvp.exe") and len(argv) > 1
                                       and Path(argv[1]).name != "uasm.vvp"):
            found = line[2:]
    return found


def check_logs(workspace: Path) -> list[dict]:
    simulation = simulation_log_path(workspace)
    require(">> Simulation End" in simulation.read_text(encoding="utf-8"), "END", "模型未正常结束")
    initial = []
    for _name, prefix, _used in IMPLEMENTATIONS:
        banks = {bank: read_bank(workspace, bank, prefix=prefix) for bank in (0, 8, 9)}
        length_word = banks[9][2]
        length = length_word - (1 << 32) if length_word & (1 << 31) else length_word
        require(length <= 32, "CONTRACT", "长度超过32项驻留域")
        initial.append({"len": length, "input": banks[0][32:64], "output_initial": banks[8][:32]})
    require(initial[0] == initial[1], "INPUT", "两实现的逻辑输入、len或输出初态不同")
    data = initial[0]
    tokens = run_c_reference(workspace, data)
    require(len(tokens) == 66, "REFERENCE", "独立C结果数量错误")
    ret, q = map(int, tokens[:2])
    require(ret == q and 0 <= q <= max(data["len"], 0), "REFERENCE", "C返回不在本例定义域")
    exact_sequence(data["input"], [int(word, 16) for word in tokens[34:]], label="独立C输入保持")
    expected = [int(word, 16) for word in tokens[2:34]]
    results = []
    for name, prefix, used in IMPLEMENTATIONS:
        try:
            check = check_heavy_ii1 if not prefix else check_medm_ii1
            results.append(check(workspace, name, prefix, used, data, expected, q, ret))
        except (OSError, ValueError, KeyError) as error:
            results.append({"name": name, "pass": False, "upu_count": len(set(used)), "error": str(error)})
    return results


def print_log_result(result: dict) -> None:
    metric = lambda value: "N/A" if value is None else f"{value:.10g}" if isinstance(value, float) else str(value)
    print(f"=== l1_branch3 ({result['name']}) ===")
    print("比较范围：32项输出及两个返回；日志请求、配对、接受、范围、前缀与静默另行检查")
    print(f"bit_match     : {metric(result.get('bit_match'))}")
    print(f"bit_mismatch  : {metric(result.get('bit_mismatch'))}")
    if not result["pass"]:
        print(f"ERROR: {result['error']}")
    print(f"RESULT: {'PASS' if result['pass'] else 'FAIL'}")
    print(f"=== PERFORMANCE ({result['name']}) ===")
    print(f"upu count      : {result['upu_count']}")
    print(f"input num      : {metric(result.get('business_inputs_W'))} (W，含停止项)")
    print(f"source reads   : {metric(result.get('source_reads_M'))} (M，含有限预读)")
    print(f"output num     : {metric(result.get('outputs_Q'))}")
    print(f"e2e start      : {metric(result.get('start_cycle'))} (UCTL首条指令)")
    print(f"e2e end        : {metric(result.get('finish_cycle'))} (DSW源端最后返回对接受)")
    print(f"e2e delay      : {metric(result.get('e2e_delay'))} cycles")
    print(f"e2e throughput : {metric(result.get('e2e_throughput'))} cyc/input")
    print(f"net throughput : {metric(result.get('net_throughput'))} cyc/output")
    print(f"ordinary output interval : {metric(result.get('ordinary_output_interval'))} cyc/output")
    if "steady_commit_interval" in result:
        print(f"steady commit interval : {metric(result.get('steady_commit_interval'))} cyc/input")
    print(f"quiet cycles   : {metric(result.get('quiet_cycles'))} (日志可见静默)")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path)
    parser.add_argument("--root", type=Path, help="本次独立运行目录")
    parser.add_argument("--vcd-diagnostics", action="store_true",
                        help="请求历史三拍VCD诊断；当前Heavy/Medm一拍部署均不适用，默认完整noVCD检查仍执行")
    args = parser.parse_args()
    root = (args.root or args.workspace or Path.cwd()).resolve()
    try:
        results = check_logs(root)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        results = [{"name": name, "pass": False, "upu_count": len(set(used)), "error": str(error)}
                   for name, _prefix, used in IMPLEMENTATIONS]
    diagnostics = {}
    if args.vcd_diagnostics:
        for name, _prefix, _used in IMPLEMENTATIONS:
            diagnostics[name] = {'pass': False, 'error': f'{name}已改为一拍部署；历史三拍VCD诊断不适用，默认完整noVCD业务检查仍执行'}
    passed = all(result["pass"] for result in results) and all(row["pass"] for row in diagnostics.values())
    try:
        command = model_command(root)
    except (OSError, ValueError):
        command = None
    report = {"pass": passed, "implementations": results, "vcd_diagnostics": diagnostics,
              "model": command, "model_identity_recorded": command is not None,
              "scope": "noVCD日志可见业务语义；源端接受和请求回放不等同物理RAM写入"}
    result_dir = root / "run/out" if (not (args.root or args.workspace) or root == ROOT.resolve()) else root
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "check-result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8", newline="\n")
    for result in results:
        print_log_result(result)
    for name, result in diagnostics.items():
        print(f"VCD diagnostics ({name}): {'PASS' if result['pass'] else 'FAIL'}")
        if not result["pass"]:
            print(result["error"])
    print("=== SUMMARY ===")
    print(f"bit_match     : {sum(result.get('bit_match') or 0 for result in results)}")
    print(f"bit_mismatch  : {sum(result.get('bit_mismatch') or 0 for result in results)}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    print("日志证据不包含无目的日志的逐目的接受、物理RAM写沿或内部FIFO全空。")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
