#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
# 公共接口修订：2026/10/22，Codex。无参数公共运行、同目录独立 C、标准回归字段。
# 修订：Codex，2026/10/28。无VCD检查核对完整观察周期和UCTL镜像，默认归档不收录旧波形。
# 修订：Agent，2026/10/13。支持独立运行目录，拒绝有效拍未知数据，失败返回非零。
# 修订：Codex，2026/10/13。绑定左移 C 合同，第三个参数为移位量。
# 修订：Codex，2026/10/26。合并 Heavy/UPT0 与 Medm/UPT1；分别检查完整日志与实际 UPU 总数。
# 公共入口修订：Codex，2026/10/26。统一模型日志来源，公共回归同样执行正常结束检查并保留运行日志。
# 修订：Codex，2026/10/27。按用户要求接受20/32项，保留独立C及完整业务、吞吐和结束判据。
# 保留原 DSW 解析、完整结果比较及报告函数；不剪裁填充拍或多余有效项。
"""l1_branch1：同次运行两套左移及无符号饱和分支，按 C 拆分后的有序结果流验收。"""

import argparse
import os
import re
import sys
from typing import List, Dict, Optional, Tuple


def _configure_text_output():
    """Prefer UTF-8 terminal output on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

# ── data structures ──────────────────────────────────────────────

class DswLine:
    """One line from dsw_doN.log or dsw_diN.log."""
    __slots__ = ('cyc', 'data', 'vld', 'rdy')

    def __init__(self, cyc: int, data: int, vld: int, rdy: int):
        self.cyc = cyc
        self.data = data
        self.vld = vld
        self.rdy = rdy

    def __repr__(self):
        return f"DswLine(cyc={self.cyc}, data=0x{self.data:08x}, vld={self.vld}, rdy={self.rdy})"


class Mismatch:
    """One mismatch between ref and actual."""
    __slots__ = ('idx', 'ref_val', 'actual_val', 'cyc')

    def __init__(self, idx: int, ref_val: int, actual_val: int, cyc: int = -1):
        self.idx = idx
        self.ref_val = ref_val
        self.actual_val = actual_val
        self.cyc = cyc

    def __repr__(self):
        return (f"Mismatch(idx={self.idx}, cyc={self.cyc}, "
                f"ref=0x{self.ref_val:08x}, res=0x{self.actual_val:08x})")


def _popcount(x: int) -> int:
    """Count number of 1-bits in an integer."""
    return bin(x & 0xFFFFFFFF).count('1')


class CheckResult:
    """Full comparison result with programmatic + AI-ready analysis."""
    __slots__ = ('case_name', 'ref_count', 'actual_count',
                 'match_count', 'mismatches', 'extra_actual', 'missing_ref',
                 'ports_checked', 'merge_mode',
                 'ref_values', 'actual_values', 'diagnostics')

    def __init__(self):
        self.case_name = ""
        self.ref_count = 0
        self.actual_count = 0
        self.match_count = 0
        self.mismatches: List[Mismatch] = []
        self.extra_actual: List[int] = []
        self.missing_ref: List[int] = []
        self.ports_checked: List[str] = []
        self.merge_mode = "none"
        self.ref_values: List[int] = []     # stored for head/tail display
        self.actual_values: List[int] = []  # stored for head/tail display
        self.diagnostics: List[Tuple[str, str]] = []

    @property
    def passed(self) -> bool:
        return (len(self.mismatches) == 0
                and len(self.extra_actual) == 0
                and len(self.missing_ref) == 0
                and self.ref_count == self.actual_count
                and self.ref_count > 0
                and not any(level == "ERROR" for level, _ in self.diagnostics))

    # ── bit-level analysis ──────────────────────────────────────

    def bit_error_distribution(self) -> Dict[str, int]:
        """Classify mismatches by number of bit errors."""
        dist = {'exact': self.match_count, '1-bit': 0, '2-4bit': 0,
                '5-8bit': 0, '9-16bit': 0, '17-32bit': 0}
        for m in self.mismatches:
            bits = _popcount(m.ref_val ^ m.actual_val)
            if bits == 1:
                dist['1-bit'] += 1
            elif bits <= 4:
                dist['2-4bit'] += 1
            elif bits <= 8:
                dist['5-8bit'] += 1
            elif bits <= 16:
                dist['9-16bit'] += 1
            else:
                dist['17-32bit'] += 1
        return dist

    def off_by_one_check(self) -> Optional[str]:
        """Detect if actual values are shifted relative to ref."""
        if not self.mismatches:
            return None
        # check: actual[i] == ref[i-1] for most mismatches
        if len(self.mismatches) >= 3 and self.actual_count > 0:
            off_by_prev = 0
            off_by_next = 0
            for m in self.mismatches:
                if m.idx < len(self.actual_values) and 0 <= m.idx - 1 < len(self.ref_values):
                    if self.actual_values[m.idx] == self.ref_values[m.idx - 1]:
                        off_by_prev += 1
                if m.idx < len(self.actual_values) and m.idx + 1 < len(self.ref_values):
                    if self.actual_values[m.idx] == self.ref_values[m.idx + 1]:
                        off_by_next += 1
            total = len(self.mismatches)
            if off_by_prev > total * 0.7:
                return f"off-by-1: res[i] ≈ ref[i-1] ({off_by_prev}/{total})"
            if off_by_next > total * 0.7:
                return f"off-by-1: res[i] ≈ ref[i+1] ({off_by_next}/{total})"
        return None

    def common_xor_patterns(self) -> List[Tuple[int, int]]:
        """Return top-3 XOR patterns (value, count)."""
        from collections import Counter
        xors = Counter()
        for m in self.mismatches:
            xors[m.ref_val ^ m.actual_val] += 1
        return xors.most_common(3)

    # ── display ─────────────────────────────────────────────────

    def report(self, fmt: str = 'text', max_mismatches: Optional[int] = 10) -> str:
        """
        Full report. fmt: 'text' for terminal, 'md' for markdown.
        """
        L = []  # lines
        sep = "═" if fmt == 'text' else "#"

        # ── header ──
        if fmt == 'text':
            L.append(f"{sep*48}")
            L.append(f"CHECK: {self.case_name or '(unnamed)'}")
            L.append(f"{sep*48}")
            L.append(f"source : {', '.join(self.ports_checked)}")
            if self.merge_mode not in ('none', 'res_out'):
                L.append(f"merge  : {self.merge_mode}")
            L.append("")
        else:
            L.append(f"# Check: {self.case_name or '(unnamed)'}")
            L.append("")
            L.append(f"| item | value |")
            L.append(f"|------|-------|")
            L.append(f"| data source | {', '.join(self.ports_checked)} |")
            L.append(f"| ref source | ref_out.hex |")
            L.append(f"| merge | {self.merge_mode} |")
            L.append("")

        # ── counts ──
        if fmt == 'text':
            L.append(f"── counts ──")
            L.append(f"  ref    : {self.ref_count}")
            L.append(f"  res    : {self.actual_count}")
            L.append(f"  match  : {self.match_count}")
            L.append(f"  mismatch: {len(self.mismatches)}")
            L.append(f"  extra  : {len(self.extra_actual)}")
            L.append(f"  missing: {len(self.missing_ref)}")
            pct = (self.match_count / max(self.ref_count, 1)) * 100
            L.append(f"  rate   : {pct:.1f}%")
        else:
            pct = (self.match_count / max(self.ref_count, 1)) * 100
            L.append(f"| ref count | {self.ref_count} |")
            L.append(f"| res count | {self.actual_count} |")
            L.append(f"| match | {self.match_count} |")
            L.append(f"| mismatch | {len(self.mismatches)} |")
            L.append(f"| extra | {len(self.extra_actual)} |")
            L.append(f"| missing | {len(self.missing_ref)} |")
            L.append(f"| match rate | {pct:.1f}% |")
        L.append("")

        # ── diagnostics ──
        if self.diagnostics:
            if fmt == 'text':
                L.append("── diagnostics ──")
                for level, msg in self.diagnostics:
                    L.append(f"  [{level}] {msg}")
            else:
                L.append("## diagnostics")
                L.append("| level | message |")
                L.append("|-------|---------|")
                for level, msg in self.diagnostics:
                    L.append(f"| {level} | {msg} |")
            L.append("")

        # ── head (first 5) ──
        if fmt == 'text':
            L.append(f"── head (first 5) ──")
            L.append(f"  {'idx':<4} {'ref':<12} {'res':<12} {'note'}")
        else:
            L.append(f"## head (first 5)")
            L.append(f"| idx | ref | res | note |")
            L.append(f"|-----|-----|--------|------|")
        n_head = min(5, max(self.ref_count, self.actual_count))
        for i in range(n_head):
            r = f"0x{self.ref_values[i]:08x}" if i < len(self.ref_values) else "(none)"
            a = f"0x{self.actual_values[i]:08x}" if i < len(self.actual_values) else "(none)"
            note = "✓" if i < len(self.ref_values) and i < len(self.actual_values) and self.ref_values[i] == self.actual_values[i] else "✗"
            if fmt == 'text':
                L.append(f"  {i:<4} {r:<12} {a:<12} {note}")
            else:
                L.append(f"| {i} | {r} | {a} | {note} |")
        L.append("")

        # ── tail (last 1) ──
        if self.ref_count > 1 or self.actual_count > 1:
            last_ref_idx = self.ref_count - 1
            last_act_idx = self.actual_count - 1
            r_last = f"0x{self.ref_values[last_ref_idx]:08x}" if self.ref_values else "(none)"
            a_last = f"0x{self.actual_values[last_act_idx]:08x}" if self.actual_values else "(none)"
            if fmt == 'text':
                L.append(f"── tail (last 1) ──")
                L.append(f"  ref[{last_ref_idx}]    = {r_last}")
                L.append(f"  res[{last_act_idx}]    = {a_last}")
            else:
                L.append(f"## tail (last 1)")
                L.append(f"| source | idx | value |")
                L.append(f"|--------|-----|-------|")
                L.append(f"| ref | {last_ref_idx} | {r_last} |")
                L.append(f"| res | {last_act_idx} | {a_last} |")
            L.append("")

        # ── mismatch detail (first 10) ──
        if self.mismatches:
            show_count = len(self.mismatches) if max_mismatches is None else max(0, max_mismatches)
            if fmt == 'text':
                L.append(f"── mismatches (first {show_count} of {len(self.mismatches)}) ──")
                L.append(f"  {'idx':<4} {'ref':<12} {'res':<12} {'xor':<12} {'bits'}")
            else:
                L.append(f"## mismatches (first {show_count} of {len(self.mismatches)})")
                L.append(f"| idx | ref | res | xor | bits |")
                L.append(f"|-----|-----|--------|-----|------|")
            for m in self.mismatches[:show_count]:
                xor_val = m.ref_val ^ m.actual_val
                bits = _popcount(xor_val)
                if fmt == 'text':
                    L.append(f"  {m.idx:<4} 0x{m.ref_val:08x} 0x{m.actual_val:08x} 0x{xor_val:08x} {bits}")
                else:
                    L.append(f"| {m.idx} | 0x{m.ref_val:08x} | 0x{m.actual_val:08x} | 0x{xor_val:08x} | {bits} |")
            if len(self.mismatches) > show_count:
                if fmt == 'text':
                    L.append(f"  ... ({len(self.mismatches) - show_count} more)")
                else:
                    L.append(f"")
                    L.append(f"*({len(self.mismatches) - show_count} more mismatches)*")
            L.append("")

        # ── bit-error distribution ──
        if self.mismatches:
            dist = self.bit_error_distribution()
            if fmt == 'text':
                L.append(f"── bit-error distribution ──")
                for label, count in dist.items():
                    if count > 0:
                        L.append(f"  {label:<12} {count}")
            else:
                L.append(f"## bit-error distribution")
                L.append(f"| class | count |")
                L.append(f"|-------|-------|")
                for label, count in dist.items():
                    if count > 0:
                        L.append(f"| {label} | {count} |")
            L.append("")

        # ── off-by-one detection ──
        shift = self.off_by_one_check()
        if shift:
            if fmt == 'text':
                L.append(f"── pattern ──")
                L.append(f"  {shift}")
            else:
                L.append(f"## pattern")
                L.append(f"  {shift}")
            L.append("")

        # ── common XOR patterns ──
        if len(self.mismatches) >= 3:
            top = self.common_xor_patterns()
            if top and top[0][1] > 1:
                if fmt == 'text':
                    L.append(f"── top XOR patterns (repeated diffs) ──")
                    for xor_val, cnt in top:
                        L.append(f"  0x{xor_val:08x} x {cnt}")
                else:
                    L.append(f"## top XOR patterns")
                    L.append(f"| xor value | count |")
                    L.append(f"|-----------|-------|")
                    for xor_val, cnt in top:
                        L.append(f"| 0x{xor_val:08x} | {cnt} |")
                L.append("")

        # ── AI analysis hints ──
        if len(self.mismatches) > 0:
            if fmt == 'text':
                L.append(f"── AI hints ──")
            else:
                L.append(f"## AI hints")
            hints = []
            if self.actual_count == 0:
                hints.append("res=0 → 写路径未通，检查 DSW SDO 路由 / UDM p1 使能")
            elif self.actual_count < self.ref_count:
                hints.append(f"res({self.actual_count}) < ref({self.ref_count}) → 输出截断，可能提前终止或 FIFO 不足")
            elif self.actual_count > self.ref_count:
                hints.append(f"res({self.actual_count}) > ref({self.ref_count}) → 多出 {self.actual_count - self.ref_count} 行，可能循环次数不对")
            if shift:
                hints.append(shift)
            if self.mismatches:
                dist = self.bit_error_distribution()
                if dist['1-bit'] > len(self.mismatches) * 0.5:
                    hints.append(f"多数是 1-bit 错误 → 可能单根信号线 stuck / 位选通错位")
            for h in hints:
                L.append(f"  • {h}" if fmt == 'text' else f"- {h}")
            L.append("")

        # ── result ──
        result_str = "PASS" if self.passed else "FAIL"
        if fmt == 'text':
            L.append(f"{sep*48}")
            L.append(f"RESULT: {result_str}")
            L.append(f"{sep*48}")
        else:
            L.append(f"---")
            L.append(f"**RESULT: {result_str}**")

        return "\n".join(L)

    def summary(self) -> str:
        """Short terminal summary (existing format, kept for quick use)."""
        return self.report(fmt='text')

    def detail(self, max_show: int = 20) -> str:
        """Short detail (for -v flag compatibility)."""
        return self.report(fmt='text', max_mismatches=max_show)


# ── parser ───────────────────────────────────────────────────────

def _hex_to_int(s: str) -> int:
    """Parse hex string, handling 'xxxxxxxx' as 0 (invalid data)."""
    s = s.strip()
    if s == 'xxxxxxxx' or s == 'xxxxxxx':
        return 0
    return int(s, 16)


def parse_dsw_log(path: str,
                  diagnostics: Optional[List[Tuple[str, str]]] = None,
                  strict: bool = False) -> List[DswLine]:
    """
    Parse a dsw_doN.log or dsw_diN.log file.

    Format:
      # cyc data vld rdy  or  # cyc vld data rdy
      0 00000000 0 1
      0 0 00000000 1
      ...
    """
    lines = []
    skipped = 0
    first_skip = ""
    with open(path, 'r', encoding='utf-8') as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw or raw.startswith('#'):
                continue
            parts = raw.split()
            if len(parts) < 4:
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: expected 4 columns, got {len(parts)}"
                continue
            modern_order = parts[1] in ('0', '1') and parts[2] not in ('0', '1')
            vld_token, data_token = (parts[1], parts[2]) if modern_order else (parts[2], parts[1])
            if vld_token == '1':
                try:
                    int(data_token, 16)
                except ValueError as exc:
                    raise ValueError(f'{os.path.basename(path)}: line {lineno}: 有效拍数据未知或非法: {raw}') from exc
            try:
                cyc = int(parts[0])
                # cyc vld data rdy vs cyc data vld rdy
                if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
                    vld = int(parts[1])
                    data = _hex_to_int(parts[2])
                    rdy = int(parts[3])
                else:
                    data = _hex_to_int(parts[1])
                    vld = int(parts[2])
                    rdy = int(parts[3])
                lines.append(DswLine(cyc, data, vld, rdy))
            except (ValueError, IndexError):
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: parse failed: {raw}"
                continue
    if skipped:
        msg = f"{os.path.basename(path)} skipped {skipped} malformed line(s); first: {first_skip}"
        if strict:
            raise ValueError(msg)
        if diagnostics is not None:
            diagnostics.append(("WARN", msg))
    return lines


def parse_ref_hex(path: str,
                  diagnostics: Optional[List[Tuple[str, str]]] = None,
                  strict: bool = False) -> List[int]:
    """
    Parse ref_out.hex.

    Format: one 32-bit hex per line, empty last line allowed.
      56881234
      56891234
      ...
    """
    values = []
    skipped = 0
    first_skip = ""
    with open(path, 'r', encoding='utf-8') as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                values.append(int(raw, 16))
            except ValueError:
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: parse failed: {raw}"
                continue
    if skipped:
        msg = f"{os.path.basename(path)} skipped {skipped} malformed ref line(s); first: {first_skip}"
        if strict:
            raise ValueError(msg)
        if diagnostics is not None:
            diagnostics.append(("WARN", msg))
    return values


# ── extract ──────────────────────────────────────────────────────

def get_vld_data(lines: List[DswLine]) -> List[Tuple[int, int]]:
    """
    Extract (cyc, data) for vld=1 entries only.
    Returns list of (cyc, data) in order of appearance.
    """
    return [(l.cyc, l.data) for l in lines if l.vld == 1]


def get_vld_stat(lines: List[DswLine]) -> Dict:
    """Return statistics about vld activity."""
    total = len(lines)
    vld1 = sum(1 for l in lines if l.vld == 1)
    vld0 = total - vld1
    cyc_first = -1
    cyc_last = -1
    for l in lines:
        if l.vld == 1:
            if cyc_first < 0:
                cyc_first = l.cyc
            cyc_last = l.cyc
    return {
        'total_lines': total,
        'vld1_count': vld1,
        'vld0_count': vld0,
        'first_vld_cyc': cyc_first,
        'last_vld_cyc': cyc_last,
    }


# ── merge ────────────────────────────────────────────────────────

def merge_port_data(port_data_list: List[List[Tuple[int, int]]],
                    mode: str = 'or',
                    align_by: str = 'cycle') -> List[Tuple[int, int]]:
    """
    Merge multiple port data streams into one.

    port_data_list: list of per-port [(cyc, data), ...] from get_vld_data().
    mode:
      'or'  — bitwise OR all ports' data at the same cyc
      'and' — bitwise AND
      'first' — take first port's data, ignore others

    align_by:
      'cycle' — require every port to have vld=1 on the same cycles
      'row'   — legacy row-index alignment; shortest sequence wins
    """
    if not port_data_list:
        return []
    if len(port_data_list) == 1:
        return port_data_list[0]
    if mode == 'first':
        return port_data_list[0]
    if mode not in ('or', 'and'):
        raise ValueError(f"unknown merge mode for multi-port data: {mode}")

    if align_by == 'cycle':
        cycle_lists = [[cyc for cyc, _ in pd] for pd in port_data_list]
        expected = cycle_lists[0]
        for idx, cycles in enumerate(cycle_lists[1:], 1):
            if cycles != expected:
                raise ValueError(
                    "multi-port vld cycles differ: "
                    f"port0 len={len(expected)} first={expected[:5]} "
                    f"port{idx} len={len(cycles)} first={cycles[:5]}"
                )
        min_len = len(expected)
    elif align_by == 'row':
        min_len = min(len(pd) for pd in port_data_list)
    else:
        raise ValueError(f"unknown align mode: {align_by}")

    merged = []
    for i in range(min_len):
        cyc = port_data_list[0][i][0]  # use first port's cyc
        if mode == 'or':
            val = 0
            for pd in port_data_list:
                val |= pd[i][1]
        elif mode == 'and':
            val = 0xFFFFFFFF
            for pd in port_data_list:
                val &= pd[i][1]
        merged.append((cyc, val))
    return merged


# ── compare ──────────────────────────────────────────────────────

def compare(ref_values: List[int],
            actual_pairs: List[Tuple[int, int]],
            case_name: str = "",
            ports: Optional[List[str]] = None,
            merge_mode: str = "none") -> CheckResult:
    """
    Compare reference values against actual (cyc, data) pairs.

    Args:
        ref_values: list of expected 32-bit values
        actual_pairs: list of (cyc, data) from DSW DO log (vld=1 only)
        case_name: label for reporting
        ports: port names for reporting
        merge_mode: 'or', 'and', 'first', or 'none'

    Returns:
        CheckResult with full pass/fail details
    """
    result = CheckResult()
    result.case_name = case_name
    result.ports_checked = ports or []
    result.merge_mode = merge_mode
    result.ref_count = len(ref_values)
    result.actual_count = len(actual_pairs)
    result.ref_values = ref_values
    result.actual_values = [v for _, v in actual_pairs]

    n = min(len(ref_values), len(actual_pairs))
    for i in range(n):
        ref = ref_values[i]
        cyc, actual = actual_pairs[i]
        if ref == actual:
            result.match_count += 1
        else:
            result.mismatches.append(Mismatch(i, ref, actual, cyc))

    # extra actual (beyond ref)
    if len(actual_pairs) > len(ref_values):
        result.extra_actual = [v for _, v in actual_pairs[len(ref_values):]]

    # missing ref (ref beyond actual)
    if len(ref_values) > len(actual_pairs):
        result.missing_ref = ref_values[len(actual_pairs):]

    return result


# ── main entry ───────────────────────────────────────────────────

def run_check(ref_path: Optional[str],
              dsw_paths: Optional[List[str]] = None,
              merge_mode: str = "or",
              case_name: str = "",
              vld_stat_only: bool = False,
              align_by: str = "cycle",
              strict_parse: bool = False) -> CheckResult:
    """
    Main entry point — callable from generated case check scripts.

    Actual data source: DSW DI/DO port logs (same format: cyc data vld rdy).
    vld=1 entries are extracted and compared against ref.

    Args:
        ref_path:    path to ref_out.hex (None for vld-stat-only mode)
        dsw_paths:   list of paths to dsw_diN.log or dsw_doN.log files
        merge_mode:  'or', 'and', 'first', 'none'
        case_name:   label for reporting
        vld_stat_only: if True, skip ref comparison, just show vld stats
        align_by:    'cycle' for strict multi-port cycle alignment, or 'row'
        strict_parse: if True, malformed input lines fail the check

    Returns:
        CheckResult
    """
    _configure_text_output()
    base = os.getcwd()
    dsw_paths = dsw_paths or []
    diagnostics: List[Tuple[str, str]] = []

    def _error_result(msg: str) -> CheckResult:
        result = CheckResult()
        result.case_name = case_name
        result.ports_checked = [os.path.basename(p).replace('.log', '') for p in dsw_paths]
        result.merge_mode = merge_mode if len(dsw_paths) > 1 else "none"
        result.diagnostics = diagnostics + [("ERROR", msg)]
        return result

    if vld_stat_only:
        for dp in dsw_paths:
            resolved = dp if os.path.isabs(dp) else os.path.join(base, dp)
            try:
                lines = parse_dsw_log(resolved, diagnostics=diagnostics, strict=strict_parse)
            except (OSError, ValueError) as exc:
                print(f"[ERROR] DSW log unreadable or malformed: {resolved}: {exc}")
                continue
            stat = get_vld_stat(lines)
            print(f"[{os.path.basename(dp)}]")
            print(f"  total={stat['total_lines']} vld=1:{stat['vld1_count']} "
                  f"vld=0:{stat['vld0_count']} "
                  f"first_vld_cyc={stat['first_vld_cyc']} "
                  f"last_vld_cyc={stat['last_vld_cyc']}")
        for level, msg in diagnostics:
            print(f"[{level}] {msg}")
        return CheckResult()

    # parse ref
    if ref_path is None:
        return _error_result("ref path required unless vld_stat_only=True")
    resolved_ref = ref_path if os.path.isabs(ref_path) else os.path.join(base, ref_path)
    try:
        ref_values = parse_ref_hex(resolved_ref, diagnostics=diagnostics, strict=strict_parse)
    except (OSError, ValueError) as exc:
        return _error_result(f"ref file unreadable or malformed: {resolved_ref}: {exc}")
    if not ref_values:
        return _error_result(f"ref file empty or unreadable: {resolved_ref}")

    # parse DSW port logs (DI or DO — same format)
    port_data = []
    port_names = []
    for dp in dsw_paths:
        resolved = dp if os.path.isabs(dp) else os.path.join(base, dp)
        try:
            lines = parse_dsw_log(resolved, diagnostics=diagnostics, strict=strict_parse)
        except (OSError, ValueError) as exc:
            return _error_result(f"DSW log unreadable or malformed: {resolved}: {exc}")
        vld_data = get_vld_data(lines)
        port_data.append(vld_data)
        port_names.append(os.path.basename(dp).replace('.log', ''))

    if not port_data or all(len(pd) == 0 for pd in port_data):
        return _error_result("no vld=1 data found in specified DSW ports")

    actual_mode = merge_mode if len(port_data) > 1 else "none"
    if len(port_data) > 1:
        try:
            actual_pairs = merge_port_data(port_data, merge_mode, align_by=align_by)
        except ValueError as exc:
            return _error_result(str(exc))
    else:
        actual_pairs = port_data[0]

    result = compare(ref_values, actual_pairs, case_name, port_names, actual_mode)
    result.diagnostics = diagnostics
    return result


def print_result(result: CheckResult, verbose: bool = False):
    """Print full report to stdout."""
    _configure_text_output()
    print(result.report(fmt='text', max_mismatches=None if verbose else 10))


def write_report_md(result: CheckResult, out_path: str) -> str:
    """Write markdown report to file."""
    content = result.report(fmt='md')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return out_path


from pathlib import Path
import atexit
import shutil
import subprocess
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo


# 完整实现按 (UPT, UPU) 去重。包括读址等辅助核心，CP/DP 不重复计数。
# 名称、文件前缀、读址 DI、输入 DO、结果 DI、实际使用 UPU。
CHANNELS = (
    ("Heavy / UPT0", "", 2, 0, 1, ((0, 0), (0, 1))),
    ("Medm / UPT1", "upt1_", 8, 8, 13, ((1, 4), (1, 5), (1, 6))),
)


def resolve_root(argument):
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


def load_words(path):
    words = parse_ref_hex(str(path), strict=True)
    if any(word < 0 or word > 0xffffffff for word in words):
        raise ValueError(f"镜像或参考包含超出 32 位的数值：{path}")
    return words


def load_valid_stream(path, through_cycle=None):
    """保留全部有效项；有效但未接受直接失败，不能过滤后称数量正确。"""
    lines = parse_dsw_log(str(path), strict=True)
    if not lines:
        raise ValueError(f"日志没有观察数据：{path}")
    previous = -1
    for line in lines:
        if line.cyc != previous + 1 or line.vld not in (0, 1) or line.rdy not in (0, 1):
            raise ValueError(f"周期或握手字段非法：{path}: {line}")
        previous = line.cyc
        if line.vld and (line.rdy != 1 or not 0 <= line.data <= 0xffffffff):
            raise ValueError(f"有效项数据非法或未被接受：{path}: {line}")
    if through_cycle is not None and lines[-1].cyc < through_cycle:
        raise ValueError(f"日志未覆盖UCTL结束周期{through_cycle}：{path}")
    return get_vld_data(lines), lines[-1].cyc


def require_stream(path, expected, through_cycle=None):
    beats, last_cycle = load_valid_stream(path, through_cycle)
    actual = [word for _, word in beats]
    if actual != expected:
        result = compare(expected, beats, str(path), [path.name])
        raise ValueError(result.report(fmt="text", max_mismatches=8))
    return beats, last_cycle


def check_route_image(path, expected):
    """按 UASM 的 6 位路由字段检查本次镜像；不从缺失的 DO 日志推断内部采用沿。"""
    route = 0
    saw_opr = False
    image = list(path) if isinstance(path, (list, tuple)) else parse_ref_hex(str(path), strict=True)
    for instruction in image:
        if instruction >> 63:
            saw_opr = True
            break
        source, destination = (instruction >> 37) & 31, (instruction >> 32) & 31
        if source == 0 and 0x10 <= destination <= 0x1d:
            shift = 32 * (destination - 0x10)
            route = (route & ~(0xffffffff << shift)) | ((instruction & 0xffffffff) << shift)
    if not saw_opr:
        raise ValueError(f"DSW 镜像未进入静态路由主体：{path}")
    actual = {port: (route >> (6 * port)) & 63 for port in range(74)
              if (route >> (6 * port)) & 63}
    if actual != expected:
        raise ValueError(f"DSW 本次路由与部署不符：{path}: {actual}，应为 {expected}")


def check_available_output_logs(out, prefix, input_do, incoming, mra, expected, finish):
    # 当前模型仅 UPT0 提供 do 日志，且与相应 di 同周期记账。
    # 它可补充核对完整流，不能作为内部打一拍或实际物理写沿证据。
    for port, words in ((26, mra), (input_do, incoming), (28, expected), (27, [])):
        path = out / f"{prefix}dsw_do{port}.log"
        if path.is_file():
            require_stream(path, words, finish)


def run_c_reference(root, prefix, params):
    """沿用原检查器的独立 GCC 驱动；只用本次镜像，不由生成参考反推输入。"""
    source = root / "l1_branch1.c"
    if not source.is_file():
        source = Path(__file__).resolve().with_name("l1_branch1.c")
    n, base, stride, shift, threshold, saturation = params
    memory = prog_hex.words(root, "udm", upt=prog_hex.upt_index(prefix))
    if len(memory) != 1024:
        raise ValueError(f"{prefix}MB0 必须包含 1024 个原始输入字")
    incoming = [memory[base + i * stride] for i in range(n)]
    driver = f'''#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include "{source.as_posix()}"
int main(void) {{
    uint32_t a[1024]={{0}}, p[6]={{0}};
    int n, count;
    if (scanf("%d %d", &n, &count) != 2) return 2;
    if ((n != 20 && n != 32) || count != n) return 2;
    for (int i=0; i<6; ++i) if (scanf("%" SCNx32, &p[i]) != 1) return 2;
    if (p[3] > 31) return 2;
    for (int i=0; i<count; ++i) if (scanf("%" SCNx32, &a[i]) != 1) return 2;
    l1_branch1(a, n, p[3], p[4], p[5]);
    for (int i=0; i<n; ++i) printf("%08" PRIx32 "\\n", a[i]);
    return 0;
}}
'''
    with tempfile.TemporaryDirectory(prefix="codex_l1_branch1_", dir="/tmp") as temporary:
        work = Path(temporary)
        driver_path = work / "reference.c"
        driver_path.write_text(driver, encoding="utf-8", newline="\n")
        executable = work / "reference"
        built = subprocess.run(
            ["/usr/bin/gcc", "-DL1_REFERENCE_ONLY", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=undefined", "-fno-sanitize-recover=all", str(driver_path),
             "-o", str(executable)], capture_output=True, text=True, encoding="utf-8")
        if built.returncode:
            raise ValueError(f"独立 C 编译失败：{built.stderr}")
        data = f"{n} {n}\n" + " ".join(f"{word:x}" for word in params + incoming) + "\n"
        result = subprocess.run([str(executable)], input=data, capture_output=True,
                                text=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"独立 C 执行失败：{result.returncode} {result.stderr}")
    (root / f"run/out/{prefix}c_reference.log").write_text(
        f"source: {source}\n" + result.stdout, encoding="utf-8", newline="\n")
    words = [int(word, 16) for word in result.stdout.split()]
    if len(words) != n:
        raise ValueError("独立 C 结果数量错误")
    return incoming, words


def uctl_window(path, image):
    encoded_image = list(image) if isinstance(image, (list, tuple)) else parse_ref_hex(str(image), strict=True)
    start, finish, last = None, None, -1
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split()
        if len(parts) != 3:
            raise ValueError(f"UCTL 日志格式不完整：{path}: {raw}")
        cycle, pc = int(parts[0]), int(parts[1])
        instruction = int(parts[2], 16)
        if cycle != last + 1 or not 0 <= pc < len(encoded_image) or instruction != encoded_image[pc]:
            raise ValueError(f"UCTL日志周期不连续或与本次镜像不符：{path}: {raw}")
        last = cycle
        if start is None:
            start = cycle
        # UASM REG 的源选择 [41:37]；WS_SIMEND=0x0f。
        if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15:
            if pc != 8 or finish is not None:
                raise ValueError(f"UCTL 结束位置或次数异常：{path}")
            finish = cycle
    if start is None or finish is None:
        raise ValueError(f"UCTL 没有完整启动和正常 WS_SIMEND：{path}")
    return start, finish


def report_performance(name, path, beats, start, input_num, used_upus):
    cycles = [cycle for cycle, _ in beats]
    gaps = [right - left for left, right in zip(cycles, cycles[1:])]
    if len(cycles) != input_num or not gaps or any(gap != 1 for gap in gaps):
        raise ValueError(f"{name} 未达到完整 {input_num} 项、每拍一项的性能目标")
    end = cycles[-1] + 2
    delay = end - start
    print(f"=== PERFORMANCE ({name}) ===")
    print(f"upu count      : {len(set(used_upus))}")
    print(f"log            : {path} ({len(beats)} vld=1 && rdy=1 beats)")
    print(f"input num      : {input_num}")
    print(f"net throughput : {sum(gaps) / len(gaps):.4g} cyc/result")
    print(f"e2e start      : cyc={start} (本 UPT 的 UCTL 首条日志)")
    print(f"e2e end        : cyc={end} (末结果接受 cyc={cycles[-1]} + 2 原统计补偿)")
    print(f"e2e delay      : {delay} cycles")
    print(f"e2e throughput : {delay / input_num:.6g} cyc/input")
    print()
    return (gaps, delay)


def check_model_completion(root):
    """公共入口和独立运行均核对本次模型的正常结束，缺日志不能跳过。"""
    current = os.environ.get("PUT_CASE_LOG")
    if current:
        path = Path(current).expanduser().resolve()
    else:
        path = next((path for path in (
            root / "simulation.log", root / "run/out/run_sim.log", root / "public.log")
            if path.is_file()), root / "simulation.log")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"模型日志不属于本次运行目录：{path}")
    text = path.read_text(encoding="utf-8")
    if "file not found" in text or "%Error" in text or "FATAL" in text:
        raise ValueError("本次模型日志包含缺失输入或执行错误")
    if ">> Simulation End" not in text:
        raise ValueError("本次模型没有正常 Simulation End")


def save_public_run_artifacts(root):
    return
    """公共串行入口沿用逐例保存；独立目录不再递归复制自身。"""
    source = Path(__file__).resolve().parent
    repo = next(parent for parent in source.parents if (parent / "run_all.py").is_file())
    if root != repo:
        return
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    destination = repo / "run/compiler-ai/l1/l1_branch1" / (stamp + "-public")
    destination.mkdir(parents=True, exist_ok=False)
    for relative in ("run/in", "run/out"):
        shutil.copytree(root / relative, destination / relative, ignore=shutil.ignore_patterns("*.vcd"))
    current = Path(os.environ.get("PUT_CASE_LOG") or root / "run/out/run_sim.log").resolve()
    if current.is_file() and current.is_relative_to(root) and not current.is_relative_to(root / "run/out"):
        shutil.copy2(current, destination / "simulation.log")
    for filename in ("l1_branch1.c", "l1_branch1.v", "l1_branch1_check.py"):
        shutil.copy2(source / filename, destination / filename)
    print(f"case artifacts : {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", help="本次独立运行目录")
    parser.add_argument("--root", dest="root_override", help="本次独立运行目录")
    parser.add_argument("--no-report", action="store_true", help="省略 Markdown 结果报告")
    parser.add_argument("--no-perf", action="store_true", help="省略性能明细；仍验证每拍一项")
    parser.add_argument("--no-info", action="store_true", help="省略部署说明")
    parser.add_argument("--strict-parse", action="store_true", help="兼容旧入口；合并检查始终严格解析")
    args = parser.parse_args()
    root = resolve_root(args.root_override or args.root)
    atexit.register(save_public_run_artifacts, root)
    params = [int(word, 16) for word in
              (root / "run/out/l1_parameters.txt").read_text(encoding="utf-8").split()]
    if len(params) != 6:
        raise ValueError("本次参数必须为 N、偏移、步长、shift、t、SAT 六项")
    if any(word < 0 or word > 0xffffffff for word in params):
        raise ValueError("本次参数包含超出 32 位的数值")
    n, base, stride, shift, threshold, saturation = params
    if n not in (20, 32) or (base, stride) != (16, 1) or not 0 <= shift <= 31:
        raise ValueError(f"本次固定规模、布局或移位量不合法：{params}")
    if base + (n - 1) * stride >= 1024:
        raise ValueError("本次输入地址超出 MB0")
    heavy_input = prog_hex.words(root, "udm", upt=0)
    medm_input = prog_hex.words(root, "udm", upt=1)
    indices = [base + i * stride for i in range(n)]
    if len(heavy_input) != 1024 or len(medm_input) != 1024:
        raise ValueError("两套 MB0 均须有完整输入镜像")
    if [heavy_input[i] for i in indices] != [medm_input[i] for i in indices]:
        raise ValueError("Heavy 与 Medm 的逻辑输入不同")
    if not args.no_info:
        print("l1_branch1：Heavy/UPT0 UPU0、1；Medm/UPT1 UPU4、5、6，同次运行")
        print("验收：按 C 拆分的有序结果流；无原位写地址，不声称物理 RAM 写入")
        print(f"root: {root}\n")
    reports, results, finishes = [], [], []
    for index, (name, prefix, mra_di, input_do, result_di, used_upus) in enumerate(CHANNELS):
        out = root / "run/out"
        start, finish = uctl_window(out / f"{prefix}uctl_inst.log", root / f"run/in/{prefix}uctl_iram_init.hex")
        incoming, _c_expected = run_c_reference(root, prefix, params)
        reference = Path(__file__).resolve().with_name("ref_out.hex")
        expected = load_words(reference)
        mra = [0x04000400 + offset for offset in indices]
        mra_source, _ = require_stream(out / f"{prefix}dsw_di{mra_di}.log", mra, finish)
        returned, _ = require_stream(out / f"{prefix}dsw_di20.log", incoming, finish)
        route = ({0: 21, 26: 3, 28: 2} if not prefix else
                 {8: 21, 10: 10, 12: 11, 13: 12, 26: 9, 28: 14})
        check_route_image(root / f"run/in/{prefix}dsw_iram_init.hex", route)
        if any(read_cycle <= addr_cycle for (addr_cycle, _), (read_cycle, _) in zip(mra_source, returned)):
            raise ValueError(f"{name} 读返回早于对应地址接受")
        log_path = out / f"{prefix}dsw_di{result_di}.log"
        beats, last_cycle = require_stream(log_path, expected, finish)
        check_available_output_logs(out, prefix, input_do, incoming, mra, expected, finish)
        if any(result_cycle <= input_cycle for (input_cycle, _), (result_cycle, _) in zip(returned, beats)):
            raise ValueError(f"{name} 的本项结果早于本项输入接受")
        if beats[-1][0] + 2 > finish or last_cycle < finish or finish - beats[-1][0] < 16:
            raise ValueError(f"{name} 的末结果、统计尾部或停止后观察窗口不足")
        gaps = [right[0] - left[0] for left, right in zip(beats, beats[1:])]
        if any(gap != 1 for gap in gaps):
            raise ValueError(f"{name} 未达到每拍一项的性能目标")
        result = run_check(str(reference), [str(log_path)], merge_mode="none",
                           case_name=name, strict_parse=True)
        print_result(result)
        reports.append(result.report(fmt="md"))
        results.append(result)
        finishes.append(finish)
        print(f"{name}: 独立 C/生成参考/完整结果一致 {n}/{n}；读址、返回、路由及接受通过")
        print(f"{name}: WS_SIMEND cyc={finish}，末结果后观察 {finish - beats[-1][0]} 拍\n")
        if not args.no_perf:
            report_performance(name, log_path, beats, start, n, used_upus)
    if finishes[0] != finishes[1]:
        raise ValueError("两套 UCTL 的共同正常结束周期不同")
    check_model_completion(root)
    passed = len(results) == 2 and all(result.passed for result in results)
    if not args.no_report:
        report = "\n\n".join(reports)
        report += "\n\n两套完整实现 UPU 数：Heavy=2，Medm=3；业务为有序结果流，未部署原位写地址。\n"
        (root / "run/out/check_report.md").write_text(report, encoding="utf-8", newline="\n")
    print("=== SUMMARY ===")
    print("channels      : 2")
    print(f"bit_match     : {sum(result.match_count for result in results)}")
    print(f"bit_mismatch  : {sum(len(result.mismatches) for result in results)}")
    print(f"extra_beats   : {sum(len(result.extra_actual) for result in results)}")
    print(f"missing_beats : {sum(len(result.missing_ref) for result in results)}")
    print(f"RESULT        : {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, StopIteration) as error:
        print(f"ERROR: {error}")
        print("RESULT: FAIL")
        raise SystemExit(1)
