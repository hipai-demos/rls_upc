#!/usr/bin/env python3
"""Checker helpers: stub gate + exact C match (no fill trim).

Release copy for rls_upc. Runtime does not import the sibling swd tree.
A missing .v is not a stub: this package ships frozen hex, not swd sources.


Revision:
    r0p2 (2026/11/30, Codex): 公共性能段支持输出用例声明的 dtype。
    r0p1 (2026/11/25, ym): 新增 ALU / per-alu II 统一统计与格式化接口
        （1 Heavy=1 ALU, 1 Medm=2 ALU, TPU 单独标），并在未显式传入 used_upus 时
        通过 run/out 指令日志或 run/in IRAM hex 自动探测活跃核以兼容旧用例；
        后续可按需将核数探测逻辑拆至独立辅助模块。
"""
from __future__ import annotations

import re
from pathlib import Path

from release_bitmatch import load_commits

STUB_HEAD = re.compile(
    r"origin:\s*app/l1/1_simple|Remount:|remount stub|FAIL remount|"
    r"\bremounted\b|\bSTUB\b\s*\(|Not real FIR|"
    r"precomputed loop_y|streams loop_y|y\s*=\s*x\s*\+\s*0|prefilled golden|"
    r"emit \d+-word golden|Not full|substitute",
    re.I,
)
STUB_BODY = re.compile(
    r"function\s+\[31:0\]\s+loop_y|origin:\s*app/l1/1_simple",
    re.I,
)
REAL_HEAD = re.compile(
    r"REAL on-chip|NOT l1_simple remount|NOT MB golden|NOT y=x",
    re.I,
)


def is_stub_asm(vpath: Path) -> bool:
    if not vpath.is_file():
        print(f"release: no .v in this package, skip stub gate ({vpath})")
        return False
    text = vpath.read_text(encoding="utf-8", errors="replace")
    head = text[:3000]
    if REAL_HEAD.search(head):
        return False
    if STUB_HEAD.search(head):
        return True
    return bool(STUB_BODY.search(text))


def read_text_clean(path: Path) -> str:
    """Read log/hex text; drop NULs and other non-text that break int() parsers."""
    raw = path.read_bytes().replace(b"\x00", b"")
    return raw.decode("utf-8", errors="ignore")


def _is_int_tok(tok: str) -> bool:
    if not tok:
        return False
    if tok.lower().startswith("0x"):
        body = tok[2:]
        return bool(body) and all(c in "0123456789abcdefABCDEF" for c in body)
    return tok.isdigit()


def load_dsw_vld(path: Path) -> list[tuple[int, int]]:
    return load_commits(path)


def compare_exact(
    name: str,
    expect: list[int],
    log_path: Path,
    max_mismatch_print: int = 8,
    *,
    allow_wait: bool = False,
) -> dict:
    """Every vld=1 beat vs expect; no trim / align window."""
    raw = load_commits(log_path, allow_wait=allow_wait)
    got_data = [d for _, d in raw]
    got_cyc = [c for c, _ in raw]
    n_ref, n_got = len(expect), len(got_data)
    n_cmp = min(n_ref, n_got)
    match = mismatch = 0
    detail: list[str] = []
    for i in range(n_cmp):
        exp = expect[i] & 0xFFFFFFFF
        act = got_data[i]
        if exp != act:
            mismatch += 1
            if len(detail) < max_mismatch_print:
                detail.append(f"  [{i}] cyc={got_cyc[i]} exp=0x{exp:08x} got=0x{act:08x}")
        else:
            match += 1
    extra = max(0, n_got - n_ref)
    missing = max(0, n_ref - n_got)
    print(f"=== {name} ===")
    print(f"expect C : {expect} ({n_ref} words)")
    print(f"log      : {log_path} ({n_got} vld=1 beats)")
    print(f"bit_match    : {match}")
    print(f"bit_mismatch : {mismatch}")
    if extra:
        print(f"extra_beats  : {extra}")
    if missing:
        print(f"missing_beats: {missing}")
    for line in detail:
        print(line)
    ok = n_ref > 0 and mismatch == 0 and extra == 0 and missing == 0
    print(f"subcheck: {'PASS' if ok else 'FAIL'}")
    print()
    return {
        "match": match,
        "mismatch": mismatch,
        "extra": extra,
        "missing": missing,
        "pass": ok,
    }


def fail_stub(case: str, vpath: Path) -> int:
    print("=================================== ")
    print(f"{case} A-grade check")
    print(f"v: {vpath}")
    print("RESULT: FAIL (A-grade: .v is stub/remount/golden-stream; not C-complete on-chip)")
    print("=================================== ")
    return 1


def fail_no_expect(case: str) -> int:
    print("=================================== ")
    print(f"{case} A-grade check")
    print("RESULT: FAIL (A-grade: no C expect registered for this case)")
    print("=================================== ")
    return 1


# ----- PERFORMANCE (regression parses === PERFORMANCE ...) -----
# Contract (aligned with ah02 / l0_tpu):
#   net throughput = mean gap between successive scored vld=1 result cycles
#   e2e end        = last_result_cyc + 2
#   e2e delay      = e2e_end - uctl_start_cyc
#   e2e throughput = e2e_delay / input_num
# PC-trace cases (l0_cnt / l0_stat): scored events = completion PC first-hit cycles.


def load_uctl_first_inst_cyc(path: Path, default: int = 0) -> int:
    if not path.is_file():
        return default
    for line in read_text_clean(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2 or not _is_int_tok(parts[0]):
            continue
        try:
            return int(parts[0], 0)
        except ValueError:
            continue
    return default


def resolve_result_log(base: Path, preferred: str = "run/out/dsw_di1.log") -> Path | None:
    """Pick a usable result stream log; prefer di1 then do28."""
    cand = [
        preferred,
        "run/out/dsw_di1.log",
        "run/out/dsw_do28.log",
        "run/out/dsw_di0.log",
        "run/out/dsw_di9.log",
        "run/out/dsw_di20.log",
        "run/out/dsw_do49.log",
    ]
    seen: set[str] = set()
    for rel in cand:
        if rel in seen:
            continue
        seen.add(rel)
        p = base / rel if not Path(rel).is_absolute() else Path(rel)
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


# ----- ALU / COMPUTE UNIT ACCOUNTING -----
# Hardware convention (aligned with app/ai/arch_ppa_report.md):
#   1 Heavy core (UPU0..3) = 1 ALU
#   1 Medm  core (UPU4..7) = 2 ALU
#   TPU is counted separately (not folded into ALU count).

_MEDM_NOP_FUNCS = {0x3A, 0x3F}  # ALU_DEFALT={3'h7,3'h2}, ALU2NOP={3'h7,3'h7}
_HEVY_IDLE_DP_OPR = {
    # dpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5)
    0x80000DB600180006C00,
    # dpi_opr(0..0)
    0x8000000000000000000,
}


def alu_count_from_cores(n_heavy: int, n_medm: int) -> int:
    return int(n_heavy) + 2 * int(n_medm)


def count_cores_from_used_upus(used_upus) -> tuple[int, int]:
    """Count unique (Heavy, Medm) cores from iterable of (upt, core_id) or core_id."""
    unique = set(used_upus)
    n_heavy = 0
    n_medm = 0
    for item in unique:
        core_id = item[1] if isinstance(item, (tuple, list)) else int(item)
        if 0 <= core_id < 4:
            n_heavy += 1
        elif 4 <= core_id < 8:
            n_medm += 1
    return n_heavy, n_medm


def format_alu_count(n_heavy: int, n_medm: int, n_tpu: int = 0) -> str:
    alu = alu_count_from_cores(n_heavy, n_medm)
    upu = int(n_heavy) + int(n_medm)
    detail = f"{int(n_heavy)} Heavy + {int(n_medm)} Medm; {upu} UPU cores"
    if n_tpu:
        detail += f"; {int(n_tpu)} TPU"
    return f"{alu} ({detail})"


def format_per_alu_ii(
    net_throughput: float | None,
    alu_count: int | None,
    unit: str = "cyc/result",
) -> str:
    if net_throughput is None or not alu_count or alu_count <= 0:
        return "N/A"
    return f"{net_throughput * alu_count:.4g} alu*{unit}"


def _is_heavy_dp_active_word(word: int) -> bool:
    if word == 0 or word in _HEVY_IDLE_DP_OPR:
        return False
    if (word >> 75) == 0:
        # dpi_reg with non-zero bitmap/value
        return True
    # dpi_opr: check tx1/tx0/cpo/mra/mwd/mwa or g4..g1 ctl
    if (word >> 57) & 0x3FFFF:
        return True
    if ((word >> 42) & 0x7) or ((word >> 33) & 0x7) or ((word >> 24) & 0x7) or ((word >> 15) & 0x7) or ((word >> 6) & 0x7):
        return True
    # g0_ctl == 0 is ADD; idle keeps r0_sel=5 and r1_sel=5 (or 0,0)
    r0_sel = (word >> 3) & 0x7
    r1_sel = word & 0x7
    if (r0_sel, r1_sel) not in ((5, 5), (0, 0)):
        return True
    return False


def _is_medm_active_word(word: int) -> bool:
    if word == 0:
        return False
    if (word >> 63) == 0:
        # REG mode: wd_dst_sel = [36:32]; 0x03 is WD_STMSK (used in idle wait stubs)
        wd_dst = (word >> 32) & 0x1F
        return wd_dst != 0x03
    # OPR mode: alu1_func=[47:42], alu0_func=[41:36]
    alu1 = (word >> 42) & 0x3F
    alu0 = (word >> 36) & 0x3F
    return (alu1 not in _MEDM_NOP_FUNCS) or (alu0 not in _MEDM_NOP_FUNCS)


def _read_hex_words_safe(path: Path) -> list[int]:
    if not path.is_file():
        return []
    out: list[int] = []
    for tok in read_text_clean(path).split():
        if tok.startswith("#"):
            continue
        try:
            out.append(int(tok, 16))
        except ValueError:
            continue
    return out


def _is_heavy_core_active(base: Path, prefix: str, core: int) -> bool:
    inst_log = base / "run" / "out" / f"{prefix}upu{core}_inst.log"
    if inst_log.is_file() and inst_log.stat().st_size > 0:
        cp_pcs: set[int] = set()
        for line in read_text_clean(inst_log).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            try:
                cp_pc = int(parts[1])
                cp_word = int(parts[2], 16)
                dp_word = int(parts[4], 16)
            except ValueError:
                continue
            if _is_heavy_dp_active_word(dp_word):
                return True
            if cp_word != 0:
                cp_pcs.add(cp_pc)
                if len(cp_pcs) > 6:
                    return True
        return False
    dp_words = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu{core}_dp_iram_init.hex")
    if any(_is_heavy_dp_active_word(w) for w in dp_words):
        return True
    cp_words = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu{core}_cp_iram_init.hex")
    distinct_nz = {w for w in cp_words if w != 0}
    return len(distinct_nz) > 6


def _is_medm_core_active(base: Path, prefix: str, core: int) -> bool:
    inst_log = base / "run" / "out" / f"{prefix}upu{core}_inst.log"
    if inst_log.is_file() and inst_log.stat().st_size > 0:
        pcs: set[int] = set()
        for line in read_text_clean(inst_log).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            try:
                pc = int(parts[1])
                word = int(parts[2], 16)
            except ValueError:
                continue
            if word == 0:
                continue
            if _is_medm_active_word(word):
                return True
            pcs.add(pc)
            if len(pcs) > 3:
                return True
        return False
    words = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu{core}_cp_iram_init.hex")
    if any(_is_medm_active_word(w) for w in words):
        return True
    distinct_nz = {w for w in words if w != 0}
    return len(distinct_nz) > 3


def _is_tpu_active(base: Path, prefix: str) -> bool:
    inst_log = base / "run" / "out" / f"{prefix}tpu_inst.log"
    if inst_log.is_file() and inst_log.stat().st_size > 0:
        pcs: set[int] = set()
        for line in read_text_clean(inst_log).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            try:
                pc = int(parts[1])
                word = int(parts[2], 16)
            except ValueError:
                continue
            if word == 0:
                continue
            if _is_medm_active_word(word):
                return True
            pcs.add(pc)
            if len(pcs) > 3:
                return True
        return False
    words = _read_hex_words_safe(base / "run" / "in" / f"{prefix}tpu_iram_init.hex")
    return any(_is_medm_active_word(w) for w in words)


def _is_l1_simple_medm_skeleton(base: Path, prefix: str) -> bool:
    """Detect untouched legacy l1_simple boot-skeleton on upu4/upu5 (not scored on di1)."""
    u4 = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu4_cp_iram_init.hex")
    u5 = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu5_cp_iram_init.hex")
    if len(u4) < 16 or len(u5) < 16:
        return False
    # upu5 writes WD_OSEL (0x0d) = 0x0000ce65 (OSEL_BOOT_MWA) and loops ~18-21 insts
    u5_has_boot_osel = any(
        (w >> 63) == 0 and ((w >> 32) & 0x1F) == 0x0D and (w & 0xFFFF) == 0xCE65
        for w in u5[:12]
    )
    u4_nz = sum(1 for w in u4 if w != 0)
    u5_nz = sum(1 for w in u5 if w != 0)
    return u5_has_boot_osel and 14 <= u4_nz <= 18 and 16 <= u5_nz <= 23


def _is_l1_simple_upu1_mwa_skeleton(base: Path, prefix: str) -> bool:
    """Detect legacy 4-word upu1 MWA boot skeleton when upu0 runs standalone without UDM MRA."""
    u1_dp = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu1_dp_iram_init.hex")
    u1_nz = [w for w in u1_dp if w != 0]
    if len(u1_nz) != 4:
        return False
    # Check upu0 DP does not read RX0/RX1 (rx0_sel=6, rx1_sel=7 in r*_sel) or emit MRA on tx0
    u0_dp = _read_hex_words_safe(base / "run" / "in" / f"{prefix}upu0_dp_iram_init.hex")
    u0_uses_tx0 = any(
        (w >> 75) == 1 and ((w >> 69) & 0x7) != 0
        for w in u0_dp
    )
    return not u0_uses_tx0


def infer_upt_prefix(log_path: Path | str | None) -> str:
    if not log_path:
        return ""
    name = Path(log_path).name
    m = re.match(r"^(upt[1-3]_)", name)
    return m.group(1) if m else ""


def detect_used_compute_units(
    base: Path | None,
    prefix: str = "",
    *,
    log_path: Path | str | None = None,
    cores: tuple[int, ...] | None = None,
) -> dict:
    """Detect active Heavy/Medm/TPU units from run/out inst logs (fallback run/in IRAM)."""
    if base is None:
        return {
            "n_heavy": 0,
            "n_medm": 0,
            "n_tpu": 0,
            "upu_count": 0,
            "alu_count": 0,
            "heavy_cores": [],
            "medm_cores": [],
        }
    check_cores = cores if cores is not None else tuple(range(8))
    heavy_cores = [c for c in check_cores if 0 <= c < 4 and _is_heavy_core_active(base, prefix, c)]
    medm_cores = [c for c in check_cores if 4 <= c < 8 and _is_medm_core_active(base, prefix, c)]
    n_tpu = 1 if (cores is None and _is_tpu_active(base, prefix)) else 0

    # Filter out legacy untouched l1_simple boot-skeleton cores when scoring di1 / do28 Heavy stream
    if log_path is not None and cores is None:
        lname = Path(log_path).name
        if lname in (f"{prefix}dsw_di1.log", f"{prefix}dsw_do28.log"):
            if set(medm_cores) == {4, 5} and _is_l1_simple_medm_skeleton(base, prefix):
                medm_cores = []
                if set(heavy_cores) == {0, 1} and _is_l1_simple_upu1_mwa_skeleton(base, prefix):
                    heavy_cores = [0]

    n_heavy = len(heavy_cores)
    n_medm = len(medm_cores)
    return {
        "n_heavy": n_heavy,
        "n_medm": n_medm,
        "n_tpu": n_tpu,
        "upu_count": n_heavy + n_medm,
        "alu_count": alu_count_from_cores(n_heavy, n_medm),
        "heavy_cores": heavy_cores,
        "medm_cores": medm_cores,
    }


def compute_performance_from_cycs(
    name: str,
    cycs: list[int],
    input_num: int,
    uctl_start_cyc: int,
    log_label: str = "",
    *,
    alu_info: dict | None = None,
    net_denom: int | None = None,
    net_unit: str = "result",
    e2e_unit: str = "input",
) -> dict:
    n_out = len(cycs)
    net_throughput = None
    if n_out >= 2:
        if net_denom is not None and net_denom > 0:
            net_throughput = (cycs[-1] - cycs[0]) / net_denom
        else:
            gaps = [cycs[i + 1] - cycs[i] for i in range(n_out - 1)]
            net_throughput = sum(gaps) / len(gaps)
    if n_out >= 1 and input_num > 0:
        last_out_cyc = cycs[-1]
        e2e_end_cyc = last_out_cyc + 2
        e2e_delay = e2e_end_cyc - uctl_start_cyc
        e2e_throughput = e2e_delay / input_num
    else:
        last_out_cyc = None
        e2e_end_cyc = None
        e2e_delay = None
        e2e_throughput = None
    row = {
        "name": name,
        "log": log_label,
        "input_num": input_num,
        "n_out": n_out,
        "first_out_cyc": cycs[0] if cycs else None,
        "last_out_cyc": last_out_cyc,
        "net_throughput": net_throughput,
        "net_unit": net_unit,
        "uctl_start_cyc": uctl_start_cyc,
        "e2e_end_cyc": e2e_end_cyc,
        "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_throughput,
        "e2e_unit": e2e_unit,
    }
    if alu_info is not None:
        row["n_heavy"] = alu_info.get("n_heavy", 0)
        row["n_medm"] = alu_info.get("n_medm", 0)
        row["n_tpu"] = alu_info.get("n_tpu", 0)
        row["upu_count"] = alu_info.get("upu_count", row["n_heavy"] + row["n_medm"])
        row["alu_count"] = alu_info.get("alu_count", alu_count_from_cores(row["n_heavy"], row["n_medm"]))
        row["per_alu_ii"] = (
            net_throughput * row["alu_count"]
            if (net_throughput is not None and row["alu_count"] > 0)
            else None
        )
    return row


def print_performance(
    row: dict,
    *,
    core: str | None = None,
    dtype: str | None = None,
) -> None:
    """Emit block parseable by run_regression.parse_performance."""
    title = row.get("name") or ""
    print(f"=== PERFORMANCE ({title}) ===" if title else "=== PERFORMANCE ===")
    if core is not None:
        print(f"core           : {core}")
    if dtype is not None:
        print(f"dtype          : {dtype}")
    if "alu_count" in row:
        print(
            f"alu count      : {format_alu_count(row.get('n_heavy', 0), row.get('n_medm', 0), row.get('n_tpu', 0))}"
        )
    log = row.get("log") or ""
    if log:
        print(f"log            : {log} ({row.get('n_out', 0)} events)")
    else:
        print(f"events         : {row.get('n_out', 0)}")
    print(f"input num      : {row.get('input_num', 'N/A')}")
    nt = row.get("net_throughput")
    net_unit = row.get("net_unit") or "result"
    e2e_unit = row.get("e2e_unit") or "input"
    if nt is None:
        print("net throughput : N/A")
    else:
        print(f"net throughput : {nt:.4g} cyc/{net_unit}")
    if "alu_count" in row:
        print(f"per-alu ii     : {format_per_alu_ii(nt, row.get('alu_count'), f'cyc/{net_unit}')}")
    print(f"e2e start      : cyc={row.get('uctl_start_cyc', 0)}")
    if row.get("e2e_end_cyc") is None:
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        print(
            f"e2e end        : cyc={row['e2e_end_cyc']} "
            f"(last={row['last_out_cyc']} + 2)"
        )
        print(f"e2e delay      : {row['e2e_delay']} cycles")
        print(f"e2e throughput : {row['e2e_throughput']:.4g} cyc/{e2e_unit}")
    print()


def _resolve_alu_info(
    base: Path | None,
    log_path: Path | str | None,
    used_upus=None,
    alu_info: dict | None = None,
    cores: tuple[int, ...] | None = None,
    n_tpu: int = 0,
) -> dict | None:
    if alu_info is not None:
        return alu_info
    if used_upus is not None:
        nh, nm = count_cores_from_used_upus(used_upus)
        return {
            "n_heavy": nh,
            "n_medm": nm,
            "n_tpu": n_tpu,
            "upu_count": nh + nm,
            "alu_count": alu_count_from_cores(nh, nm),
        }
    eff_base = base
    if eff_base is None and log_path is not None:
        p = Path(log_path).resolve()
        if p.parent.name == "out" and p.parent.parent.name == "run":
            eff_base = p.parent.parent.parent
    if eff_base is None:
        return None
    prefix = infer_upt_prefix(log_path)
    return detect_used_compute_units(eff_base, prefix, log_path=log_path, cores=cores)


def report_dsw_performance(
    name: str,
    log_path: Path,
    input_num: int,
    base: Path | None = None,
    uctl_log: str | Path = "run/out/uctl_inst.log",
    max_beats: int | None = None,
    *,
    used_upus=None,
    alu_info: dict | None = None,
    cores: tuple[int, ...] | None = None,
    n_tpu: int = 0,
    core: str | None = None,
    dtype: str | None = None,
    net_denom: int | None = None,
    net_unit: str = "result",
    e2e_unit: str = "input",
) -> dict:
    """Standard dsw vld=1 stream performance; always prints a PERFORMANCE block."""
    uctl_path = Path(uctl_log)
    if base is not None and not uctl_path.is_absolute():
        uctl_path = base / uctl_path
    uctl_start = load_uctl_first_inst_cyc(uctl_path, default=0)
    resolved_alu = _resolve_alu_info(base, log_path, used_upus, alu_info, cores, n_tpu)
    try:
        raw = load_dsw_vld(log_path)
    except FileNotFoundError:
        row = compute_performance_from_cycs(
            name, [], input_num, uctl_start, str(log_path),
            alu_info=resolved_alu, net_denom=net_denom, net_unit=net_unit, e2e_unit=e2e_unit,
        )
        print_performance(row, core=core, dtype=dtype)
        return row
    cycs = [c for c, d in raw if d >= 0]
    if max_beats is not None:
        cycs = cycs[:max_beats]
    # If input_num unset/0, fall back to scored beat count.
    n_in = input_num if input_num and input_num > 0 else max(len(cycs), 1)
    row = compute_performance_from_cycs(
        name, cycs, n_in, uctl_start, str(log_path),
        alu_info=resolved_alu, net_denom=net_denom, net_unit=net_unit, e2e_unit=e2e_unit,
    )
    print_performance(row, core=core, dtype=dtype)
    return row


def first_pc_hit_cyc(rows: list[tuple[int, int]], pc: int) -> int | None:
    for cyc, p in rows:
        if p == pc:
            return cyc
    return None


def report_pc_performance(
    name: str,
    event_cycs: list[int],
    input_num: int,
    base: Path | None = None,
    uctl_log: str | Path = "run/out/uctl_inst.log",
    log_label: str = "pc-events",
    *,
    used_upus=None,
    alu_info: dict | None = None,
    cores: tuple[int, ...] | None = None,
    n_tpu: int = 0,
    core: str | None = None,
    dtype: str | None = None,
    net_denom: int | None = None,
    net_unit: str = "result",
    e2e_unit: str = "input",
) -> dict:
    """PC-trace completion events -> same PERFORMANCE contract as dsw streams."""
    uctl_path = Path(uctl_log)
    if base is not None and not uctl_path.is_absolute():
        uctl_path = base / uctl_path
    uctl_start = load_uctl_first_inst_cyc(uctl_path, default=0)
    resolved_alu = _resolve_alu_info(base, None, used_upus, alu_info, cores, n_tpu)
    cycs = sorted(c for c in event_cycs if c is not None)
    n_in = input_num if input_num and input_num > 0 else max(len(cycs), 1)
    row = compute_performance_from_cycs(
        name, cycs, n_in, uctl_start, log_label,
        alu_info=resolved_alu, net_denom=net_denom, net_unit=net_unit, e2e_unit=e2e_unit,
    )
    print_performance(row, core=core, dtype=dtype)
    return row


def report_medm_di9_performance(
    log_path: Path | str,
    input_num: int,
    base: Path | None = None,
    name: str = "medm dsw_di9 / PRMT",
    *,
    used_upus=None,
    alu_info: dict | None = None,
    core: str | None = None,
    dtype: str | None = None,
    net_denom: int | None = None,
    net_unit: str = "result",
    e2e_unit: str = "input",
) -> dict:
    """PERFORMANCE block for parallel medm path (TB mon_di di9)."""
    lp = Path(log_path)
    return report_dsw_performance(
        name,
        lp,
        input_num=input_num,
        base=base,
        max_beats=input_num if input_num > 0 else None,
        used_upus=used_upus,
        alu_info=alu_info,
        core=core,
        dtype=dtype,
        net_denom=net_denom,
        net_unit=net_unit,
        e2e_unit=e2e_unit,
        cores=(4, 5, 6, 7) if (used_upus is None and alu_info is None) else None,
    )
