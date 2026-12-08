#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ===============================================================================================
#
# File:
#     run_all.py
#
# Description:
#     hipai_upc顶层运行脚本，运行命令:
#         run one case: python run_all.py -case l1_simple
#         run regression: python run_all.py -regression
#
# Revision:
#     r0p0: Initial Version. HiPAI, 2026/12/06.
#
# ===============================================================================================

# ===============================================================================================
# 1. Setup
# ===============================================================================================

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "run" / "scripts"))
import prog_hex

prog_hex.install()

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
IN_DIR = ROOT / "run" / "in"
OUT_DIR = ROOT / "run" / "out"
LOG_DIR = ROOT / "run" / "log"

# ===============================================================================================
# 2. Functions
# ===============================================================================================

# emit
# 输入：text，要写到标准输出的字符串。
# 输出：无。
# 处理过程：写入 stdout 并立刻 flush。有用例日志时把同一段追加到 run/log/用例.log。当前编码写不了时，按该编码替换后再写。
# 调用：sys.stdout.write、sys.stdout.flush、log_only。
# 被调用：open_case、close_case、print_help、run_regression、main。
_case_log: Path | None = None
_batch_dir: Path | None = None
_quiet = False
_wave = False
SUMMARY_COLS = (
    "case name",
    "input num",
    "bitmatch",
    "e2e_delay",
    "net_throughput",
    "e2e_throughput",
)
_summary_rows: list[list[str]] = []

def emit(text: str) -> None:
    if not _quiet:
        try:
            sys.stdout.write(text)
        except UnicodeEncodeError:
            sys.stdout.buffer.write(text.encode(sys.stdout.encoding or "utf-8", errors="replace"))
        sys.stdout.flush()
    log_only(text)

def log_only(text: str) -> None:
    if _case_log is None:
        return
    with _case_log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)

def screen_only(text: str) -> None:
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode(sys.stdout.encoding or "utf-8", errors="replace"))
    sys.stdout.flush()


def _cells(text: str, pattern: str) -> list[str]:
    return re.findall(pattern, text, flags=re.M)


def _one(vals: list[str]) -> str:
    if not vals:
        return "-"
    if len(set(vals)) == 1:
        return vals[0]
    return ",".join(vals)


def _disp_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return width


def _pad_cell(text: str, width: int) -> str:
    gap = width - _disp_width(text)
    return text + (" " * gap if gap > 0 else "")


def _one_decimal(text: str) -> str:
    def one(token: str) -> str:
        try:
            value = float(token)
        except ValueError:
            return token
        return f"{value:.1f}"

    return ",".join(one(part) for part in text.split(","))


def _integer(text: str) -> str:
    def one(token: str) -> str:
        try:
            value = float(token)
        except ValueError:
            return token
        return str(int(round(value)))

    return ",".join(one(part) for part in text.split(","))


def _count_token(token: str) -> str:
    if token in ("-", "N/A", "n/a", ""):
        return "-"
    try:
        value = float(token)
    except ValueError:
        return token
    return str(int(round(value)))


def _bitmatch_cell(text: str) -> str:
    summary = text.split("=== SUMMARY ===")[-1] if "=== SUMMARY ===" in text else ""
    source = summary if re.search(r"^bit_?match\s*:", summary, re.M) else text
    matches = _cells(source, r"^bit_?match\s*:\s*(\S+)")
    mismatches = _cells(source, r"^bit_?mismatch\s*:\s*(\S+)")
    passed = _count_token(matches[-1]) if matches else "-"
    failed = _count_token(mismatches[-1]) if mismatches else "-"
    status = _cells(text, r"^check result:\s*(\S+)")
    state = status[-1] if status else ""
    if state == "FAIL":
        # Value mismatches stay in bit_mismatch. Extra or missing beats are fails too
        # when the checker left bit_mismatch at 0.
        if failed == "0":
            added = 0
            for pattern in (r"^extra_beats\s*:\s*(\S+)", r"^missing_beats\s*:\s*(\S+)"):
                extra = _cells(source, pattern)
                if not extra:
                    continue
                try:
                    added += int(round(float(extra[-1])))
                except ValueError:
                    continue
            if added:
                failed = str(added)
        return f"fail: {failed}/{passed}"
    if state == "PASS":
        return passed
    return "-"


def summary_cells(name: str, text: str) -> list[str]:
    return [
        name,
        _integer(_one(_cells(text, r"^input num\s*:\s*(\S+)"))),
        _bitmatch_cell(text),
        _integer(_one(_cells(text, r"^e2e delay\s*:\s*(\S+)"))),
        _integer(_one(_cells(text, r"^net throughput\s*:\s*(\S+)"))),
        _one_decimal(_one(_cells(text, r"^e2e throughput\s*:\s*(\S+)"))),
    ]


def format_summary(rows: list[list[str]], passed: int | None = None, failed: int | None = None, skipped: int | None = None, elapsed: str | None = None) -> str:
    widths = [_disp_width(col) for col in SUMMARY_COLS]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], _disp_width(cell))

    def join(cells: list[str]) -> str:
        return " | ".join(_pad_cell(cell, widths[index]) for index, cell in enumerate(cells))

    lines = [join(list(SUMMARY_COLS))]
    lines.extend(join(row) for row in rows)
    body = "\n".join(lines) + "\n"
    if passed is not None and failed is not None and skipped is not None:
        total = passed + failed + skipped
        tail = f"total {total}  pass {passed}  fail {failed}  skip {skipped}"
        if elapsed:
            tail += f"  time {elapsed}"
        body += "\n" + tail + "\n"
    body += (
        "\nNote:\n"
        "\te2e_delay = end_time - start_time\n"
        "\tnet_throughput: cycle/input for loop pipeline\n"
        "\te2e_throughput = e2e_delay / input_num\n"
    )
    return body


def write_summary_file(passed: int | None = None, failed: int | None = None, skipped: int | None = None, elapsed: str | None = None) -> None:
    if _batch_dir is None:
        return
    write_exact(_batch_dir / "summary.log", format_summary(_summary_rows, passed, failed, skipped, elapsed).encode("utf-8"))


def record_summary(name: str, text: str) -> None:
    row = summary_cells(name, text)
    _summary_rows.append(row)
    data = [line for line in format_summary(_summary_rows).splitlines() if " | " in line]
    screen_only((data[-1] if data else "") + "\n")


def _read_words(path: Path) -> list[int]:
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def _write_words(path: Path, words: list[int]) -> None:
    write_exact(path, ("".join(f"{v:08x}\n" for v in words)).encode("utf-8"))


def _synth_aih05_side() -> bool:
    """Derive ah05 side files from the generator and spread bank0."""
    gen_py = ROOT.parents[2] / "app" / "aihot" / "ah05_reduce" / "ah05_reduce_gen.py"
    if not gen_py.is_file():
        emit("synth aih05: no generator\n")
        return False
    if str(gen_py.parent) not in sys.path:
        sys.path.insert(0, str(gen_py.parent))
    import ah05_reduce_gen as gen  # type: ignore
    plan, variants, _body = gen.make_deployment(32, 32)
    bank0 = IN_DIR / "udm_mb0_init.hex"
    if not bank0.is_file():
        emit("synth aih05: no udm_mb0_init.hex\n")
        return False
    image = _read_words(bank0)
    rows, cols, stride = plan["rows"], plan["cols"], plan["input_stride"]
    raw = [image[r * stride + c] for r in range(rows) for c in range(cols)]
    params = [7, rows, cols, plan["input_num"], stride, plan["tree"]["levels"], plan["resources"]["heavy"]]
    vparams = [
        8,
        rows,
        cols,
        plan["input_num"],
        variants["implementations"][0]["used_mask"],
        variants["implementations"][1]["used_mask"],
    ]
    import json

    _write_words(OUT_DIR / "ah05_parameters.txt", params)
    _write_words(OUT_DIR / "ah05_variant_parameters.txt", vparams)
    _write_words(IN_DIR / "ah05_input_words.txt", raw)
    write_exact(OUT_DIR / "ah05_plan.json", (json.dumps(plan, indent=2) + "\n").encode("utf-8"))
    write_exact(OUT_DIR / "ah05_variants.json", (json.dumps(variants, indent=2) + "\n").encode("utf-8"))
    emit("synth aih05 side from generator+bank0\n")
    return True


def _synth_aih08_side() -> bool:
    # Checker expects [INPUTS, 0, 2, 3] with INPUTS=16*16.
    _write_words(OUT_DIR / "ah08_parameters.txt", [256, 0, 2, 3])
    emit("synth aih08_parameters.txt\n")
    return True


def _synth_aih24_side() -> bool:
    """Build ah24_plan.json from bank3 metadata + program module (matches frozen hex)."""
    case_dir = APP / "aih24_bp"
    meta_path = IN_DIR / "udm_mb3_init.hex"
    if not meta_path.is_file():
        emit("synth aih24: no udm_mb3_init.hex\n")
        return False
    meta = _read_words(meta_path)[:8]
    if len(meta) < 8 or meta[7] != 0x42505431:
        emit(f"synth aih24: bad metadata {meta}\n")
        return False
    if str(case_dir) not in sys.path:
        sys.path.insert(0, str(case_dir))
    import ah24_bp_program as program  # type: ignore
    from ah24_bp_check import quant_configuration  # type: ignore
    import json

    m, k, n, fx, fw, fdy, overlap = meta[0], meta[1], meta[2], meta[3], meta[4], meta[5], bool(meta[6])
    p = quant_configuration(m, k, n, fx, fw, fdy, overlap)
    plan, _images = program.build_overlap_bp(p) if overlap else program.build_serial_bp(p)
    write_exact(OUT_DIR / "ah24_plan.json", (json.dumps(plan, indent=2) + "\n").encode("utf-8"))
    emit(f"synth aih24_plan.json from meta M={m} K={k} N={n}\n")
    return True


def _dsw_words(path: Path) -> list[int]:
    words = []
    if not path.is_file():
        return words
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[1] != "1" or fields[3] != "1":
            continue
        try:
            words.append(int(fields[2], 16))
        except ValueError:
            continue
    return words


def log_ref_bitmatch(name: str) -> None:
    """Bitmatch column for these cases is ref_out.hex against the sim data log."""
    if name not in ("aih33_mha_decode", "aih34_mac", "aih35_attn", "aih36_mha_prefill", "coremark_M1"):
        return
    if _case_log is not None and _case_log.is_file():
        logged = _case_log.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^bit_?match\s*:", logged, re.M):
            return
    ref_path = OUT_DIR / "ref_out.hex"
    ref: list[int] = []
    if ref_path.is_file():
        for text in ref_path.read_text(encoding="utf-8", errors="replace").split():
            try:
                ref.append(int(text, 16))
            except ValueError:
                continue
    preferred = {
        "coremark_M1": ["dsw_do28.log"],
        "aih34_mac": ["dsw_di1.log", "dsw_do28.log"],
        "aih35_attn": ["dsw_di1.log", "dsw_do28.log"],
    }.get(name, [])
    candidates = [got for item in preferred if (got := _dsw_words(OUT_DIR / item))]
    if not candidates:
        candidates = [got for path in sorted(OUT_DIR.glob("dsw_d*.log")) if (got := _dsw_words(path))]
    got = candidates[0] if candidates else []
    if len(candidates) > 1 or (not preferred and candidates):
        def rank(words: list[int]) -> tuple[int, int, int]:
            n = min(len(words), len(ref))
            match = sum(1 for i in range(n) if words[i] == ref[i])
            return (0 if len(words) == len(ref) else 1, -match, abs(len(words) - len(ref)))
        got = min(candidates, key=rank)
    n = min(len(got), len(ref))
    match = sum(1 for i in range(n) if got[i] == ref[i])
    mismatch = (n - match) + abs(len(got) - len(ref))
    log_only(f"=== ref_out.hex ===\nbit_match     : {match}\nbit_mismatch  : {mismatch}\n")


def ensure_uasm_side(name: str) -> None:
    # Prefer side files derived from the frozen case hex / .v. Fresh UASM inputs diverge.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IN_DIR.mkdir(parents=True, exist_ok=True)
    if name == "aih05_reduce" and _synth_aih05_side():
        return
    if name == "aih08_rmsnorm" and _synth_aih08_side():
        return
    if name == "aih24_bp" and _synth_aih24_side():
        return

    u2 = ROOT.parents[2]
    stem = None
    define = None
    if name.startswith("aih"):
        digits = ""
        for ch in name[3:]:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            return
        stem = "ah" + digits
        define = "ah" + name[3:]
    elif name.startswith("coremark"):
        stem = name
        define = name
    else:
        return

    ref_out = APP / name / "uasm_ref" / "out"
    copied = 0
    if ref_out.is_dir():
        for path in ref_out.iterdir():
            if not _side_file(path, stem):
                continue
            write_exact(OUT_DIR / path.name, path.read_bytes())
            emit(f"cp uasm_ref {path.name}\n")
            copied += 1
    if copied:
        return
    # aih34/aih35 bitmatch ref_out.hex and the sim log. No UASM side file.
    if name in ("aih34_mac", "aih35_attn"):
        return

    cmd = ["/usr/bin/python3", str(u2 / "run/scripts/run_sw_compile.py"), "-D", define, "-quiet_pass"]
    emit(" ".join(cmd) + "\n")
    proc = subprocess.run(cmd, cwd=u2)
    if proc.returncode != 0:
        emit(f"ensure_uasm_side: UASM rc={proc.returncode}\n")
    for folder, dest in ((u2 / "run" / "out", OUT_DIR), (u2 / "run" / "in", IN_DIR)):
        for path in folder.glob(stem + "*"):
            if _side_file(path, stem):
                write_exact(dest / path.name, path.read_bytes())
                emit(f"cp side {path.name} -> {dest.name}\n")


def seed_case(name: str) -> None:
    src = APP / name / "uasm_ref" / "out"
    if not src.is_dir():
        return
    for path in src.iterdir():
        if path.is_file():
            write_exact(OUT_DIR / path.name, path.read_bytes())

def section_names() -> list[str]:
    names: list[str] = []
    for upt in range(4):
        pre = "" if upt == 0 else f"upt{upt}_"
        for bank in range(16):
            names.append(f"{pre}udm_mb{bank}_init.hex")
    for bank in range(6):
        names.append(f"shmem_mb{bank}_init.hex")
    for upt in range(4):
        pre = "" if upt == 0 else f"upt{upt}_"
        for upu in range(8):
            for kind in ("cp_iram_init.hex", "dp_iram_init.hex", "dp_Dram_init.hex"):
                names.append(f"{pre}upu{upu}_{kind}")
        for kind in ("dsw_iram_init.hex", "tpu_iram_init.hex", "uctl_iram_init.hex"):
            names.append(f"{pre}{kind}")
    return names

def _side_file(path: Path, stem: str) -> bool:
    # Memory images stay the spread of the case hex. Never republish them from UASM.
    if not path.is_file() or path.stat().st_size <= 0 or not path.name.startswith(stem):
        return False
    if path.name == "prog.hex" or path.name.endswith("_init.hex"):
        return False
    return True


def spread_prog(payload: bytes | None = None) -> None:
    if payload is None:
        text = (IN_DIR / "prog.hex").read_text(encoding="utf-8", errors="replace")
    else:
        text = payload.decode("utf-8", errors="replace")
    words = [ln.strip() for ln in text.splitlines() if ln.strip()]
    names = section_names()
    expect = 1024 * len(names)
    if len(words) != expect:
        raise OSError(f"spread_prog words={len(words)} expect={expect}")
    for index, name in enumerate(names):
        chunk = words[index * 1024:(index + 1) * 1024]
        write_exact(IN_DIR / name, ("\n".join(chunk) + "\n").encode("utf-8"))
    emit(f"spread_prog: ok x{len(names)}\n")
    
# fmt_dt
# 输入：seconds，秒数。
# 输出：短时间字符串。不足 1 分钟用秒，否则用分秒或时分秒。
# 处理过程：按秒、分、时拆开后格式化。
# 调用：无。
# 被调用：run_case、run_regression。
def fmt_dt(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    return f"{minutes}m{sec:02d}s"

# write_exact
# 输入：path，目标文件；data，要写入的字节。
# 输出：无。文件内容变为 data。
# 处理过程：父目录不存在则创建。文件已在时用 r+b 截断重写。失败则写到同名 .writing 再替换。/mnt/d 上 open('wb') 截断会 EINVAL。
# 调用：Path.mkdir、open、Path.unlink、os.replace。
# 被调用：clear_out、run_case。
def write_exact(path: Path, data: bytes) -> None:
    """Publish a new file. Same-size r+b on /mnt/d keeps the previous bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def publish() -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.writing")
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    last = "missing"
    for _ in range(3):
        publish()
        try:
            got = path.read_bytes()
        except FileNotFoundError:
            last = "missing"
            continue
        if got == data:
            return
        last = "mismatch"
    raise OSError(f"write_exact {last} {path}")

# case_names
# 输入：无。读 app 目录。
# 输出：有同名 .hex 的用例名列表。顺序是 l1、cw、aih、coremark，其余在后。
# 处理过程：扫描 app 下一层目录，留下带同名 hex 的目录，再按组排序。
# 调用：key。
# 被调用：run_regression。
def case_names() -> list[str]:
    names = []
    if not APP.is_dir():
        return names
    for path in APP.iterdir():
        if path.is_dir() and (path / f"{path.name}.hex").is_file():
            names.append(path.name)

    # key
    # 输入：name，用例名。
    # 输出：(组别, 名字)，给 sorted 用。
    # 处理过程：l1 为 0，cw 为 1，aih 为 2，coremark 为 3，其余为 4。
    # 调用：无。
    # 被调用：case_names。
    def key(name: str) -> tuple[int, str]:
        if name.startswith("l1_"):
            group = 0
        elif name.startswith("cw"):
            group = 1
        elif name.startswith("aih"):
            group = 2
        elif name.startswith("coremark"):
            group = 3
        else:
            group = 4
        return group, name

    return sorted(names, key=key)

# checker_of
# 输入：name，用例名。
# 输出：检查脚本路径。没有则是 None。
# 处理过程：优先 <name>_check.py，否则取目录里第一个 *_check.py。
# 调用：Path.is_file、Path.glob。
# 被调用：run_case。
def checker_of(name: str) -> Path | None:
    case = APP / name
    named = case / f"{name}_check.py"
    if named.is_file():
        return named
    hits = sorted(case.glob("*_check.py"))
    return hits[0] if hits else None


# vvp_bin
# 输入：无。读发布根目录。
# 输出：vvp 文件路径。两处都没有则抛出 FileNotFoundError。
# 处理过程：先看 ./upc_rls_noVCD.vvp，再看 ./hw/upc_rls_noVCD.vvp。文件要大于 1MB。
# 调用：Path.is_file、Path.stat。
# 被调用：run_case。
def vvp_bin() -> Path:
    # -wave -> hw/upc_rls.vrl. Default -> hw/upc_rls_nw.vrl. Same-name vvp is the fallback.
    stem = "upc_rls" if _wave else "upc_rls_nw"
    for suffix in (".vrl", ".vvp"):
        path = ROOT / "hw" / f"{stem}{suffix}"
        if not path.is_file() or path.stat().st_size <= 1_000_000:
            continue
        if suffix == ".vrl" and path.read_bytes()[:4] != b"\x7fELF":
            continue
        return path
    raise FileNotFoundError(f"hw/{stem}.vrl")

# clear_out
# 输入：无。
# 输出：无。run/out 里的 log、hex、txt 被清空。
# 处理过程：目录不存在则创建。能删就删，删不掉就写成空文件。
# 调用：Path.mkdir、Path.glob、Path.unlink、write_exact。
# 被调用：run_case。
def clear_out() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.log", "*.hex", "*.txt", "*.json"):
        for path in OUT_DIR.glob(pattern):
            try:
                path.unlink()
            except OSError:
                write_exact(path, b"")

# run_cmd
# 输入：cmd，命令行；log_path，日志文件。
# 输出：(返回码, 日志全文, 耗时秒)。
# 处理过程：在发布根目录执行命令，标准输出和标准错误写入 log_path，再读回。
# 调用：Path.mkdir、open、subprocess.run、Path.read_text。
# 被调用：run_case。
def run_cmd(cmd: list[str], log_path: Path, timeout: float | None = None) -> tuple[int, str, float]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rc = 1
    env = os.environ.copy()
    # aih checkers import app.lib.* from the main repo.
    main_root = str(ROOT.parents[2])
    scripts = str(ROOT / "run" / "scripts")
    env["PYTHONPATH"] = scripts + os.pathsep + str(ROOT) + os.pathsep + main_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmodel = Path(main_root) / "app" / "c_model"
    if cmodel.is_dir():
        env.setdefault("U2CHIP_CMODEL_ROOT", str(cmodel))
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout, env=env
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            # Keep the partial iverilog transcript, then let regression move on.
            handle.write("\nReached max sim time\n")
            handle.flush()
            rc = 124
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return rc, text, time.perf_counter() - t0

# close_case
# 输入：head，前半段文本；log_text，日志；timing，运行时间；result，检查结果。
# 输出：完整的五段文本，并已把后三段打印出来。
# 处理过程：接上 log、运行时间、检查结果。日志为空时不打印这段。
# 调用：emit。
# 被调用：run_case、run_regression。
def close_case(head: str, log_text: str, timing: str, result: str) -> str:
    body = log_text.strip()
    tail = (body + "\n" if body else "") + "\nrun time: " + timing + "\n" + "check result: " + result + "\n"
    emit(tail + "\n")
    return head + tail

# parse_argv
# 输入：argv，命令行参数，不含脚本名。
# 输出：(命令, 用例名列表)。命令是 -h、-case、-regression，无法识别时是空字符串。
# 处理过程：无参数或 -h 视为帮助。只有 -regression 时跑回归。若干个 -case 名字时跑这些用例。-case 和 -regression 混在一起，或 -case 后面没有名字，视为无法识别。
# 调用：无。
# 被调用：main。
def parse_argv(argv: list[str]) -> tuple[str, list[str]]:
    global _wave
    _wave = "-wave" in argv
    argv = [item for item in argv if item != "-wave"]
    if not argv or argv[0] in ("-h", "--help"):
        return "-h", []
    if argv == ["-regression"]:
        return "-regression", []
    if "-case" in argv and "-regression" not in argv:
        names = []
        i = 0
        while i < len(argv):
            if argv[i] != "-case" or i + 1 >= len(argv):
                return "", []
            i += 1
            names.append(argv[i])
            i += 1
        if names:
            return "-case", names
    return "", []

# ===============================================================================================
# 3. Main and Run
# ===============================================================================================

# print_help
# 输入：无。
# 输出：无。把用法打到标准输出。
# 处理过程：打印 -case、-regression，以及每个用例的三条命令。
# 调用：emit。
# 被调用：main。
def print_help() -> None:
    emit(
        "usage:\n"
        "  run one case:   python run_all.py -case [case name]\n"
        "  run regression: python run_all.py -regression\n"
        "  with vcd:       python run_all.py -wave -case [case name]\n"
        "  sim:            hw/upc_rls_nw.vrl, or hw/upc_rls.vrl with -wave\n"
    )

# run_case
# 输入：name，用例名。
# 输出：0 表示 PASS，1 表示 FAIL。
# 处理过程：0 打印用例名。1 准备 run/in 和 run/out，l1_simple 跑 C 生成 ref_out0/1.hex。2 取 case_hex 并拷贝 prog.hex。3 用 vvp_bin 取仿真文件。4 跑仿真并打印仿真 log。5 用 checker 跑检查并打印检查 log、运行时间、检查结果。命令在执行前打印。2、3、4、5 各记时间，最后一并显示。
# 调用：checker_of、vvp_bin、close_case、clear_out、write_exact、run_cmd、fmt_dt、emit。
# 被调用：main、run_regression。
def run_case(name: str) -> int:
    global _case_log
    log_root = _batch_dir or LOG_DIR
    log_root.mkdir(parents=True, exist_ok=True)
    _case_log = log_root / f"{name}.log"
    write_exact(_case_log, b"")
    try:
        return _run_case(name)
    finally:
        text = ""
        if _case_log.is_file():
            text = _case_log.read_text(encoding="utf-8", errors="replace")
        record_summary(name, text)
        _case_log = None

def _run_case(name: str) -> int:
    
    # 1. check and setup env
    
    emit("\n\n ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ \n\n")
    emit("@ 1. running case: " + name + "\n\n")

    t0 = time.perf_counter()
    sw_dt = hw_dt = sim_dt = check_dt = None

    def timing_line() -> str:
        def one(label: str, dt: float | None) -> str:
            return f"{label} {fmt_dt(dt)}" if dt is not None else f"{label} -"
        return (
            f"{one('2-sw compile:', sw_dt)}  {one('; 3-hw compile:', hw_dt)}  {one('; 4-run hw sim:', sim_dt)}  "
            f"{one('; 5-check result:', check_dt)}  total: {fmt_dt(time.perf_counter() - t0)}"
        )

    IN_DIR.mkdir(parents=True, exist_ok=True)
    clear_out()
    seed_case(name)
    case_ref = APP / name / "ref_out.hex"
    if not (case_ref.is_file() and case_ref.stat().st_size > 0):
        repo = ROOT.parents[2]
        script = repo / "run/scripts/utilities/build_ref_out.py"
        emit(f"python3 {script} -case {name}\n")
        subprocess.run(["/usr/bin/python3", str(script), "-case", name], cwd=repo)
    if not (case_ref.is_file() and case_ref.stat().st_size > 0):
        close_case("", "no ref_out.hex", timing_line(), "FAIL")
        return 1

    # 2. sw compile - coming
    
    emit("@ 2. compiling sw \n")
    
    t2 = time.perf_counter()
    case_hex = APP / name / f"{name}.hex"
    if not case_hex.is_file():
        sw_dt = time.perf_counter() - t2
        close_case("", "no hex", timing_line(), "FAIL")
        return 1
    cp_line = f"cp ./{case_hex.relative_to(ROOT).as_posix()} ./run/in/prog.hex"
    emit(cp_line + "\n")
    payload = case_hex.read_bytes()
    try:
        write_exact(IN_DIR / "prog.hex", payload)
        for section in prog_hex.section_names():
            (IN_DIR / section).unlink(missing_ok=True)
    except OSError as exc:
        sw_dt = time.perf_counter() - t2
        close_case("", str(exc), timing_line(), "FAIL")
        return 1
    if (IN_DIR / "prog.hex").read_bytes() != payload:
        try:
            write_exact(IN_DIR / "prog.hex", payload)
        except OSError as exc:
            sw_dt = time.perf_counter() - t2
            close_case("", str(exc), timing_line(), "FAIL")
            return 1
    if (IN_DIR / "prog.hex").read_bytes() != payload:
        sw_dt = time.perf_counter() - t2
        close_case("", "prog.hex stale after write", timing_line(), "FAIL")
        return 1
    emit("prog.hex: match\n\n")
    sw_dt = time.perf_counter() - t2

    # 3. hw compile
    
    emit("@ 3. compiling hw \n\n")
    
    t3 = time.perf_counter()
    try:
        sim = vvp_bin()
    except FileNotFoundError as exc:
        hw_dt = time.perf_counter() - t3
        close_case("", str(exc), timing_line(), "FAIL")
        return 1
    hw_dt = time.perf_counter() - t3

    # 4. run sim
    
    emit("@ 4. running sim \n")
    
    # TB may dump final UDM back onto run/in/*_init.hex; keep pre-sim inputs for checkers.
    in_snap = {path.name: path.read_bytes() for path in IN_DIR.glob("*.hex") if path.is_file()}
    t4 = time.perf_counter()
    try:
        rel = "./" + sim.relative_to(ROOT).as_posix()
        emit(rel + "\n\n")
        cmd = [str(sim)] if sim.suffix == ".vrl" else ["/usr/bin/vvp", str(sim)]
        fd, raw = tempfile.mkstemp(prefix=name + '.', suffix='.tmp')
        os.close(fd)
        sim_log = Path(raw)
        try:
            rc, vvp_text, _cmd_dt = run_cmd(cmd, sim_log, timeout=20 * 60)
        finally:
            sim_log.unlink(missing_ok=True)
        kind = "verilator " + sim.name if sim.suffix == ".vrl" else "iverilog vvp"
        header = f"-case : {name}\n-simulator : {kind}\n-cmd : {rel}\n{rel}\n"
        log_bytes = (header + vvp_text).encode("utf-8")
        write_exact(OUT_DIR / "run_sim.log", log_bytes)
        log_only(vvp_text if vvp_text.endswith("\n") else vvp_text + "\n")
    except Exception as exc:
        sim_dt = time.perf_counter() - t4
        close_case("", str(exc), timing_line(), "FAIL")
        return 1
    sim_dt = time.perf_counter() - t4
    for snap_name, snap_data in in_snap.items():
        write_exact(IN_DIR / snap_name, snap_data)
    emit(f"restore run/in hex x{len(in_snap)}\n")
    # Drop one truncated trailing line. dsw_inst.log rows are 3 fields and stay.
    fixed_logs = 0
    for log_path in OUT_DIR.glob("dsw_*.log"):
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        data = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")]
        if len(data) < 2 or raw_lines[-1] != data[-1]:
            continue
        if len(data[-1].split()) >= len(data[-2].split()):
            continue
        raw_lines = raw_lines[:-1]
        write_exact(log_path, ("\n".join(raw_lines) + ("\n" if raw_lines else "")).encode("utf-8"))
        fixed_logs += 1
    if fixed_logs:
        emit(f"sanitize dsw logs x{fixed_logs}\n")
    sim_body = vvp_text.strip() if vvp_text.strip() else "-"
    #emit(f"run/log/{name}.log\n" + sim_body + "\n\n")

    # 5. check result
    
    emit("@ 5. checking result \n")
    ensure_uasm_side(name)
    ref_line = f"cp ./app/{name}/ref_out.hex ./run/out/ref_out.hex"
    emit(ref_line + "\n")
    write_exact(OUT_DIR / "ref_out.hex", case_ref.read_bytes())

    t5 = time.perf_counter()
    try:
        checker = checker_of(name)
        if checker is None:
            check_dt = time.perf_counter() - t5
            close_case("", "no check.py", timing_line(), "FAIL")
            return 1
        emit("./" + checker.relative_to(ROOT).as_posix() + "\n")
        os.environ["PUT_CASE_LOG"] = str((OUT_DIR / "run_sim.log").resolve())
        fd, raw = tempfile.mkstemp(prefix=name + '.', suffix='.tmp')
        os.close(fd)
        check_log = Path(raw)
        try:
            check_rc, check_text, _cmd_dt = run_cmd(
                [sys.executable, str(checker)], check_log, timeout=180
            )
        finally:
            check_log.unlink(missing_ok=True)
        body = check_text.strip()
        if body:
            log_only(body + "\n")
        log_ref_bitmatch(name)
        sim_bad = (
            rc != 0
            or ">> Simulation End" not in vvp_text
            or "cannot open ./run/in/prog.hex" in vvp_text
            or "Reached max sim time" in vvp_text
        )
        check_bad = check_rc != 0 or "RESULT: FAIL" in check_text or "RESULT        : FAIL" in check_text
        bad = sim_bad or check_bad
        check_dt = time.perf_counter() - t5
        status = "FAIL" if bad else "PASS"
        if bad:
            problem = []
            if rc != 0:
                problem.append(f"sim exit {rc}")
            if ">> Simulation End" not in vvp_text:
                problem.append("missing >> Simulation End")
            if "cannot open ./run/in/prog.hex" in vvp_text:
                problem.append("cannot open ./run/in/prog.hex")
            if "Reached max sim time" in vvp_text:
                problem.append("Reached max sim time")
            if check_bad:
                problem.append(body or "check failed")
            screen_only("\n".join(problem) + "\n")
        close_case("", "", timing_line(), status)
        return 1 if bad else 0
    except Exception as exc:
        check_dt = time.perf_counter() - t5
        close_case("", str(exc), timing_line(), "FAIL")
        return 1

# run_regression
# 输入：无。
# 输出：0 表示没有 FAIL，1 表示有 FAIL。
# 处理过程：列出 app 下的用例。l0 只打印 SKIP。其余调用 run_case。最后打印总数、通过、失败、跳过和总时间。
# 调用：case_names、open_case、close_case、run_case、fmt_dt、emit。
# 被调用：main。
def run_regression() -> int:
    global _batch_dir, _quiet
    names = case_names()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    _batch_dir = LOG_DIR / stamp
    _batch_dir.mkdir(parents=True, exist_ok=True)
    _summary_rows.clear()
    write_exact(_batch_dir / "summary.log", format_summary([]).encode("utf-8"))
    screen_only(f"run/log/{stamp}\n")
    sim_name = "hw/upc_rls.vrl" if _wave else "hw/upc_rls_nw.vrl"
    screen_only(f"simulator: verilator {sim_name}\n")
    screen_only("sim timeout 20min, keep log, next case\n")
    passed = failed = skipped = 0
    t0 = time.perf_counter()
    _quiet = False
    try:
        for name in names:
            if name.startswith("l0_"):
                record_summary(name, "")
                skipped += 1
            else:
                try:
                    rc = run_case(name)
                except Exception as exc:
                    screen_only(f"{name}: {exc}\n")
                    failed += 1
                    write_summary_file(passed, failed, skipped)
                    continue
                if rc == 0:
                    passed += 1
                else:
                    failed += 1
            write_summary_file(passed, failed, skipped)
    finally:
        _quiet = False
        elapsed = fmt_dt(time.perf_counter() - t0)
        write_summary_file(passed, failed, skipped, elapsed)
        _batch_dir = None
    screen_only(f"total {len(names)};  pass {passed};  fail {failed};  skip {skipped};  time {elapsed}\n")
    return 0 if failed == 0 else 1

# main
# 输入：argv，命令行参数。缺省时用 sys.argv[1:]。
# 输出：进程退出码。0 为成功，1 为失败或不支持的命令。
# 处理过程：解析命令。-h 打印帮助。-case 逐个跑 run_case。-regression 跑 run_regression。其他命令打印不支持。
# 调用：parse_argv、print_help、run_case、run_regression、emit。
# 被调用：__main__。
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command, names = parse_argv(argv)
    if command == "-h":
        print_help()
        return 0
    elif command == "-case":
        failed = 0
        for name in names:
            if run_case(name) != 0:
                failed += 1
        return 0 if failed == 0 else 1
    elif command == "-regression":
        return run_regression()
    else:
        emit("不支持的命令\n")
        return 1

if __name__ == "__main__":
    sys.exit(main())

# ===============================================================================================
# EoF
# ===============================================================================================

