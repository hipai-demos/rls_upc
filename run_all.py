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

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from itertools import count
from pathlib import Path

# rls_upc is a sibling of swd. Checkers and prog_hex stay inside this package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "run" / "scripts"))
import prog_hex
from release_inputs import load_image_contract
from release_summary import SummaryRow, format_summary, summary_row, table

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
# 处理过程：写入 stdout 并立刻 flush。有用例日志时把同一段追加到本次运行的用例日志。当前编码写不了时，按该编码替换后再写。
# 调用：sys.stdout.write、sys.stdout.flush、log_only。
# 被调用：open_case、close_case、print_help、run_regression、main。
_case_log: Path | None = None
_batch_dir: Path | None = None
_quiet = False
_wave = False
_summary_rows: list[SummaryRow] = []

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


def formal_results(text: str) -> list[str]:
    return re.findall(r"(?m)^RESULT\s*:\s*(PASS|FAIL|BLOCKED)\s*$", text)


def judge_checker(text: str, rc: int) -> tuple[str, str]:
    """One formal RESULT must match the checker exit code."""
    rows = formal_results(text)
    if len(rows) != 1:
        return "FAIL", f"formal RESULT count {len(rows)}: {rows}"
    word = rows[0]
    expect = {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[word]
    if rc != expect:
        return "FAIL", f"exit {rc} does not match RESULT {word}"
    return word, ""


def write_summary_file(passed: int | None = None, failed: int | None = None, skipped: int | None = None, elapsed: str | None = None, blocked: int | None = None) -> None:
    if _batch_dir is None:
        return
    report = format_summary(_summary_rows, passed, failed, skipped, elapsed, blocked,
                            logdir=_batch_dir.relative_to(ROOT).as_posix())
    write_exact(_batch_dir / "summary.log", report.encode("utf-8"))


def record_summary(name: str, text: str, *, status: str | None = None) -> None:
    _summary_rows.append(summary_row(name, text, ROOT, status=status))
    screen_only(table(_summary_rows)[-1] + "\n")


def _read_words(path: Path) -> list[int]:
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def _write_words(path: Path, words: list[int]) -> None:
    write_exact(path, ("".join(f"{v:08x}\n" for v in words)).encode("utf-8"))


def _synth_aih05_side() -> bool:
    """Build the Reduce plan from the published shape and frozen bank 0."""
    case_dir = APP / "aih05_reduce"
    if str(case_dir) not in sys.path:
        sys.path.insert(0, str(case_dir))
    import ah05_reduce_gen as gen  # type: ignore
    contract = load_image_contract(case_dir, IN_DIR / "prog.hex")
    plan, variants = gen.make_deployment(contract["rows"], contract["cols"])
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
    emit("synth aih05 side from release contract and bank0\n")
    return True


def _synth_aih08_side() -> bool:
    # Checker expects [INPUTS, 0, 2, 3] with INPUTS=16*16.
    _write_words(OUT_DIR / "ah08_parameters.txt", [256, 0, 2, 3])
    emit("synth aih08_parameters.txt\n")
    return True


def _synth_aih24_side() -> bool:
    """Load the plan bound to this image. The checker verifies it against bank 3 metadata."""
    import json

    case_dir = APP / "aih24_bp"
    plan = load_image_contract(case_dir, IN_DIR / "prog.hex")["plan"]
    write_exact(OUT_DIR / "ah24_plan.json", (json.dumps(plan, indent=2) + "\n").encode("utf-8"))
    emit("load aih24 plan for the frozen program image\n")
    return True


def _write_case_parameters(name: str) -> bool:
    """Write parameter vectors required by the checker, taken from that case's C or checker contract."""
    table = {
        # l1_branch1.c selftest: len 32, shift 1, threshold 512, sat 0x5555ffff; checker requires base 16 stride 1.
        "l1_branch1": [("l1_parameters.txt", [32, 16, 1, 1, 512, 0x5555FFFF])],
        # l1_dep.c selftest: len 32, init0=1, init1=1.
        "l1_dep": [("l1_parameters.txt", [32, 1, 1])],
        # aih02/03/04/06 C or checker constants. ah06 also needs the variant vector in the same checker.
        "aih02_scaling": [("ah02_parameters.txt", [64, 0, 1])],
        "aih03_ew_silu": [("ah03_parameters.txt", [64, 0, 1])],
        "aih04_swiglu": [("ah04_parameters.txt", [64, 0, 1, 2])],
        "aih06_argmax": [
            ("ah06_parameters.txt", [64, 0, 1]),
            ("ah06_variant_parameters.txt", [2, 8, 8, 64, 0, 0x77]),
        ],
        "aih10_transpose": [("ah10_parameters.txt", [1024, 0, 1])],
        "aih11_rope": [("ah11_parameters.txt", [1024, 0, 1, 2, 3])],
        "aih12_causal_mask": [("ah12_parameters.txt", [256, 0, 1])],
        "aih13_gather": [("ah13_parameters.txt", [32, 0, 1, 2, 3])],
        "aih14_index_add": [("ah14_parameters.txt", [16, 0, 1, 2, 3])],
        "aih15_gemv": [("ah15_parameters.txt", [256, 0, 1])],
        "aih16_gemm": [("ah16_parameters.txt", [64, 0, 1, 2, 3, 8, 8, 16])],
        "aih17_maxpool2d": [("ah17_parameters.txt", [64, 0, 1, 1])],
        "aih18_safety_softmax": [("ah18_parameters.txt", [64, 0, 1])],
    }
    if name == "l1_mlayer":
        # l1_mlayer.c: M=8, K=16, N=16. Both UPT copies use that shape.
        shape = b"8 16 16\n"
        for filename in ("l1_mlayer_shape.txt", "upt1_l1_mlayer_shape.txt"):
            write_exact(OUT_DIR / filename, shape)
            emit(f"synth {filename} from l1_mlayer.c\n")
        return True
    files = table.get(name)
    if not files:
        return False
    for filename, words in files:
        _write_words(OUT_DIR / filename, words)
        emit(f"synth {filename}\n")
    return True


def ensure_uasm_side(name: str) -> None:
    # Prefer side files derived from the frozen case hex and its release parameters.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if name == "aih05_reduce" and _synth_aih05_side():
            return
        if name == "aih08_rmsnorm" and _synth_aih08_side():
            return
        if name == "aih24_bp" and _synth_aih24_side():
            return
    except Exception as exc:
        emit(f"ensure_uasm_side: synth skipped: {exc}\n")

    ref_out = APP / name / "uasm_ref" / "out"
    if ref_out.is_dir():
        copied = 0
        for path in ref_out.iterdir():
            if path.is_file() and path.stat().st_size > 0 and path.name != "prog.hex" and not path.name.endswith("_init.hex"):
                write_exact(OUT_DIR / path.name, path.read_bytes())
                emit(f"cp uasm_ref {path.name}\n")
                copied += 1
        if copied:
            return

    try:
        if _write_case_parameters(name):
            return
    except Exception as exc:
        emit(f"ensure_uasm_side: synth skipped: {exc}\n")

    stem = None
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
    elif name.startswith("coremark"):
        stem = name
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
    emit(f"ensure_uasm_side: no side files in this release for {name}\n")


def seed_case(name: str) -> None:
    if IN_DIR.is_dir():
        for path in IN_DIR.iterdir():
            if path.is_file() and path.suffix != ".hex":
                path.unlink(missing_ok=True)
    for sub, dest in (("out", OUT_DIR), ("in", IN_DIR)):
        src = APP / name / "uasm_ref" / sub
        if not src.is_dir():
            continue
        for path in src.iterdir():
            if path.is_file():
                write_exact(dest / path.name, path.read_bytes())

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
        if suffix == ".vrl":
            mode = path.stat().st_mode
            if not mode & 0o111:
                path.chmod(mode | 0o755)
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
    for pattern in ("*.log", "*.hex", "*.txt", "*.json", "check_report.md", "raw/*.log"):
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
    # Keep the checker import path inside rls_upc. Do not walk up into a sibling repo.
    scripts = str(ROOT / "run" / "scripts")
    env["PYTHONPATH"] = scripts + os.pathsep + str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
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
def forget_prog_cache() -> None:
    """prog_hex caches run/in/prog.hex. Replacing the file must drop that cache."""
    prog = (IN_DIR / "prog.hex").resolve()
    cache = getattr(prog_hex, "_WORDS", None)
    if isinstance(cache, dict):
        cache.pop(prog, None)


def archive_dsw(out_dir: Path) -> int:
    """Copy dsw logs. The checker reads the original bytes, including a short last line."""
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    copied = 0
    logs = [*out_dir.glob("dsw_*.log"), *out_dir.glob("upt*_dsw_*.log")]
    for log_path in sorted(logs):
        shutil.copyfile(log_path, raw_dir / log_path.name)
        copied += 1
    return copied


def snapshot_out(name: str) -> None:
    """Keep this case's hardware logs. run/out is shared and the next case clears it."""
    if _case_log is None or not OUT_DIR.is_dir():
        return
    dest = _case_log.parent / (name if _batch_dir is not None else "out")
    dest.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.iterdir():
        if path.is_file():
            shutil.copyfile(path, dest / path.name)
        elif path.is_dir() and path.name == "raw":
            raw_dest = dest / "raw"
            raw_dest.mkdir(exist_ok=True)
            for child in path.iterdir():
                if child.is_file():
                    shutil.copyfile(child, raw_dest / child.name)
    if IN_DIR.is_dir():
        sidecars = [path for path in IN_DIR.glob("*.txt") if path.is_file()]
        if sidecars:
            in_dest = dest / "in"
            in_dest.mkdir(exist_ok=True)
            for path in sidecars:
                shutil.copyfile(path, in_dest / path.name)


def single_log_dir(name: str) -> Path:
    case_dir = LOG_DIR / "single" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for serial in count():
        directory = case_dir / (stamp if serial == 0 else f"{stamp}-{serial}")
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory


def run_case(name: str) -> int:
    global _case_log
    if not name or name in (".", "..") or Path(name).name != name:
        screen_only(f"invalid case name: {name!r}\n")
        return 1
    log_root = _batch_dir
    if log_root is None:
        log_root = single_log_dir(name)
        screen_only(f"logdir {log_root.relative_to(ROOT)}\n")
    _case_log = log_root / f"{name}.log"
    write_exact(_case_log, b"")
    try:
        return _run_case(name)
    finally:
        snapshot_out(name)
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
    (IN_DIR / "ah05_input_words.txt").unlink(missing_ok=True)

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
        forget_prog_cache()
        for section in prog_hex.section_names():
            (IN_DIR / section).unlink(missing_ok=True)
    except OSError as exc:
        sw_dt = time.perf_counter() - t2
        close_case("", str(exc), timing_line(), "FAIL")
        return 1
    if (IN_DIR / "prog.hex").read_bytes() != payload:
        try:
            write_exact(IN_DIR / "prog.hex", payload)
            forget_prog_cache()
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
        rc, vvp_text, _cmd_dt = run_cmd(
            cmd, _case_log.parent / f"{name}.vvp.log", timeout=20 * 60
        )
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
    forget_prog_cache()
    emit(f"restore run/in hex x{len(in_snap)}\n")
    copied_logs = archive_dsw(OUT_DIR)
    if copied_logs:
        emit(f"archive dsw logs x{copied_logs}; checker reads those same bytes\n")
    sim_body = vvp_text.strip() if vvp_text.strip() else "-"
    #emit(f"run/log/{name}.log\n" + sim_body + "\n\n")

    # 5. check result
    
    emit("@ 5. checking result \n")
    ensure_uasm_side(name)
    for reference in sorted((APP / name).glob("ref*.hex")):
        emit(f"cp ./{reference.relative_to(ROOT)} ./run/out/{reference.name}\n")
        write_exact(OUT_DIR / reference.name, reference.read_bytes())

    t5 = time.perf_counter()
    try:
        checker = checker_of(name)
        if checker is None:
            check_dt = time.perf_counter() - t5
            close_case("", "no check.py", timing_line(), "FAIL")
            return 1
        emit("./" + checker.relative_to(ROOT).as_posix() + "\n")
        os.environ["PUT_CASE_LOG"] = str((OUT_DIR / "run_sim.log").resolve())
        check_rc, check_text, _cmd_dt = run_cmd(
            [sys.executable, str(checker)], _case_log.parent / f"{name}_check.log", timeout=180
        )
        body = check_text.strip()
        if body:
            log_only(body + "\n")
        sim_bad = (
            rc != 0
            or ">> Simulation End" not in vvp_text
            or "cannot open ./run/in/prog.hex" in vvp_text
            or "Reached max sim time" in vvp_text
        )
        word, verdict_problem = judge_checker(check_text, check_rc)
        if verdict_problem:
            check_dt = time.perf_counter() - t5
            close_case("", verdict_problem, timing_line(), "FAIL")
            return 1
        if word == "BLOCKED" and not sim_bad:
            check_dt = time.perf_counter() - t5
            close_case("", "", timing_line(), "BLOCKED")
            return 2
        check_bad = word != "PASS"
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

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pack_untracked(batch: Path, names: str) -> int:
    """Tar source files git does not track. Run products stay out of the archive."""
    kept = 0
    with tarfile.open(batch / "untracked.tar", "w") as archive:
        for line in names.splitlines():
            rel = line.strip()
            if not rel or rel.startswith("run/log/") or rel.startswith("run/out/") or rel.startswith("run/in/"):
                continue
            if "__pycache__" in rel or rel.endswith(".pyc"):
                continue
            path = ROOT / rel
            if path.is_file():
                archive.add(path, arcname=rel)
                kept += 1
    return kept


def write_batch_identity(batch: Path, names: list[str]) -> None:
    """Record the code and simulator this batch actually ran."""
    sim = vvp_bin()
    lines = [
        f"time: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        "command: python3 -B run_all.py -regression",
        f"root: {ROOT}",
        f"python: {sys.version.split()[0]}",
        f"simulator: {sim}",
        f"simulator_bytes: {sim.stat().st_size}",
        f"simulator_sha256: {_sha256(sim)}",
        f"case_count: {len(names)}",
        "restore: git checkout <git_head> && git apply code.patch && tar xf untracked.tar -C <repo>",
    ]
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()
        lines.append(f"git_head: {rev}")
        lines.append("fixtures: run/in/prog.hex is replaced from the case hex on every case; run/out/dsw_di0.log is written by the simulator")
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.STDOUT)
        lines.append("git_status:")
        lines.append(status.rstrip() or "clean")
        patch = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", ".", ":!run/in/prog.hex", ":!run/out/dsw_di0.log"],
            cwd=ROOT, stderr=subprocess.STDOUT,
        )
        write_exact(batch / "code.patch", patch)
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True, stderr=subprocess.STDOUT
        )
        packed = _pack_untracked(batch, untracked)
        lines.append(f"untracked_tar: untracked.tar files {packed}")
        lines.append("untracked:")
        lines.append(untracked.rstrip() or "(none)")
    except (OSError, subprocess.CalledProcessError) as exc:
        lines.append(f"git: {exc}")
    write_exact(batch / "identity.txt", ("\n".join(lines) + "\n").encode("utf-8"))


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
    write_batch_identity(_batch_dir, names)
    _summary_rows.clear()
    write_exact(_batch_dir / "summary.log", format_summary([]).encode("utf-8"))
    screen_only(f"run/log/{stamp}\n")
    sim_name = "hw/upc_rls.vrl" if _wave else "hw/upc_rls_nw.vrl"
    screen_only(f"simulator: verilator {sim_name}\n")
    screen_only("sim timeout 20min, keep log, next case\n")
    passed = failed = skipped = blocked = 0
    t0 = time.perf_counter()
    fixtures = (IN_DIR / "prog.hex", OUT_DIR / "dsw_di0.log")
    originals = {path: path.read_bytes() if path.is_file() else None for path in fixtures}
    _quiet = True
    try:
        for name in names:
            if name.startswith("l0_"):
                record_summary(name, "", status="SKIP")
                skipped += 1
            else:
                try:
                    rc = run_case(name)
                except Exception as exc:
                    screen_only(f"{name}: {exc}\n")
                    failed += 1
                    write_summary_file(passed, failed, skipped, blocked=blocked)
                    continue
                if rc == 0:
                    passed += 1
                elif rc == 2:
                    blocked += 1
                else:
                    failed += 1
            write_summary_file(passed, failed, skipped, blocked=blocked)
    finally:
        _quiet = False
        for path, original in originals.items():
            if original is None:
                path.unlink(missing_ok=True)
            else:
                write_exact(path, original)
        elapsed = fmt_dt(time.perf_counter() - t0)
        write_summary_file(passed, failed, skipped, elapsed, blocked)
        code = 0 if failed == 0 and blocked == 0 else 1
        if _batch_dir is not None:
            with (_batch_dir / "identity.txt").open("a", encoding="utf-8") as handle:
                handle.write(
                    f"exit_code: {code}\npass: {passed}\nfail: {failed}\nskip: {skipped}\n"
                    f"blocked: {blocked}\nelapsed: {elapsed}\n"
                )
        _batch_dir = None
        screen_only(
            f"total {len(names)};  pass {passed};  fail {failed};  skip {skipped};  blocked {blocked};  time {elapsed}\n"
        )
    return code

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

