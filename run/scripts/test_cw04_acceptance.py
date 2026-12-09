#!/usr/bin/env python3
"""Test archived CW04 data, a missing reference, and runner verdicts."""
from __future__ import annotations

import importlib.util
import io
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "run" / "scripts"))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def result_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("RESULT")]


def main(batch: Path) -> int:
    problems = []
    import run_all

    samples = [
        ("RESULT: PASS\n", 0, "PASS"),
        ("RESULT: PASS\nRESULT: PASS\n", 0, "FAIL"),
        ("RESULT: PASS\nRESULT: FAIL\n", 0, "FAIL"),
        ("RESULT: PASS\n", 1, "FAIL"),
        ("RESULT: BLOCKED\n", 2, "BLOCKED"),
        ("RESULT: FAIL\n", 0, "FAIL"),
    ]
    for text, rc, want in samples:
        got, _ = run_all.judge_checker(text, rc)
        if got != want:
            problems.append(f"verdict {text!r} rc {rc} -> {got}, want {want}")

    cw04 = load("cw04", ROOT / "app" / "cw04_l1_clip0_1" / "cw04_l1_clip0_1_check.py")
    src = batch / "cw04_l1_clip0_1"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for path in src.iterdir():
            if path.is_file():
                shutil.copy2(path, out / path.name)
        raw = src / "raw" / "dsw_do28.log"
        shutil.copy2(raw, out / "dsw_do28.log")
        cw04.OUT = out
        os.environ["PUT_CASE_LOG"] = str(out / "run_sim.log")
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                code = cw04.main()
        except SystemExit as exc:
            problems.append(f"cw04 archive exited {exc.code}: {buf.getvalue()[-400:]}")
        else:
            if code != 0 or buf.getvalue().count("RESULT: PASS") != 1:
                problems.append("cw04 archive did not pass with one RESULT")
        text = (out / "dsw_do28.log").read_text(encoding="ascii")
        (out / "dsw_do28.log").write_text(text + "999999 1 00000011 2\n", encoding="ascii")
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                cw04.main()
            problems.append("cw04 illegal rdy did not fail")
        except SystemExit as exc:
            body = buf.getvalue()
            if exc.code != 1 or body.count("RESULT") != 1 or "RESULT: FAIL" not in body:
                problems.append(f"cw04 illegal rdy exit {exc.code} results {body.count('RESULT')}")
        shutil.copy2(raw, out / "dsw_do28.log")
        text = (out / "dsw_do28.log").read_text(encoding="ascii")
        (out / "dsw_do28.log").write_text(text + "999999 1 00000011\n", encoding="ascii")
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                cw04.main()
            problems.append("cw04 truncated row did not fail")
        except SystemExit as exc:
            body = buf.getvalue()
            if exc.code != 1 or body.count("RESULT") != 1 or "RESULT: FAIL" not in body:
                problems.append(f"cw04 truncated exit {exc.code} results {body.count('RESULT')}")

    ah31 = load("ah31", ROOT / "app" / "aih31_block_scale" / "ah31_block_scale_check.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "app" / "aih31_block_scale").mkdir(parents=True)
        (root / "run" / "out").mkdir(parents=True)
        old = sys.argv
        sys.argv = ["ah31", str(root)]
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                code = ah31.main()
        finally:
            sys.argv = old
        body = buf.getvalue()
        if code != 1 or [line.split(":", 1)[-1].strip() for line in result_lines(body)] != ["FAIL"]:
            problems.append(f"aih31 missing ref exit {code} text {body[-300:]}")

    if problems:
        print("ACCEPTANCE FAIL")
        print("\n".join(problems))
        return 1
    print("ACCEPTANCE PASS")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: test_cw04_acceptance.py run/log/<batch>")
    sys.exit(main(Path(sys.argv[1]).resolve()))
