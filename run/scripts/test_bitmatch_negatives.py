#!/usr/bin/env python3
"""Repeatable counterexamples for the release one-stream checker.

Each case is a synthetic log. A legal zero and a matching stream must pass.
Every other case must fail, including two records that share one cycle.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "run" / "scripts"))

from release_bitmatch import check_case, load_beats, load_commits, load_dsw_trace  # noqa: E402
from utilities.checker_lib import load_dsw_vld  # noqa: E402


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def expect_raise(label: str, text: str) -> str:
    path = Path(tempfile.mkdtemp()) / "dsw_di1.log"
    write(path, text)
    errors = []
    for name, fn in (("release_bitmatch", load_beats), ("checker_lib", load_dsw_vld)):
        try:
            fn(path)
        except (OSError, ValueError):
            continue
        errors.append(f"{label}: {name} accepted\n{text}")
    return "\n".join(errors)


def main(batch: Path | None = None) -> int:
    problems = []
    good = "0 1 00000001 1\n1 1 00000002 1\n"

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        case = "neg_case"
        ref = base / "app" / case / "ref_out.hex"
        log = base / "run" / "out" / "dsw_di1.log"
        write(ref, "00000001\n00000002\n")

        def run(log_text: str, copied: str | None = None) -> int:
            write(log, log_text)
            copied_path = base / "run" / "out" / "ref_out.hex"
            if copied is None:
                copied_path.unlink(missing_ok=True)
            else:
                write(copied_path, copied)
            return check_case(case, "run/out/dsw_di1.log", base)

        if run(good) != 0:
            problems.append("matching stream did not PASS")
        if run("0 1 00000000 1\n1 1 00000002 1\n") != 1:
            # ref is 1,2; this log is 0,2. Must fail.
            problems.append("wrong value did not FAIL")
        write(ref, "00000000\n00000002\n")
        if run("0 1 00000000 1\n1 1 00000002 1\n") != 0:
            problems.append("legal zero did not PASS")
        write(ref, "00000001\n00000002\n")
        if run("0 1 00000001 1\n") != 1:
            problems.append("missing beat did not FAIL")
        if run("0 1 00000001 1\n1 1 00000002 1\n2 1 00000003 1\n") != 1:
            problems.append("extra beat did not FAIL")
        if run("2 1 00000002 1\n1 1 00000001 1\n") != 1:
            problems.append("out-of-order cycles did not FAIL")
        if run("0 1 00000009 1\n1 1 00000008 1\n") != 1:
            problems.append("wrong-port data did not FAIL")
        log.unlink()
        if check_case(case, "run/out/dsw_di1.log", base) != 1:
            problems.append("missing log did not FAIL")
        write(log, good)
        if run(good, copied="0000ffff\n") != 1:
            problems.append("stale run/out reference did not FAIL")
        if run("0 1 00000001\n1 1 00000002 1\n") != 1:
            problems.append("truncated row did not FAIL")
        if run("0 1 00000001 1\nnope 1 00000002 1\n") != 1:
            problems.append("illegal cycle did not FAIL")
        if run("0 1 000000001 1\n1 1 00000002 1\n") != 1:
            problems.append("wide data did not FAIL")
        if run("0 1 00000001 0\n1 1 00000002 1\n") != 1:
            problems.append("vld without rdy did not FAIL")
        if run("5 1 00000001 1\n5 1 00000002 1\n") != 1:
            problems.append("same-cycle pair did not FAIL")

        waiting = "0 1 00000001 0\n"
        for parse, expected in (
            (load_commits, [(1, 1)]),
            (load_dsw_trace, [(0, 1, 1, 0), (1, 1, 1, 1)]),
        ):
            write(log, waiting + "1 1 00000001 1\n")
            if parse(log, allow_wait=True) != expected:
                problems.append(f"{parse.__name__}: stable wait parsed incorrectly")
            for tail, reason in (
                ("1 1 00000002 0\n2 1 00000001 1\n", "data changed"),
                ("1 1 00000002 1\n", "data changed"),
                ("1 0 00000001 1\n", "vld dropped"),
                ("", "unfinished handshake"),
            ):
                write(log, waiting + tail)
                try:
                    parse(log, allow_wait=True)
                except ValueError as error:
                    if reason not in str(error):
                        problems.append(f"{parse.__name__}: expected {reason}, got {error}")
                else:
                    problems.append(f"{parse.__name__}: accepted {reason}")

        if run("0 1 00000001 1\n2 1 00000002 1\n") != 0:
            problems.append("sparse log with all commits did not PASS reference comparison")
        try:
            load_dsw_trace(log)
        except ValueError as error:
            if "invalid cycle" not in str(error):
                problems.append(f"trace with missing cycle raised the wrong error: {error}")
        else:
            problems.append("trace with missing cycle did not FAIL")

    problems.append(expect_raise("same-cycle", "5 1 00000001 1\n5 1 00000002 1\n"))
    problems.append(expect_raise("wide", "0 1 100000001 1\n"))
    problems.append(expect_raise("handshake", "0 1 00000001 0\n"))
    problems.append(expect_raise("truncated", "0 1 00000001\n"))
    problems.append(expect_raise("cycle", "0 1 00000001 1\n-1 1 00000002 1\n"))
    problems.append(expect_raise("backwards", "2 1 00000001 1\n1 1 00000002 1\n"))
    problems = [item for item in problems if item]

    from run_all import archive_dsw  # noqa: E402

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        case = "neg_case"
        ref = base / "app" / case / "ref_out.hex"
        out = base / "run" / "out"
        log = out / "dsw_di1.log"
        write(ref, "00000001\n00000002\n")
        write(log, "0 1 00000001 1\n1 1 00000002 1\n2 1 00000003\n")
        archive_dsw(out)
        raw = (out / "raw" / "dsw_di1.log").read_bytes()
        if raw != log.read_bytes():
            problems.append("raw archive differs from the checker view")
        try:
            load_beats(log)
            problems.append("runner left a truncated tail that the parser accepted")
        except ValueError as exc:
            if "field count" not in str(exc):
                problems.append(f"truncated tail raised the wrong error: {exc}")
        if check_case(case, "run/out/dsw_di1.log", base) != 1:
            problems.append("two good beats plus a truncated tail did not FAIL after archive_dsw")
        write(log, "0 1 00000001 1\n1 1 00000002 1\n")
        archive_dsw(out)
        if check_case(case, "run/out/dsw_di1.log", base) != 0:
            problems.append("two good beats did not PASS after archive_dsw")

    from release_inputs import load_image_contract

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image = root / "run/in/prog.hex"
        write(image, "0\n")
        try:
            load_image_contract(ROOT / "app" / "aih05_reduce", image)
        except ValueError:
            pass
        else:
            problems.append("release_inputs accepted the wrong image for aih05_reduce")
        shutil.copyfile(ROOT / "app" / "aih05_reduce" / "aih05_reduce.hex", image)
        try:
            load_image_contract(ROOT / "app" / "aih05_reduce", image)
        except ValueError as exc:
            problems.append(f"release_inputs rejected the published aih05_reduce image: {exc}")

    if problems:
        print("NEGATIVE FAIL")
        print("\n".join(problems))
        return 1
    print("NEGATIVE PASS")
    print("covered: bad value, missing, extra, disorder, wrong port, missing log,")
    print("stale ref, truncated row, illegal cycle, wide word, incomplete handshake,")
    print("same-cycle pair, legal zero, truncated tail kept through runner and checker,")
    print("two clean beats after archive_dsw and frozen image SHA256 identity")
    print("stable and invalid waits on both readers, sparse commits versus continuous trace")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: test_bitmatch_negatives.py [run/log/<batch>]")
    sys.exit(main(Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else None))
