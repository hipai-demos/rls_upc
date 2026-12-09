#!/usr/bin/env python3
"""Counterexamples that call the real checker entry."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run(script: Path, env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=cwd or ROOT,
        env=env,
        text=True,
        capture_output=True,
    )


def main() -> int:
    problems = []
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "run" / "scripts") + os.pathsep + str(ROOT)

    import importlib.util

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        out = base / "run" / "out"
        write(out / "run_sim.log", "-case : cw03_l1_relu\n./hw/upc_rls_nw.vrl\n>> Simulation Start\n>> Simulation End\n")
        write(out / "dsw_do26.log", "10 1 04000410 1\n")
        write(out / "dsw_do27.log", "12 1 00000001 1\n")
        write(out / "dsw_do28.log", "12 1 00000011 1\n")
        write(out / "uctl_inst.log", "0 00000001\n")
        res = run(ROOT / "app" / "cw03_l1_relu" / "cw03_l1_relu_check.py", env, cwd=base)
        if res.returncode == 0:
            problems.append("cw03 incomplete 1-beat mock log unexpectedly passed")
        write(out / "dsw_do28.log", "12 1 00000011 1\n14 1 00000011\n")
        res = run(ROOT / "app" / "cw03_l1_relu" / "cw03_l1_relu_check.py", env, cwd=base)
        if res.returncode == 0:
            problems.append("cw03 truncated tail did not fail")
        write(out / "dsw_do28.log", "12 1 00000099 1\n")
        write(out / "dsw_di1.log", "12 1 00000011 1\n")
        res = run(ROOT / "app" / "cw03_l1_relu" / "cw03_l1_relu_check.py", env, cwd=base)
        if res.returncode == 0:
            problems.append("cw03 wrong-port data did not fail")

    spec = importlib.util.spec_from_file_location(
        "ah32_check", ROOT / "app" / "aih32_kv_page" / "ah32_kv_page_check.py"
    )
    ah32 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ah32)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "run" / "out"
        kv_page = root / "app" / "aih32_kv_page"
        write(kv_page / "ref_di1.hex", "00000004\n" * 16)
        write(kv_page / "ref_di9.hex", "04030201\n" * 16)
        old_argv = sys.argv
        write(out / "dsw_di1.log", "".join(f"{i} 1 00000004 1\n" for i in range(16)))
        sys.argv = ["ah32", str(root)]
        try:
            code = ah32.main()
        finally:
            sys.argv = old_argv
        if code == 0:
            problems.append("aih32 missing di9 passed")
        write(out / "dsw_di9.log", "".join(f"{i} 1 04030201 1\n" for i in range(16)))
        sys.argv = ["ah32", str(root)]
        try:
            code = ah32.main()
        finally:
            sys.argv = old_argv
        if code != 0:
            problems.append("aih32 both ports did not pass")
        write(out / "ref_di9.hex", "00000000\n" * 16)
        sys.argv = ["ah32", str(root)]
        try:
            code = ah32.main()
        finally:
            sys.argv = old_argv
        if code == 0:
            problems.append("aih32 stale copied reference passed")
        (out / "ref_di9.hex").unlink()
        write(out / "dsw_di1.log", "".join(f"{i} 1 00000004 1\n" for i in range(15)))
        sys.argv = ["ah32", str(root)]
        try:
            code = ah32.main()
        finally:
            sys.argv = old_argv
        if code == 0:
            problems.append("aih32 short di1 passed")

    spec = importlib.util.spec_from_file_location(
        "cm_check", ROOT / "app" / "coremark_full" / "coremark_full_check.py"
    )
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "dsw_do28.log"
        write(log, "1 1 00000001 1\n2 1 00000002\n")
        try:
            cm.read_commits(log, True)
            problems.append("coremark truncated row was accepted")
        except SystemExit as exc:
            if exc.code == 0:
                problems.append("coremark truncated row exited 0")
        write(log, "1 1 00000001 1\n")
        got = cm.read_commits(log, True)
        if got != [(1, 1)]:
            problems.append(f"coremark good row parsed as {got}")
        write(log, "1 1 00000001 0\n2 1 00000001 1\n")
        if cm.read_commits(log, True) != [(2, 1)]:
            problems.append("legal wait must count as one completed transfer")
        write(log, "1 1 00000001 1\n2 1 00000002 0\n")
        try:
            cm.read_commits(log, True)
        except SystemExit as exc:
            if exc.code != 1:
                problems.append(f"uncompleted wait exited {exc.code}")
        else:
            problems.append("uncompleted wait passed")

    if problems:
        print("CONTRACT FAIL")
        print("\n".join(problems))
        return 1
    print("CONTRACT PASS")
    print("cw03 good sample, mismatched address/data cycles, truncated tail, wrong port")
    print("aih32 missing port, both ports, short port")
    print("coremark truncated row and one legal beat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
