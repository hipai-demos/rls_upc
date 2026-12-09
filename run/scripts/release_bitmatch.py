#!/usr/bin/env python3
"""Read release references and DSW commits, then compare declared outputs."""
from __future__ import annotations

from collections.abc import Iterator
import os
import sys
from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "run_all.py").is_file() and (candidate / "run").is_dir():
            return candidate
    return Path.cwd()


def checker_report_path(case_report: Path) -> Path:
    sim_log = os.environ.get("PUT_CASE_LOG")
    if sim_log:
        return Path(sim_log).resolve().parent / case_report.name
    return case_report


def load_ref(path: Path) -> list[int]:
    words = []
    for lineno, line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        for token in line.partition("#")[0].split():
            words.append(_word(token, f"{path.name}:{lineno} reference"))
    return words


def _word(token: str, label: str) -> int:
    body = token[2:] if token.lower().startswith("0x") else token
    if not 1 <= len(body) <= 8 or any(ch not in "0123456789abcdefABCDEF" for ch in body):
        raise ValueError(f"{label} is not a 32-bit hex word")
    return int(body, 16)


def dsw_rows(
    path: Path, *, contiguous: bool = False, legacy: bool = False,
) -> Iterator[tuple[int, int, int, int | None, int]]:
    """Validate port log records and yield line number and cycle/vld/data/rdy."""
    previous = -1
    data_first = None
    with path.open(encoding="ascii") as handle:
        for lineno, line in enumerate(handle, 1):
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0].startswith("#"):
                if fields[1:5] == ["cyc", "data", "vld", "rdy"]:
                    if not legacy:
                        raise ValueError(f"{path.name}:{lineno} unexpected legacy column order")
                    data_first = True
                elif fields[1:5] == ["cyc", "vld", "data", "rdy"]:
                    data_first = False
                continue
            if len(fields) != 4:
                raise ValueError(f"{path.name}:{lineno} field count {len(fields)}")
            cycle_tok, first, second, ready = fields
            if not cycle_tok.isdigit():
                raise ValueError(f"{path.name}:{lineno} cycle {cycle_tok}")
            cycle = int(cycle_tok)
            if cycle <= previous or (contiguous and cycle != previous + 1):
                raise ValueError(f"{path.name}:{lineno} invalid cycle {cycle} after {previous}")
            previous = cycle
            old_order = data_first if data_first is not None else legacy and first not in ("0", "1")
            valid, data = (second, first) if old_order else (first, second)
            if valid not in ("0", "1") or ready not in ("0", "1"):
                raise ValueError(f"{path.name}:{lineno} handshake {valid}/{ready}")
            if valid == "0" and set(data.lower()) & {"x", "z"} and not data.lower().startswith("0x"):
                if not 1 <= len(data) <= 8 or not set(data.lower()) <= set("0123456789abcdefxz"):
                    raise ValueError(f"{path.name}:{lineno} invalid idle word")
                value = None
            else:
                value = _word(data, f"{path.name}:{lineno} data")
            yield lineno, cycle, int(valid), value, int(ready)
    if contiguous and previous < 0:
        raise ValueError(f"{path.name}: empty cycle trace")


def _handshake_rows(
    path: Path, *, contiguous: bool, legacy: bool, allow_wait: bool,
) -> Iterator[tuple[int, int, int | None, int]]:
    pending: tuple[int, int] | None = None
    for lineno, cycle, valid, value, ready in dsw_rows(path, contiguous=contiguous, legacy=legacy):
        if pending is not None:
            if not valid:
                raise ValueError(f"{path.name}:{lineno} vld dropped before handshake")
            if pending[1] != value:
                raise ValueError(f"{path.name}:{lineno} data changed before handshake")
        if valid and not ready:
            if not allow_wait:
                raise ValueError(f"{path.name}:{lineno} vld without rdy")
            if pending is None:
                pending = lineno, value
        else:
            pending = None
        yield cycle, valid, value, ready
    if pending is not None:
        raise ValueError(f"{path.name}:{pending[0]} unfinished handshake")


def load_dsw_trace(
    path: Path, *, legacy: bool = False, allow_wait: bool = False,
) -> list[tuple[int, int, int | None, int]]:
    """Read a handshake trace with every cycle from zero through the last row."""
    return list(_handshake_rows(path, contiguous=True, legacy=legacy, allow_wait=allow_wait))


def load_commits(path: Path, *, allow_wait: bool = False) -> list[tuple[int, int]]:
    """Read completed handshakes in order, allowing gaps in the cycle numbers."""
    return [
        (cycle, value)
        for cycle, valid, value, ready in _handshake_rows(
            path, contiguous=False, legacy=False, allow_wait=allow_wait,
        )
        if valid and ready
    ]


def load_beats(path: Path) -> list[int]:
    return [value for _, value in load_commits(path)]


def load_case_ref(
    root: Path, case: str, filename: str = "ref_out.hex", *, out_dir: Path | None = None,
) -> list[int]:
    published = root / "app" / case / filename
    copied = (out_dir if out_dir is not None else root / "run" / "out") / filename
    if copied.is_file() and copied.read_bytes() != published.read_bytes():
        raise ValueError(f"run/out/{filename} does not match this case")
    expected = load_ref(published)
    if not expected:
        raise ValueError(f"{published} is empty")
    return expected


def _fail(reason: str, *, verdict: bool) -> int:
    if verdict:
        print(f"reason: {reason}")
        print("=== SUMMARY ===")
        print("RESULT        : FAIL")
    else:
        print(f"diagnosis: {reason}")
        print("=== DIAGNOSIS ===")
        print("diagnosis is not the acceptance result")
    return 1


# Concurrent result streams share a UPT. Charge each measured stream only its
# declared compute and address cores. Keys are the release case and monitor.
_STREAM_UPUS = {
    ("aih32_kv_page", "dsw_di1.log"): ((0, 0),),          # POPC
    ("aih32_kv_page", "dsw_di9.log"): ((0, 4),),          # PRMT
    ("l1_compute_upc", "dsw_di0.log"): tuple((0, i) for i in range(4)),  # timed UPT0 copy
    ("l1_all", "dsw_do28.log"): tuple((0, i) for i in range(4)),
    ("l1_all", "dsw_di9.log"): ((0, 4), (0, 5)),
    ("l1_branch1_0", "dsw_di1.log"): ((0, 0), (0, 1)),  # compute + MRA
    ("l1_branch1_0", "dsw_di9.log"): ((0, 4), (0, 5)),
}


def stream_upus(case: str, port: str):
    return _STREAM_UPUS.get((case, port))


def check_streams(
    case: str,
    streams: tuple[tuple[str, str, str], ...],
    root: Path | None = None,
    *,
    input_num: int | None = None,
    verdict: bool = True,
    allow_wait: bool = False,
    ref_override: Path | None = None,
    uctl_log: Path | None = None,
    show_perf: bool = True,
) -> int:
    """Each stream declares a label, a case reference file and a log path."""
    base = root or repo_root()
    print("=================================== ")
    print(f"case: {case}")
    print(f"root: {base}")
    expected_count = observed_count = match = mismatch = extra = missing = 0
    performance = []
    try:
        for label, ref_name, log_rel in streams:
            path = base / log_rel
            expect = load_case_ref(base, case, ref_name) if ref_override is None else load_ref(ref_override)
            beats = load_commits(path, allow_wait=allow_wait)
            got = [value for _, value in beats]
            matched = sum(want == actual for want, actual in zip(expect, got))
            incorrect = min(len(expect), len(got)) - matched
            expected_count += len(expect)
            observed_count += len(got)
            match += matched
            mismatch += incorrect
            extra += max(0, len(got) - len(expect))
            missing += max(0, len(expect) - len(got))
            print(f"{label}: {path.name} vs {ref_name}: {matched}/{len(expect)} matched, {len(got)} observed")
            shown = 0
            for index, (want, actual) in enumerate(zip(expect, got)):
                if want != actual and shown < 8:
                    print(f"  [{index}] exp=0x{want:08x} got=0x{actual:08x}")
                    shown += 1
            performance.append((label, path, len(expect)))
            if uctl_log is not None and show_perf:
                report_reference_timing(path, beats, uctl_log, input_num or len(expect))
    except (OSError, ValueError) as error:
        return _fail(str(error), verdict=verdict)
    passed = expected_count > 0 and mismatch == extra == missing == 0
    print("=== SUMMARY ===" if verdict else "=== DIAGNOSIS ===")
    print(f"input num      : {expected_count if input_num is None else input_num}")
    print(f"output num     : {observed_count}")
    print(f"compared words : {expected_count}")
    print(f"bit_match     : {match}")
    print(f"bit_mismatch  : {mismatch}")
    print(f"extra_beats   : {extra}")
    print(f"missing_beats : {missing}")
    if verdict:
        print(f"RESULT        : {'PASS' if passed else 'FAIL'}")
    print("=================================== ")
    if passed and verdict and show_perf and uctl_log is None:
        sys.path.insert(0, str(base / "run" / "scripts"))
        from checker_lib import report_dsw_performance

        for label, path, count in performance:
            report_dsw_performance(
                label, path, input_num=count if input_num is None else input_num,
                base=base, max_beats=count, used_upus=stream_upus(case, path.name),
            )
    return 0 if passed else 1


def check_case(case: str, log_rel: str, root: Path | None = None, *, verdict: bool = True) -> int:
    label = f"{Path(log_rel).name} / ref_out.hex"
    return check_streams(case, ((label, "ref_out.hex", log_rel),), root, verdict=verdict)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: release_bitmatch.py <case> <log-relative-to-root> [root]")
        return 2
    root = Path(argv[2]).resolve() if len(argv) > 2 else None
    return check_case(argv[0], argv[1], root)


def report_reference_timing(path: Path, beats, uctl_log: Path, input_num: int) -> None:
    from checker_lib import read_text_clean

    rows = (line.split() for line in read_text_clean(uctl_log).splitlines())
    start = next((int(row[0]) for row in rows if len(row) >= 2 and not row[0].startswith("#")), None)
    if start is None:
        raise ValueError(f"{uctl_log}: no UCTL instruction line found")
    print(f"=== PERFORMANCE ({path.name}) ===")
    print(f"input num      : {input_num}")
    if len(beats) > 1:
        net = (beats[-1][0] - beats[0][0]) / (len(beats) - 1)
        print(f"net throughput : {net:.4g} cyc/result")
    print(f"e2e start      : cyc={start}")
    if beats:
        end = beats[-1][0] + 2
        print(f"e2e end        : cyc={end}")
        print(f"e2e delay      : {end - start} cycles")
        print(f"e2e throughput : {(end - start) / input_num:.4g} cyc/input")


def check_reference_cli(
    checker: str, streams: tuple[tuple[str, str, str], ...], *, stub_path: str, input_num: int,
) -> int:
    """Keep the historical CaseWorld CLI for a single declared stream."""
    import argparse

    from checker_lib import fail_stub, is_stub_asm

    case = Path(checker).resolve().parent.name
    (label, reference, default_log), = streams
    parser = argparse.ArgumentParser(description=f"{case} reference vs DSW")
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--ref0", type=Path)
    parser.add_argument("--log0", default=default_log)
    parser.add_argument("--uctl-log", default="run/out/uctl_inst.log")
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--cend", action="store_true")
    args = parser.parse_args()
    base = args.root.resolve() if args.root else repo_root(Path(checker))
    vpath = base / stub_path
    if vpath.is_file() and is_stub_asm(vpath):
        return fail_stub(case, vpath)
    port = base / args.log0
    uctl = base / args.uctl_log
    ref_override = None if args.ref0 in (None, Path("run/out") / reference) else base / args.ref0
    if not (args.perf or args.cend):
        return check_streams(
            case, ((label, reference, args.log0),), base, input_num=input_num,
            allow_wait=True, ref_override=ref_override, uctl_log=uctl, show_perf=not args.no_perf,
        )
    try:
        beats = load_commits(port, allow_wait=True)
        if args.cend:
            print(f"{case} CEND/FILL/EMPT")
            print(f"__in_len = {input_num}")
            print(f"{port.name} committed: {len(beats)}/{input_num}")
            print(f"  UPU0 FILL=0 EMPT=13 CEND={input_num + 13}")
            print(f"  UCTL FILL=0 EMPT=17 CEND={input_num + 17}")
        else:
            report_reference_timing(port, beats, uctl, input_num)
    except (OSError, ValueError) as error:
        return _fail(str(error), verdict=False)
    return 0
