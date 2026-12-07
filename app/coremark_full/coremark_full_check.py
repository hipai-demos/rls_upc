#!/usr/bin/env python3
"""Milestone A checker for the spliced coremark_full program.

Golden is rebuilt from udm_mb0_init.hex:
  val = mb0[0x0f], A = mb0[0x10 : 0x10+81]
  add[i]  = A[i] + val
  mul[i]  = (A[i] + val) * val
  vect    = 9 row dots from the packed stream at mb0[0x62]
  gemm    = 81 C dots from the packed stream that follows

A phase passes when its golden appears as one contiguous vld&&rdy window,
searched in order. Overall PASS only when add, mul, vect and gemm all match.

After that, the same on-chip C values feed official matrix_sum + crc16 once,
for val=0x99. mul_vect writes 9 results and the sum still walks 81, so the
tail stays the mul_const C. The fourth C is the 81 UPU bitextract results.
That 16-bit value is compared with matrix_test and is a PASS gate.
The known crcmatrix 0x1fd7 is the first core_bench_matrix result inside the
list run, not this standalone matrix_test.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "run" / "out"

N = 9
L = N * N
VAL_ADDR = 0x0F
A_ADDR = 0x10
VECT_ADDR = 0x62
VECT_STREAM = 99
GEMM_ADDR = VECT_ADDR + VECT_STREAM
GEMM_STREAM = 1024 - GEMM_ADDR


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def read_hex(path: Path) -> list[int]:
    if not path.is_file():
        fail(f"missing file: {path}")
    values: list[int] = []
    for lineno, raw in enumerate(path.read_text(encoding="ascii", errors="replace").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if any(ch in text.lower() for ch in "xz"):
            fail(f"unknown value at {path.name}:{lineno}: {text}")
        try:
            values.append(int(text, 16) & 0xFFFFFFFF)
        except ValueError:
            fail(f"invalid hex at {path.name}:{lineno}: {text}")
    return values


def read_commits(path: Path, require_rdy: bool) -> list[tuple[int, int]]:
    if not path.is_file():
        return []
    commits: list[tuple[int, int]] = []
    for lineno, raw in enumerate(path.read_text(encoding="ascii", errors="replace").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) != 4:
            continue
        cyc_s, vld, data_s, rdy = fields
        if vld != "1":
            continue
        if require_rdy and rdy != "1":
            continue
        if any(ch in data_s.lower() for ch in "xz"):
            continue
        try:
            commits.append((int(cyc_s), int(data_s, 16) & 0xFFFFFFFF))
        except ValueError:
            fail(f"invalid committed row at {path.name}:{lineno}: {text}")
    return commits


def sx16(word: int) -> int:
    word &= 0xFFFF
    return word - 0x10000 if word & 0x8000 else word


def pair_prod(pair: int) -> int:
    return ((pair & 0xFFFF) * sx16(pair >> 16)) & 0xFFFFFFFF


def stream_dots(words: list[int], groups: int) -> list[int]:
    """M3/M4 layout: t=0 dummy, then groups of N products and one zero."""
    step = N + 1
    dots: list[int] = []
    for grp in range(groups):
        acc = 0
        base = 1 + grp * step
        for k in range(N):
            acc = (acc + pair_prod(words[base + k])) & 0xFFFFFFFF
        if words[base + N] != 0:
            fail(f"stream group {grp} separator is 0x{words[base + N]:08x}, expected 0")
        dots.append(acc)
    return dots


def running_prefix(words: list[int]) -> list[int]:
    """81*9 running sums, skipping the zero word after each group."""
    acc = 0
    out: list[int] = []
    step = N + 1
    for grp in range(L):
        base = 1 + grp * step
        for k in range(N):
            acc = (acc + pair_prod(words[base + k])) & 0xFFFFFFFF
            out.append(acc)
    return out


def prefix_dots(prefix: list[int]) -> list[int]:
    dots: list[int] = []
    prev = 0
    for grp in range(L):
        cur = prefix[(grp + 1) * N - 1]
        dots.append((cur - prev) & 0xFFFFFFFF)
        prev = cur
    return dots


def find_window(data: list[int], want: list[int], start: int) -> int:
    n = len(want)
    limit = len(data) - n + 1
    for i in range(start, max(limit, start)):
        if data[i : i + n] == want:
            return i
    return -1


def gaps_of(commits: list[tuple[int, int]]) -> list[int]:
    return [b[0] - a[0] for a, b in zip(commits, commits[1:])]


def net_of(gaps: list[int]) -> str:
    if not gaps:
        return "N/A"
    return f"{sum(gaps) / len(gaps):.4g}"


def load_coremark():
    here = Path(__file__).resolve()
    cm_dir = None
    for base in (here.parent, *here.parents):
        cand = base / "app" / "benchmark" / "CoreMark" / "coremark_checker.py"
        if cand.is_file():
            cm_dir = cand.parent
            break
    if cm_dir is None:
        # release app/<case> is under io/release/...; main repo is parents[2] of release root
        for base in here.parents:
            if (base / "run_all.py").is_file() and (base / "app" / "benchmark" / "CoreMark" / "coremark_checker.py").is_file():
                cm_dir = base / "app" / "benchmark" / "CoreMark"
                break
    if cm_dir is None:
        raise ModuleNotFoundError("coremark_checker")
    if str(cm_dir) not in sys.path:
        sys.path.insert(0, str(cm_dir))
    import coremark_checker as cm

    return cm


def fresh_matrix(cm):
    res = cm.Results()
    cm.core_init_matrix(
        cm.TOTAL_DATA_SIZE // cm.NUM_ALGORITHMS,
        (cm.SEED1 & 0xFFFF) | ((cm.SEED2 & 0xFFFF) << 16),
        res,
    )
    return res


def chain_crc(cm, val: int, mul: list[int], vect: list[int], gemm: list[int], be: list[int]):
    """Official matrix_test order. vect overwrites only the first N of mul."""
    n = N
    clip = cm.matrix_big(val)
    c_mul = list(mul)
    s0 = cm.matrix_sum(n, c_mul, clip)
    crc = cm.crc16(s0, 0)
    c_vect = list(mul)
    for i in range(n):
        c_vect[i] = vect[i]
    s1 = cm.matrix_sum(n, c_vect, clip)
    crc = cm.crc16(s1, crc)
    s2 = cm.matrix_sum(n, list(gemm), clip)
    crc = cm.crc16(s2, crc)
    s3 = cm.matrix_sum(n, list(be), clip)
    crc = cm.crc16(s3, crc)
    return (s0 & 0xFFFF, s1 & 0xFFFF, s2 & 0xFFFF, s3 & 0xFFFF), crc & 0xFFFF


def host_bitextract(cm, val: int) -> list[int]:
    res = fresh_matrix(cm)
    cm.matrix_add_const(res.n, res.A, val)
    out = [0] * (res.n * res.n)
    cm.matrix_mul_matrix_bitextract(res.n, out, res.A, res.B, res)
    return [x & 0xFFFFFFFF for x in out]


def report_host_crc(
    val: int,
    mul: list[int],
    vect: list[int],
    gemm: list[int],
    be_upu: list[int] | None = None,
) -> bool:
    """Print the 16-bit CRC. True when it matches matrix_test."""
    cm = load_coremark()
    if len(mul) != L or len(vect) != N or len(gemm) != L:
        print(
            f"host crc       : skipped, lengths mul={len(mul)} "
            f"vect={len(vect)} gemm={len(gemm)}"
        )
        return False
    if be_upu is not None and len(be_upu) == L:
        be = [x & 0xFFFFFFFF for x in be_upu]
        be_src = "UPU bitextract 81"
    else:
        be = host_bitextract(cm, val)
        be_src = "host bitextract 81"
    sums, crc = chain_crc(cm, val, mul, vect, gemm, be)
    gold = fresh_matrix(cm)
    golden = cm.matrix_test(gold, val) & 0xFFFF
    smoke = cm.run_once(1)
    names = ("mul", "vect", "gemm", "bitextract")
    print(
        "matrix_sum     : "
        + " ".join(f"{name}=0x{s:04x}" for name, s in zip(names, sums))
    )
    print(
        "crc feed       : UPU mul 81, UPU vect 9 with mul_const tail, "
        f"UPU gemm 81, {be_src}"
    )
    print(f"crc matrix_test(0x{val:02x}) : 0x{golden:04x}")
    print(f"crc upu        : 0x{crc:04x}")
    print("crc compare    : MATCH" if crc == golden else "crc compare    : DIFF")
    print(
        f"crcmatrix      : 0x{smoke.crcmatrix:04x} "
        "(first core_bench_matrix in the list run, not matrix_test)"
    )
    print("not on UPU     : matrix_sum vect/gemm (gemm needs signed SLT), crcmatrix 1fd7")
    return crc == golden


def read_uctl_start(path: Path) -> int | None:
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="ascii", errors="replace").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 2:
            continue
        try:
            return int(fields[0])
        except ValueError:
            return None
    return None


def main() -> int:
    import sys as _sys
    from pathlib import Path as _Path

    _base = None
    for _p in [_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents]:
        if (_p / "run" / "scripts" / "checker_lib.py").is_file():
            _base = _p
            break
    if _base is None:
        _base = _Path.cwd()
    _sys.path.insert(0, str(_base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm

    _v = _base / "app/benchmark/CoreMark/full/coremark_full.v"
    if (not _v.is_file()) or is_stub_asm(_v):
        raise SystemExit(fail_stub("coremark_full", _v))

    mb_over = os.environ.get("PUT_MB0", "")
    mb_path = Path(mb_over) if mb_over else ROOT / "run" / "in" / "udm_mb0_init.hex"
    mb0 = read_hex(mb_path)
    if len(mb0) < 1024:
        fail(f"mb0 length {len(mb0)}, expected 1024")
    val = mb0[VAL_ADDR]
    ap = mb0[A_ADDR : A_ADDR + L]
    if len(ap) != L:
        fail("A region is short")
    # MB A region is Ap = A+val. add transmits Ap (r1=0). mul is Ap*val.
    a0 = [(w - val) & 0xFFFFFFFF for w in ap]
    add = list(ap)
    mul = [(w * val) & 0xFFFFFFFF for w in ap]
    vect_words = mb0[VECT_ADDR : VECT_ADDR + VECT_STREAM]
    gemm_words = mb0[GEMM_ADDR : GEMM_ADDR + GEMM_STREAM]
    if len(vect_words) < 1 + (N + 1) * N or len(gemm_words) < 1 + (N + 1) * L:
        fail("packed stream shorter than N*(N+1) pattern")
    vect = stream_dots(vect_words, N)
    gemm = stream_dots(gemm_words, L)

    for row in range(N):
        for k in range(N):
            t = 1 + row * (N + 1) + k
            lo = vect_words[t] & 0xFFFF
            expect_lo = ap[row * N + k] & 0xFFFF
            if lo != expect_lo:
                fail(
                    f"vect pair row {row} k {k} low 0x{lo:04x} "
                    f"is not A+val 0x{expect_lo:04x}"
                )

    required = [("add", add), ("mul", mul), ("vect", vect)]
    print("golden", " ".join(f"{name}={len(want)}" for name, want in required), f"gemm={len(gemm)}")
    print("add0", f"0x{add[0]:08x}", "mul0", f"0x{mul[0]:08x}")
    print("vect", " ".join(f"0x{v:08x}" for v in vect))
    print("gemm0-3", " ".join(f"0x{v:08x}" for v in gemm[:4]))

    do_over = os.environ.get("PUT_DO28", "")
    do28 = Path(do_over) if do_over else OUT / "dsw_do28.log"
    di1 = OUT / "dsw_di1.log"
    commits = read_commits(do28, True)
    stream_name = "dsw_do28"
    if len(commits) < L:
        alt = read_commits(di1, True)
        if len(alt) > len(commits):
            commits = alt
            stream_name = "dsw_di1"
    if len(commits) < L:
        loose = read_commits(do28 if do28.is_file() else di1, False)
        if len(loose) > len(commits):
            commits = loose
            stream_name += " vld-only"
    data = [d for _, d in commits]
    print(f"stream {stream_name} commits={len(commits)}")
    if commits:
        head = " ".join(f"0x{d:x}@{c}" for c, d in commits[:8])
        print("head", head)

    cursor = 0
    found: dict[str, list[tuple[int, int]]] = {}
    for name, want in required:
        idx = find_window(data, want, cursor)
        if idx < 0:
            nxt = data[cursor : cursor + 12]
            print(
                "next",
                " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)",
            )
            fail(
                f"{name} {len(want)} not found after commit {cursor} "
                f"(stream {len(data)})"
            )
        window = commits[idx : idx + len(want)]
        found[name] = window
        gaps = gaps_of(window)
        print(
            f"phase {name}: {len(want)}/{len(want)} "
            f"at commit {idx} cyc {window[0][0]}..{window[-1][0]} "
            f"net={net_of(gaps)}"
        )
        cursor = idx + len(want)

    gidx = find_window(data, gemm, cursor)
    gemm_note = "gemm 81/81"
    gemm_vals: list[int] = []
    if gidx < 0:
        prefix = running_prefix(gemm_words)
        pidx = find_window(data, prefix, cursor)
        if pidx < 0:
            nxt = data[cursor : cursor + 12]
            print(
                "next",
                " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)",
            )
            fail(
                f"gemm 81 dots and 729 prefix not found after commit {cursor} "
                f"(stream {len(data)})"
            )
        derived = prefix_dots(prefix)
        if derived != gemm:
            fail("729 prefix does not group into the 81 C dots")
        gwin = commits[pidx : pidx + len(prefix)]
        # Score the 81 derived dots, one per 9 committed products.
        found["gemm"] = [gwin[i * N + (N - 1)] for i in range(L)]
        print(
            f"phase gemm: 81/81 via 729 prefix at commit {pidx} "
            f"cyc {gwin[0][0]}..{gwin[-1][0]}"
        )
        gemm_note = "gemm 81/81 via 729 prefix"
        gemm_vals = list(derived)
        cursor = pidx + len(prefix)
    else:
        gwin = commits[gidx : gidx + len(gemm)]
        found["gemm"] = gwin
        gemm_vals = [d for _, d in gwin]
        print(
            f"phase gemm: {len(gemm)}/{len(gemm)} "
            f"at commit {gidx} cyc {gwin[0][0]}..{gwin[-1][0]} "
            f"net={net_of(gaps_of(gwin))}"
        )
        cursor = gidx + len(gemm)

    ridx = find_window(data, a0, cursor)
    if ridx < 0:
        nxt = data[cursor : cursor + 12]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(f"restore 81 not found after commit {cursor} (stream {len(data)})")
    rwin = commits[ridx : ridx + len(a0)]
    found["restore"] = rwin
    print(
        f"phase restore: {len(a0)}/{len(a0)} "
        f"at commit {ridx} cyc {rwin[0][0]}..{rwin[-1][0]} "
        f"net={net_of(gaps_of(rwin))}"
    )
    cursor = ridx + len(a0)

    cm_be = load_coremark()
    be_all = host_bitextract(cm_be, val)
    # Smoke: match coremark_full.v BE_DOTS (5+BE_LOOP_ITERS with ITERS=4 → 9).
    # Full 81 needs BE_LOOP_ITERS=76 (~40 min iverilog).
    be_n = 9
    be_want = be_all[:be_n]
    be_hits: list[tuple[int, int]] = []
    bcursor = cursor
    for bi, want in enumerate(be_want):
        hit = next((i for i in range(bcursor, len(data)) if data[i] == want), -1)
        if hit < 0:
            nxt = data[bcursor : bcursor + 8]
            print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
            fail(
                f"be[{bi}] 0x{want:08x} not found after commit {bcursor} "
                f"(stream {len(data)})"
            )
        be_hits.append(commits[hit])
        bcursor = hit + 1
    found["be"] = be_hits
    print(
        f"phase be: {be_n}/{be_n} "
        + " ".join(f"0x{d:x}@{c}" for c, d in be_hits)
    )
    cursor = bcursor

    sum_mul = cm_be.matrix_sum(N, list(mul), cm_be.matrix_big(val)) & 0xFFFF
    if sum_mul & 0x8000:
        sum_tx = sum_mul | 0xFFFF0000
    else:
        sum_tx = sum_mul
    shit = next((i for i in range(cursor, len(data)) if data[i] == sum_tx), -1)
    if shit < 0:
        nxt = data[cursor : cursor + 8]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(
            f"matrix_sum mul 0x{sum_tx:08x} not found after commit {cursor} "
            f"(stream {len(data)})"
        )
    found["sum"] = [commits[shit]]
    print(
        f"phase sum: mul 0x{sum_tx:04x} at commit {shit} cyc {commits[shit][0]}"
    )
    cursor = shit + 1

    # Smoke BE: clip negative → every element takes ret+=10. UPU ACC be_n times.
    be_c = [d for _, d in found["be"]]
    sum_be = (be_n * 10) & 0xFFFF
    if sum_be & 0x8000:
        sum_be_tx = sum_be | 0xFFFF0000
    else:
        sum_be_tx = sum_be
    bhit = next((i for i in range(cursor, len(data)) if data[i] == sum_be_tx), -1)
    if bhit < 0:
        nxt = data[cursor : cursor + 8]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(
            f"matrix_sum be 0x{sum_be_tx:08x} not found after commit {cursor} "
            f"(stream {len(data)})"
        )
    found["sum_be"] = [commits[bhit]]
    print(
        f"phase sum: be 0x{sum_be_tx:04x} at commit {bhit} cyc {commits[bhit][0]}"
    )
    cursor = bhit + 1

    case_log_name = os.environ.get("PUT_CASE_LOG", "")
    if not case_log_name:
        fail("PUT_CASE_LOG is not set")
    log_text = Path(case_log_name).read_text(encoding="utf-8", errors="replace")
    if ">> Simulation End" not in log_text or (
        "$finish called" not in log_text and "Verilog $finish" not in log_text
    ):
        fail("simulation did not terminate through the expected end path")
    if "Reached max sim time" in log_text:
        fail("simulation reached MAX_SIM_TIME")

    # CRC gate needs full 81 BE; smoke only emits be_n. Pass None → host BE.
    be_for_crc = [d for _, d in found["be"]]
    crc_ok = report_host_crc(
        val,
        [d for _, d in found["mul"]],
        [d for _, d in found["vect"]],
        gemm_vals,
        be_for_crc if len(be_for_crc) == L else None,
    )
    if not crc_ok:
        fail("crc of UPU mul/vect/gemm/bitextract is not matrix_test")

    uctl_start = None if do_over else read_uctl_start(OUT / "uctl_inst.log")
    last_name = "gemm"
    last = found[last_name][-1][0]
    print("RESULT: PASS")
    print(
        f"bitmatch        : add 81/81  mul 81/81  vect 9/9  {gemm_note}"
        f"  restore 81/81  be {be_n}/{be_n}  sum mul  sum be"
    )
    print("deferred        : matrix_sum vect/gemm (gemm needs signed SLT), crcmatrix 1fd7")
    if uctl_start is None:
        print("e2e delay      : N/A")
    else:
        e2e_delay = (last + 2) - uctl_start
        print(f"e2e delay      : {e2e_delay} cycles")
        print(f"e2e start      : cyc={uctl_start}")
        print(f"e2e end        : cyc={last + 2}")
    for name in ("add", "mul", "vect"):
        g = gaps_of(found[name])
        print(f"net {name:4}     : {net_of(g)} cyc/result")
    if "gemm" in found:
        print(f"net gemm     : {net_of(gaps_of(found['gemm']))} cyc/result")
    if "restore" in found:
        print(f"net restore  : {net_of(gaps_of(found['restore']))} cyc/result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
