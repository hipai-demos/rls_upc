#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke golden for official CoreMark 1.0, 2K performance run.

Faithful port of io/ref_sw/coremark (list, matrix, state, CRC).
Algorithm CRCs do not depend on the iteration count. crcfinal does.
Smoke default is 1 iteration. A short multi-iteration pass checks that
the three algorithm CRCs stay put while crcfinal moves.

This is not an EEMBC score. A score needs a timed run of at least 10 seconds.
"""

from __future__ import annotations

import sys

TOTAL_DATA_SIZE = 2000
NUM_ALGORITHMS = 3
SEED1 = 0
SEED2 = 0
SEED3 = 0x66
SMOKE_ITERS = 1
EXTRA_ITERS = 3

# 2K performance, known_id 3. crcfinal below is the 1-iteration value.
KNOWN = {
    "seed": 0xE9F5,
    "list": 0xE714,
    "matrix": 0x1FD7,
    "state": 0x8E3A,
    "final_1": 0xE714,
    "final_3": 0x2E87,
}

INTPAT = [b"5012", b"1234", b"-874", b"+122"]
FLOATPAT = [b"35.54400", b".1234500", b"-110.700", b"+0.64400"]
SCIPAT = [b"5.500e+3", b"-.123e-2", b"-87e+832", b"+0.6e-12"]
ERRPAT = [b"T0.3e-1F", b"-T.T++Tq", b"1T3.4e4z", b"34.0e-T^"]


def s16(x: int) -> int:
    x &= 0xFFFF
    if x >= 0x8000:
        x -= 0x10000
    return x


def u16(x: int) -> int:
    return x & 0xFFFF


def s32(x: int) -> int:
    x &= 0xFFFFFFFF
    if x >= 0x80000000:
        x -= 0x100000000
    return x


def crcu8(data: int, crc: int) -> int:
    data &= 0xFF
    crc &= 0xFFFF
    for _ in range(8):
        x16 = (data & 1) ^ (crc & 1)
        data >>= 1
        if x16 == 1:
            crc ^= 0x4002
            carry = 1
        else:
            carry = 0
        crc >>= 1
        if carry:
            crc |= 0x8000
        else:
            crc &= 0x7FFF
        crc &= 0xFFFF
    return crc


def crcu16(newval: int, crc: int) -> int:
    newval = u16(newval)
    crc = crcu8(newval & 0xFF, crc)
    crc = crcu8((newval >> 8) & 0xFF, crc)
    return crc


def crc16(newval: int, crc: int) -> int:
    return crcu16(newval, crc)


def crcu32(newval: int, crc: int) -> int:
    newval &= 0xFFFFFFFF
    crc = crc16(s16(newval & 0xFFFF), crc)
    crc = crc16(s16((newval >> 16) & 0xFFFF), crc)
    return crc


def bit_extract(x: int, frm: int, to: int) -> int:
    mask = (~(0xFFFFFFFF << to)) & 0xFFFFFFFF
    return (s32(x) >> frm) & mask


def matrix_clip(x: int, use_byte: int) -> int:
    if use_byte:
        return x & 0xFF
    return x & 0xFFFF


def matrix_big(x: int) -> int:
    return s16(0xF000 | (x & 0xFFFF))


class Data:
    def __init__(self) -> None:
        self.data16 = 0
        self.idx = 0


class Node:
    def __init__(self) -> None:
        self.next: Node | None = None
        self.info: Data | None = None


class Results:
    def __init__(self) -> None:
        self.crc = 0
        self.crclist = 0
        self.crcmatrix = 0
        self.crcstate = 0
        self.seed1 = SEED1
        self.seed2 = SEED2
        self.seed3 = SEED3
        self.size = 0
        self.list: Node | None = None
        self.n = 0
        self.A: list[int] = []
        self.B: list[int] = []
        self.C: list[int] = []
        self.state = bytearray()
        self.matrix_calls = 0
        self.state_calls = 0
        self.macs = 0
        self.finds = 0
        self.reverses = 0


def matrix_add_const(n: int, a: list[int], val: int) -> None:
    val = s16(val)
    for i in range(n * n):
        a[i] = s16(a[i] + val)


def matrix_mul_const(n: int, c: list[int], a: list[int], val: int, res: Results) -> None:
    val = s32(s16(val))
    for i in range(n * n):
        c[i] = s32(s32(a[i]) * val)
        res.macs += 1


def matrix_mul_vect(n: int, c: list[int], a: list[int], b: list[int], res: Results) -> None:
    for i in range(n):
        acc = 0
        for j in range(n):
            acc = s32(acc + s32(a[i * n + j]) * s32(b[j]))
            res.macs += 1
        c[i] = acc


def matrix_mul_matrix(n: int, c: list[int], a: list[int], b: list[int], res: Results) -> None:
    for i in range(n):
        for j in range(n):
            acc = 0
            for k in range(n):
                acc = s32(acc + s32(a[i * n + k]) * s32(b[k * n + j]))
                res.macs += 1
            c[i * n + j] = acc


def matrix_mul_matrix_bitextract(
    n: int, c: list[int], a: list[int], b: list[int], res: Results
) -> None:
    for i in range(n):
        for j in range(n):
            acc = 0
            for k in range(n):
                tmp = s32(s32(a[i * n + k]) * s32(b[k * n + j]))
                acc = s32(acc + bit_extract(tmp, 2, 4) * bit_extract(tmp, 5, 7))
                res.macs += 1
            c[i * n + j] = acc


def matrix_sum(n: int, c: list[int], clipval: int) -> int:
    tmp = 0
    prev = 0
    ret = 0
    clipval = s16(clipval)
    for i in range(n * n):
        cur = s32(c[i])
        tmp = s32(tmp + cur)
        if tmp > clipval:
            ret = s16(ret + 10)
            tmp = 0
        else:
            ret = s16(ret + (1 if cur > prev else 0))
        prev = cur
    return ret


def matrix_test(res: Results, val: int) -> int:
    n = res.n
    a, b, c = res.A, res.B, res.C
    val = s16(val)
    clipval = matrix_big(val)
    matrix_add_const(n, a, val)
    matrix_mul_const(n, c, a, val, res)
    crc = crc16(matrix_sum(n, c, clipval), 0)
    matrix_mul_vect(n, c, a, b, res)
    crc = crc16(matrix_sum(n, c, clipval), crc)
    matrix_mul_matrix(n, c, a, b, res)
    crc = crc16(matrix_sum(n, c, clipval), crc)
    matrix_mul_matrix_bitextract(n, c, a, b, res)
    crc = crc16(matrix_sum(n, c, clipval), crc)
    matrix_add_const(n, a, s16(-val))
    return s16(crc)


def core_init_matrix(blksize: int, seed: int, res: Results) -> None:
    if seed == 0:
        seed = 1
    i = 0
    j = 0
    while j < blksize:
        i += 1
        j = i * i * 2 * 4
    n = i - 1
    a = [0] * (n * n)
    b = [0] * (n * n)
    order = 1
    for r in range(n):
        for col in range(n):
            seed = (order * seed) % 65536
            val = matrix_clip(seed + order, 0)
            b[r * n + col] = s16(val)
            val = matrix_clip(val + order, 1)
            a[r * n + col] = s16(val)
            order += 1
    res.n = n
    res.A = a
    res.B = b
    res.C = [0] * (n * n)


def ee_isdigit(c: int) -> bool:
    return 48 <= c <= 57


def core_init_state(size: int, seed: int) -> bytearray:
    buf = b""
    total = 0
    nxt = 0
    p = bytearray(size)
    size -= 1
    while (total + nxt + 1) < size:
        if nxt > 0:
            for i in range(nxt):
                p[total + i] = buf[i]
            p[total + nxt] = ord(",")
            total += nxt + 1
        seed += 1
        kind = seed & 0x7
        slot = (seed >> 3) & 0x3
        if kind <= 2:
            buf = INTPAT[slot]
            nxt = 4
        elif kind <= 4:
            buf = FLOATPAT[slot]
            nxt = 8
        elif kind <= 6:
            buf = SCIPAT[slot]
            nxt = 8
        else:
            buf = ERRPAT[slot]
            nxt = 8
    size += 1
    while total < size:
        p[total] = 0
        total += 1
    return p


# core_state_e in coremark.h. Count arrays are indexed by these values.
CORE_START = 0
CORE_INVALID = 1
CORE_S1 = 2
CORE_S2 = 3
CORE_INT = 4
CORE_FLOAT = 5
CORE_EXPONENT = 6
CORE_SCIENTIFIC = 7
NUM_CORE_STATES = 8


def core_state_transition(buf: bytearray, pos: int, counts: list[int]) -> tuple[int, int]:
    state = CORE_START
    while pos < len(buf) and buf[pos] != 0 and state != CORE_INVALID:
        sym = buf[pos]
        if sym == ord(","):
            pos += 1
            break
        if state == CORE_START:
            if ee_isdigit(sym):
                state = CORE_INT
            elif sym in (ord("+"), ord("-")):
                state = CORE_S1
            elif sym == ord("."):
                state = CORE_FLOAT
            else:
                state = CORE_INVALID
                counts[CORE_INVALID] += 1
            counts[CORE_START] += 1
        elif state == CORE_S1:
            if ee_isdigit(sym):
                state = CORE_INT
            elif sym == ord("."):
                state = CORE_FLOAT
            else:
                state = CORE_INVALID
            counts[CORE_S1] += 1
        elif state == CORE_INT:
            if sym == ord("."):
                state = CORE_FLOAT
                counts[CORE_INT] += 1
            elif not ee_isdigit(sym):
                state = CORE_INVALID
                counts[CORE_INT] += 1
        elif state == CORE_FLOAT:
            if sym in (ord("E"), ord("e")):
                state = CORE_S2
                counts[CORE_FLOAT] += 1
            elif not ee_isdigit(sym):
                state = CORE_INVALID
                counts[CORE_FLOAT] += 1
        elif state == CORE_S2:
            if sym in (ord("+"), ord("-")):
                state = CORE_EXPONENT
                counts[CORE_S2] += 1
            else:
                state = CORE_INVALID
                counts[CORE_S2] += 1
        elif state == CORE_EXPONENT:
            if ee_isdigit(sym):
                state = CORE_SCIENTIFIC
                counts[CORE_EXPONENT] += 1
            else:
                state = CORE_INVALID
                counts[CORE_EXPONENT] += 1
        elif state == CORE_SCIENTIFIC:
            if not ee_isdigit(sym):
                state = CORE_INVALID
                counts[CORE_INVALID] += 1
        pos += 1
    return state, pos


def core_bench_state(res: Results, step: int, crc: int) -> int:
    res.state_calls += 1
    blk = res.state
    final_counts = [0] * NUM_CORE_STATES
    track_counts = [0] * NUM_CORE_STATES
    pos = 0
    while pos < len(blk) and blk[pos] != 0:
        fstate, pos = core_state_transition(blk, pos, track_counts)
        final_counts[fstate] += 1
    p = 0
    step = step & 0xFFFF
    seed1 = res.seed1 & 0xFF
    limit = res.size
    while p < limit:
        if blk[p] != ord(","):
            blk[p] ^= seed1
        p += step
    pos = 0
    while pos < len(blk) and blk[pos] != 0:
        fstate, pos = core_state_transition(blk, pos, track_counts)
        final_counts[fstate] += 1
    p = 0
    seed2 = res.seed2 & 0xFF
    while p < limit:
        if blk[p] != ord(","):
            blk[p] ^= seed2
        p += step
    for i in range(NUM_CORE_STATES):
        crc = crcu32(final_counts[i], crc)
        crc = crcu32(track_counts[i], crc)
    return crc


def core_bench_matrix(res: Results, seed: int, crc: int) -> int:
    res.matrix_calls += 1
    inner = matrix_test(res, seed)
    return crc16(inner, crc)


def calc_func(item: Data, res: Results) -> int:
    data = s16(item.data16)
    if (data >> 7) & 1:
        return data & 0x007F
    flag = data & 0x7
    dtype = (data >> 3) & 0xF
    dtype = s16(dtype | (dtype << 4))
    if flag == 0:
        if dtype < 0x22:
            dtype = 0x22
        retval = core_bench_state(res, dtype, res.crc)
        if res.crcstate == 0:
            res.crcstate = retval
    elif flag == 1:
        retval = core_bench_matrix(res, dtype, res.crc)
        if res.crcmatrix == 0:
            res.crcmatrix = retval
    else:
        retval = data
    res.crc = crcu16(retval, res.crc)
    retval &= 0x007F
    item.data16 = s16((data & 0xFF00) | 0x0080 | retval)
    return retval


def cmp_complex(a: Data, b: Data, res: Results) -> int:
    return calc_func(a, res) - calc_func(b, res)


def cmp_idx(a: Data, b: Data, res: Results | None) -> int:
    if res is None:
        a.data16 = s16((s16(a.data16) & 0xFF00) | (0x00FF & (s16(a.data16) >> 8)))
        b.data16 = s16((s16(b.data16) & 0xFF00) | (0x00FF & (s16(b.data16) >> 8)))
    return s16(a.idx) - s16(b.idx)


def core_list_insert(insert_point: Node, info: Data, pool_h: list[Node], pool_d: list[Data], h: int, d: int, h_end: int, d_end: int) -> tuple[int, int]:
    if (h + 1) >= h_end or (d + 1) >= d_end:
        return h, d
    newitem = pool_h[h]
    h += 1
    newitem.next = insert_point.next
    insert_point.next = newitem
    newitem.info = pool_d[d]
    d += 1
    newitem.info.data16 = s16(info.data16)
    newitem.info.idx = s16(info.idx)
    return h, d


def core_list_init(blksize: int, seed: int) -> Node:
    per_item = 16 + 4
    size = (blksize // per_item) - 2
    heads = [Node() for _ in range(size)]
    datas = [Data() for _ in range(size)]
    h = 0
    d = 0
    lst = heads[0]
    h = 1
    lst.info = datas[0]
    d = 1
    lst.info.idx = 0
    lst.info.data16 = s16(0x8080)
    info = Data()
    info.idx = s16(0x7FFF)
    info.data16 = s16(0xFFFF)
    h, d = core_list_insert(lst, info, heads, datas, h, d, size, size)
    for i in range(size):
        datpat = (u16(seed) ^ i) & 0xF
        dat = (datpat << 3) | (i & 0x7)
        info.data16 = s16((dat << 8) | dat)
        info.idx = 0
        h, d = core_list_insert(lst, info, heads, datas, h, d, size, size)
    finder = lst.next
    i = 1
    assert finder is not None and finder.info is not None
    while finder.next is not None:
        assert finder.info is not None
        if i < size // 5:
            finder.info.idx = s16(i)
            i += 1
        else:
            pat = u16(i ^ seed)
            i += 1
            finder.info.idx = s16(0x3FFF & (((i & 0x07) << 8) | pat))
        finder = finder.next
    return core_list_mergesort(lst, cmp_idx, None)


def core_list_remove(item: Node) -> Node:
    assert item.next is not None and item.info is not None and item.next.info is not None
    ret = item.next
    item.info, ret.info = ret.info, item.info
    item.next = item.next.next
    ret.next = None
    return ret


def core_list_undo_remove(item_removed: Node, item_modified: Node) -> Node:
    assert item_removed.info is not None and item_modified.info is not None
    item_removed.info, item_modified.info = item_modified.info, item_removed.info
    item_removed.next = item_modified.next
    item_modified.next = item_removed
    return item_removed


def core_list_find(lst: Node | None, info: Data) -> Node | None:
    if s16(info.idx) >= 0:
        while lst is not None and s16(lst.info.idx) != s16(info.idx):  # type: ignore[union-attr]
            lst = lst.next
        return lst
    want = info.data16 & 0xFF
    while lst is not None and (s16(lst.info.data16) & 0xFF) != want:  # type: ignore[union-attr]
        lst = lst.next
    return lst


def core_list_reverse(lst: Node | None) -> Node | None:
    nxt = None
    while lst is not None:
        tmp = lst.next
        lst.next = nxt
        nxt = lst
        lst = tmp
    return nxt


def core_list_mergesort(lst: Node | None, cmp, res: Results | None) -> Node:
    insize = 1
    while True:
        p = lst
        lst = None
        tail = None
        nmerges = 0
        while p is not None:
            nmerges += 1
            q = p
            psize = 0
            for _ in range(insize):
                psize += 1
                q = q.next
                if q is None:
                    break
            qsize = insize
            while psize > 0 or (qsize > 0 and q is not None):
                if psize == 0:
                    e = q
                    assert e is not None
                    q = q.next
                    qsize -= 1
                elif qsize == 0 or q is None:
                    e = p
                    assert e is not None
                    p = p.next
                    psize -= 1
                elif cmp(p.info, q.info, res) <= 0:
                    e = p
                    assert e is not None
                    p = p.next
                    psize -= 1
                else:
                    e = q
                    assert e is not None
                    q = q.next
                    qsize -= 1
                if tail is not None:
                    tail.next = e
                else:
                    lst = e
                tail = e
            p = q
        assert tail is not None
        tail.next = None
        if nmerges <= 1:
            assert lst is not None
            return lst
        insize *= 2


def core_bench_list(res: Results, finder_idx: int) -> int:
    retval = 0
    found = 0
    missed = 0
    lst = res.list
    assert lst is not None
    find_num = s16(res.seed3)
    info = Data()
    info.idx = s16(finder_idx)
    for i in range(find_num):
        info.data16 = i & 0xFF
        res.finds += 1
        this_find = core_list_find(lst, info)
        lst = core_list_reverse(lst)
        res.reverses += 1
        assert lst is not None and lst.next is not None and lst.next.info is not None
        if this_find is None:
            missed += 1
            retval = s16(retval + ((s16(lst.next.info.data16) >> 8) & 1))
        else:
            found += 1
            assert this_find.info is not None
            if s16(this_find.info.data16) & 0x1:
                retval = s16(retval + ((s16(this_find.info.data16) >> 9) & 1))
            if this_find.next is not None:
                finder = this_find.next
                this_find.next = finder.next
                finder.next = lst.next
                lst.next = finder
        if s16(info.idx) >= 0:
            info.idx = s16(info.idx + 1)
    retval = s16(retval + found * 4 - missed)
    if finder_idx > 0:
        lst = core_list_mergesort(lst, cmp_complex, res)
    assert lst.next is not None
    remover = core_list_remove(lst.next)
    finder = core_list_find(lst, info)
    if finder is None:
        finder = lst.next
    while finder is not None:
        assert lst.info is not None
        retval = crc16(s16(lst.info.data16), retval)
        finder = finder.next
    remover = core_list_undo_remove(remover, lst.next)
    assert remover is not None
    lst = core_list_mergesort(lst, cmp_idx, None)
    finder = lst.next
    while finder is not None:
        assert lst.info is not None
        retval = crc16(s16(lst.info.data16), retval)
        finder = finder.next
    res.list = lst
    return u16(retval)


def seedcrc_of(size: int) -> int:
    crc = 0
    crc = crc16(SEED1, crc)
    crc = crc16(SEED2, crc)
    crc = crc16(SEED3, crc)
    crc = crc16(size, crc)
    return crc


def build() -> Results:
    res = Results()
    blk = TOTAL_DATA_SIZE // NUM_ALGORITHMS
    res.size = blk
    res.list = core_list_init(blk, SEED1)
    core_init_matrix(blk, (SEED1 & 0xFFFF) | ((SEED2 & 0xFFFF) << 16), res)
    res.state = core_init_state(blk, SEED1)
    return res


def iterate(res: Results, iterations: int) -> None:
    res.crc = 0
    res.crclist = 0
    res.crcmatrix = 0
    res.crcstate = 0
    for i in range(iterations):
        crc = core_bench_list(res, 1)
        res.crc = crcu16(crc, res.crc)
        crc = core_bench_list(res, -1)
        res.crc = crcu16(crc, res.crc)
        if i == 0:
            res.crclist = res.crc


def run_once(iterations: int) -> Results:
    res = build()
    iterate(res, iterations)
    return res


def report(res: Results, iterations: int) -> None:
    print(
        f"iters {iterations}  seed {seedcrc_of(res.size):04x}  "
        f"list {res.crclist:04x}  matrix {res.crcmatrix:04x}  "
        f"state {res.crcstate:04x}  final {res.crc:04x}"
    )
    print(
        f"  N {res.n}  matrix_calls {res.matrix_calls}  "
        f"state_calls {res.state_calls}  macs {res.macs}  "
        f"finds {res.finds}  reverses {res.reverses}"
    )


def main() -> int:
    smoke = run_once(SMOKE_ITERS)
    report(smoke, SMOKE_ITERS)
    errors = 0
    got = {
        "seed": seedcrc_of(smoke.size),
        "list": smoke.crclist,
        "matrix": smoke.crcmatrix,
        "state": smoke.crcstate,
        "final": smoke.crc,
    }
    expect = {
        "seed": KNOWN["seed"],
        "list": KNOWN["list"],
        "matrix": KNOWN["matrix"],
        "state": KNOWN["state"],
        "final": KNOWN["final_1"],
    }
    for key, exp in expect.items():
        if got[key] != exp:
            print(f"FAIL {key}: got {got[key]:04x} expect {exp:04x}")
            errors += 1
    extra = run_once(EXTRA_ITERS)
    report(extra, EXTRA_ITERS)
    if extra.crclist != KNOWN["list"] or extra.crcmatrix != KNOWN["matrix"] or extra.crcstate != KNOWN["state"]:
        print("FAIL extra iters changed an algorithm CRC")
        errors += 1
    if extra.crc != KNOWN["final_3"]:
        print(f"FAIL 3-iter final: got {extra.crc:04x} expect {KNOWN['final_3']:04x}")
        errors += 1
    if errors:
        print(f"RESULT FAIL {errors}")
        return 1
    print(
        f"RESULT PASS smoke {SMOKE_ITERS} iter "
        f"list {got['list']:04x} matrix {got['matrix']:04x} state {got['state']:04x}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
