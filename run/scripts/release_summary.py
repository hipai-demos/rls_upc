"""Render the release regression table from runner verdicts and checker performance blocks."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from checker_lib import count_cores_from_used_upus, detect_used_compute_units
from release_bitmatch import stream_upus

COLUMNS = ('case name', 'input num', 'bitmatch', 'e2e_delay', 'net_throughput', 'e2e_throughput', 'alu_II')
NUMBER = r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
PERF = re.compile(r'^=== PERFORMANCE(?: \((.*)\))? ===[ \t]*$', re.M)


def field(text: str, key: str) -> str:
    m = re.search(r'^[ \t]*' + re.escape(key) + r'[ \t]*:[ \t]*([^\n]*)$', text, re.M)
    return m[1].strip() if m else ''


def number(text: str) -> str:
    m = re.match(NUMBER, text)
    return m[0] if m else ''


def pretty(value: str | float) -> str:
    n = float(value)
    if n.is_integer():
        return str(int(n))
    return f'{n:.2f}'.rstrip('0').rstrip('.') if n >= 0.01 else f'{n:.3g}'


def rate(raw: str) -> str:
    m = re.match(rf'({NUMBER})\s+cyc(?:les?)?/(\S+)', raw)
    if not m:
        return '-'
    return pretty(m[1])


def verdict_cells(text: str, status: str) -> tuple[str, str]:
    # Diagnostic comparisons do not contribute to functional acceptance.
    if status in ('SKIP', 'BLOCKED'):
        reason = field(text, 'functional acceptance') or field(text, 'reason') or status.lower()
        return reason, status
    summary = text.rpartition('=== SUMMARY ===')[2]
    summary = re.split(r'^===', summary, maxsplit=1, flags=re.M)[0]
    match_field = field(summary, 'bit_match') or field(summary, 'bitmatch')
    pair = re.fullmatch(r'(\d+)\s*/\s*(\d+)', match_field)
    def count(key: str) -> str:
        raw = field(summary, key)
        return raw if raw.isdecimal() else ''

    matches = pair[1] if pair else (match_field if match_field.isdecimal() else '')
    expected = pair[2] if pair else count('compared words')
    wrong, missing, extra = count('bit_mismatch'), count('missing_beats'), count('extra_beats')
    if matches and not expected and wrong and (status == 'PASS' or missing):
        expected = str(int(matches) + int(wrong) + int(missing or 0))
    if not matches and '=== DIAGNOSIS ===' not in text:
        # Legacy primary reference block. A sidecar is checked separately.
        matches = number(field(text, 'match'))
        expected = number(field(text, 'ref'))
    if not matches and '=== DIAGNOSIS ===' not in text:
        ym = re.search(r'\by=(\d+)/(\d+)\b', text)
        if ym:
            matches, expected = ym[1], ym[2]
    cell = f'{status} {matches}/{expected}' if expected and matches else status
    if status == 'PASS':
        return '-', cell
    issues = [f'{key}={n}' for key, n in [('mismatch', wrong), ('extra', extra), ('missing', missing)] if n and int(n)]
    if not issues:
        reason = field(text, 'reason') or field(text, 'ERROR')
        if not reason:
            before_time = text.partition('\nrun time:')[0].strip().splitlines()
            reason = before_time[-1].strip() if before_time else 'missing runner verdict'
        issues.append(reason if len(reason) <= 55 else reason[:52] + '...')
    return ', '.join(issues), cell


def alu_ii(name: str, block: str, title: str, port: str, base: Path | None) -> str:
    scoped = stream_upus(name, port)
    net = number(field(block, 'net throughput'))
    explicit = field(block, 'alu count')
    ii = ''
    if scoped is not None:
        heavy, medm = count_cores_from_used_upus(scoped)
        alu = heavy + 2 * medm
    elif number(explicit):
        alu = int(number(explicit))
        ii = number(field(block, 'per-alu ii'))
    else:
        declared = field(block, '核型与分工') + ' ' + field(block, 'upu count')
        counts = re.findall(r'(\d+)\s*(Heavy|Medm|Native)\b', declared, re.I | re.ASCII)
        upus = number(field(block, 'upu count'))
        if counts and upus and sum(int(n) for n, _ in counts) == int(upus):
            alu = sum(int(n) * (1 if kind.lower() == 'heavy' else 2) for n, kind in counts)
        else:
            # A merged multi-UPT stream needs an explicit allocation per producer.
            if base is None or re.search(r'UPT\s*\d+\s*[-–]\s*\d+', title, re.I):
                return '-'
            upt = re.search(r'UPT\s*(\d+)', title, re.I)
            prefix = f'upt{upt[1]}_' if upt and int(upt[1]) else ''
            if not upt and port.startswith('upt'):
                prefix = port.partition('_')[0] + '_'
            files = [f'upu{i}_inst.log' for i in range(8)] + ['tpu_inst.log']
            if not all((base / 'run/out' / (prefix + f)).is_file() for f in files):
                return '-'
            try:
                used = detect_used_compute_units(base, prefix, log_path=port)
            except OSError:
                return '-'
            if not used['alu_count'] or (upus and used['upu_count'] != int(upus)):
                return '-'
            alu = used['alu_count']
    return pretty(ii) if ii else (pretty(float(net) * alu) if net else '-')


def performance_rows(name: str, text: str, base: Path | None) -> list[list[str]]:
    rows = []
    streams = dict(re.findall(r'^(.+?): (\S+\.log) vs \S+: \d+/\d+ matched,', text, re.M))
    for header in PERF.finditer(text):
        block = re.split(r'^===', text[header.end():], maxsplit=1, flags=re.M)[0]
        if not any(field(block, k) for k in ('e2e delay', 'net throughput', 'e2e throughput')):
            continue  # Some legacy checkers print an input-only preamble.
        title = header[1] or ''
        monitor = field(block, 'log').split(' (')[0]
        port = Path(monitor).name if monitor else ''
        if title in streams:
            port = streams[title]
        elif len(streams) == 1 and title in ('', 'result', next(iter(streams.values()))):
            port = next(iter(streams.values()))
        rows.append([number(field(block, 'input num')) or '-', number(field(block, 'e2e delay')) or '-',
                     rate(field(block, 'net throughput')), rate(field(block, 'e2e throughput')),
                     alu_ii(name, block, title, port, base)])
    if not rows and any(field(text, k) for k in ('e2e delay', 'net throughput', 'e2e throughput')):
        rows.append([number(field(text, 'input num')) or '-', number(field(text, 'e2e delay')) or '-',
                     rate(field(text, 'net throughput')), rate(field(text, 'e2e throughput')),
                     alu_ii(name, text, '', '', base)])
    elif not rows:
        batch_e2e = re.search(r'\bbatch_e2e=(\d+)\b', text)
        if batch_e2e:
            ym = re.search(r'\by=\d+/(\d+)\b', text)
            n_in = int(ym[1]) if ym else 0
            delay_val = int(batch_e2e[1])
            net_m = re.search(r'\bmax_ii=(' + NUMBER + r')\b', text)
            ii_m = re.search(r'\balu_II=(' + NUMBER + r')\b', text)
            e2e_tp = pretty(delay_val / n_in) if n_in > 0 else '-'
            rows.append([str(n_in) if n_in > 0 else '-', str(delay_val),
                         pretty(net_m[1]) if net_m else '-', e2e_tp,
                         pretty(ii_m[1]) if ii_m else '-'])
    return rows


@dataclass
class SummaryRow:
    cells: tuple[str, ...]
    detail: str = ''


def compact(values: list[str]) -> str:
    if not values:
        return '-'
    if len(set(values)) == 1:
        return values[0]
    return ','.join(values)


def summary_row(name: str, text: str, base: Path | None = None, *, status: str | None = None) -> SummaryRow:
    status = status or field(text, 'check result') or 'FAIL'
    issues, verdict = verdict_cells(text, status)
    stages = performance_rows(name, text, base) if status not in ('BLOCKED', 'SKIP') else []
    detail = issues if status in ('FAIL', 'BLOCKED') else ''
    if not stages and name == 'coremark_full' and status == 'PASS':
        delay = number(field(text, 'e2e delay')) or '-'
        return SummaryRow((name, '-', verdict, delay, '-', '-', '-'))
    inputs, delay, net, e2e, ii = (compact([stage[i] for stage in stages]) for i in range(5))
    return SummaryRow((name, inputs, verdict, delay, net, e2e, ii), detail)


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1 for ch in text)


def table(rows: list[SummaryRow]) -> list[str]:
    body = [COLUMNS, *(row.cells for row in rows)]
    widths = [max(width(row[i]) for row in body) for i in range(len(COLUMNS))]
    return [' | '.join(value + ' ' * (widths[i] - width(value)) for i, value in enumerate(row)).rstrip()
            for row in body]


def format_summary(rows: list[SummaryRow], passed=None, failed=None, skipped=None, elapsed=None, blocked=None, *, logdir=None) -> str:
    lines = table(rows)
    if passed is not None and failed is not None and skipped is not None:
        total = passed + failed + skipped + (blocked or 0)
        tail = f'total {total}  pass {passed}  fail {failed}  skip {skipped}  blocked {blocked or 0}'
        if elapsed:
            tail += f'  time {elapsed}'
        if logdir:
            tail += f'  logdir {logdir}'
        lines += ['', tail]
    for row in rows:
        if row.detail:
            lines.append(f'  {row.cells[0]}: {row.detail}')
    return '\n'.join(lines) + '\n'
