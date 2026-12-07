"""Serve run/in/*_init.hex from the sibling prog.hex section image."""
from __future__ import annotations

import io
from pathlib import Path

DEPTH = 1024
_INSTALLED = False
_ORIG_IS_FILE = Path.is_file
_ORIG_EXISTS = Path.exists
_ORIG_READ_TEXT = Path.read_text
_ORIG_READ_BYTES = Path.read_bytes
_ORIG_OPEN = Path.open
_WORDS: dict[Path, list[str]] = {}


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


_INDEX = {name: index for index, name in enumerate(section_names())}


def _words(prog: Path) -> list[str] | None:
    key = prog.resolve()
    cached = _WORDS.get(key)
    if cached is not None:
        return cached
    text = _ORIG_READ_TEXT(prog, encoding="utf-8", errors="replace")
    words = [line.strip() for line in text.splitlines() if line.strip()]
    if len(words) != DEPTH * len(_INDEX):
        return None
    _WORDS[key] = words
    return words


def upt_index(prefix: str) -> int:
    text = str(prefix).strip("_")
    if not text:
        return 0
    if text.startswith("upt") and text[3:].isdigit():
        return int(text[3:])
    raise ValueError(prefix)


def _section_name(mem: str, upt_i: int, index: int) -> str:
    body = {
        "udm": "udm_mb{index}",
        "shmem": "shmem_mb{index}",
        "dsw": "dsw_iram",
        "tpu": "tpu_iram",
        "uctl": "uctl_iram",
        "cp": "upu{index}_cp_iram",
        "dp": "upu{index}_dp_iram",
        "dram": "upu{index}_dp_Dram",
    }[mem].format(index=index)
    leaf = body if upt_i == 0 else f"upt{upt_i}_{body}"
    return leaf + "_init.hex"


def find_prog(anchor: Path) -> Path:
    anchor = Path(anchor)
    candidates = []
    if anchor.name == "prog.hex":
        candidates.append(anchor)
    candidates.extend((anchor / "prog.hex", anchor / "run" / "in" / "prog.hex"))
    for candidate in candidates:
        if _ORIG_IS_FILE(candidate):
            return candidate
    raise FileNotFoundError(f"no prog.hex from {anchor}")


def words(anchor: Path, mem: str, upt: int = 0, index: int = 0) -> list[int]:
    prog = find_prog(anchor)
    data = section_bytes(prog.parent / _section_name(mem, upt, index))
    if data is None:
        raise FileNotFoundError(f"prog.hex has no {mem} upt={upt_i} index={index}")
    return [int(item, 16) for item in data.decode("utf-8").split()]


def put(anchor: Path, mem: str, values: list[int], upt: int = 0, index: int = 0) -> None:
    name = _section_name(mem, upt, index)
    try:
        prog = find_prog(anchor)
        current = _words(prog)
    except FileNotFoundError:
        prog = anchor / "prog.hex" if anchor.name == "in" else anchor / "run" / "in" / "prog.hex"
        current = None
    if current is None:
        current = ["0"] * (DEPTH * len(_INDEX))
    else:
        current = list(current)
    if len(values) > DEPTH:
        raise ValueError(f"{name} has {len(values)} words")
    start = _INDEX[name] * DEPTH
    current[start:start + DEPTH] = [f"{int(item):x}" for item in values] + ["0"] * (DEPTH - len(values))
    prog.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(current) + "\n").encode("utf-8")
    with prog.open("wb") as handle:
        handle.write(payload)
    _WORDS.pop(prog.resolve(), None)


def section_bytes(path: Path) -> bytes | None:
    index = _INDEX.get(path.name)
    if index is None:
        return None
    prog = path.parent / "prog.hex"
    if not _ORIG_IS_FILE(prog):
        return None
    words = _words(prog)
    if words is None:
        return None
    chunk = words[index * DEPTH:(index + 1) * DEPTH]
    if len(chunk) != DEPTH:
        return None
    return ("\n".join(chunk) + "\n").encode("utf-8")


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    def is_file(self: Path) -> bool:
        if _ORIG_IS_FILE(self):
            return True
        return section_bytes(self) is not None

    def exists(self: Path) -> bool:
        if _ORIG_EXISTS(self):
            return True
        return section_bytes(self) is not None

    def read_bytes(self: Path) -> bytes:
        data = section_bytes(self)
        if data is None:
            return _ORIG_READ_BYTES(self)
        return data

    def read_text(self: Path, *args, **kwargs) -> str:
        data = section_bytes(self)
        if data is None:
            return _ORIG_READ_TEXT(self, *args, **kwargs)
        encoding = kwargs.get("encoding") or (args[0] if args else None) or "utf-8"
        errors = kwargs.get("errors") or (args[1] if len(args) > 1 else None) or "strict"
        return data.decode(encoding, errors)

    def open(self: Path, mode: str = "r", buffering: int = -1, encoding: str | None = None,
             errors: str | None = None, newline: str | None = None):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            return _ORIG_OPEN(self, mode, buffering, encoding, errors, newline)
        data = section_bytes(self)
        if data is None:
            return _ORIG_OPEN(self, mode, buffering, encoding, errors, newline)
        if "b" in mode:
            return io.BytesIO(data)
        return io.StringIO(data.decode(encoding or "utf-8", errors or "strict"))

    Path.is_file = is_file  # type: ignore[method-assign]
    Path.exists = exists  # type: ignore[method-assign]
    Path.read_bytes = read_bytes  # type: ignore[method-assign]
    Path.read_text = read_text  # type: ignore[method-assign]
    Path.open = open  # type: ignore[method-assign]
