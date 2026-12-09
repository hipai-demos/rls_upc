"""Read parameters exported with a particular frozen program image."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_image_contract(case_dir: Path, image: Path) -> dict:
    path = case_dir / "release_contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    raw = image.read_bytes()
    expect = contract["image_sha256"]
    if hashlib.sha256(raw).hexdigest() != expect and hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expect:
        raise ValueError(f"{image} does not match {path}")
    return contract
