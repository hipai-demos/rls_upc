#!/usr/bin/env python3
"""Check the published reference and support the CaseWorld timing commands."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "run" / "scripts"))
from release_bitmatch import check_reference_cli

STREAMS = (
    ("result", "ref_out.hex", "run/out/dsw_di1.log"),
)


if __name__ == "__main__":
    sys.exit(check_reference_cli(
        __file__, STREAMS, stub_path="app/case_world/07_DFS/cw07_DFS.v", input_num=4,
    ))
