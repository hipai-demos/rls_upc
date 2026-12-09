#!/usr/bin/env python3
"""Compare a UPC case's published reference streams with a simulation run."""

from pathlib import Path
import sys

# Each entry declares a label, a case reference file, and a simulation log.
STREAMS = (
    ("result", "ref_out.hex", "run/out/dsw_di1.log"),
)
# Set the input count when it differs from the number of reference words.
INPUT_NUM = None


def main() -> int:
    case_dir = Path(__file__).resolve().parent
    for root in case_dir.parents:
        scripts = root / "run" / "scripts"
        if case_dir.is_relative_to(root / "app") and (scripts / "release_bitmatch.py").is_file():
            sys.path.insert(0, str(scripts))
            from release_bitmatch import check_streams

            case = case_dir.relative_to(root / "app").as_posix()
            runtime_root = root
            # The optional path is the root of a full UPC repository copy.
            if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
                runtime_root = Path(sys.argv[1]).resolve()
            return check_streams(case, STREAMS, runtime_root, input_num=INPUT_NUM)
    print("reason: checker requires its case directory under app/ and the UPC check library")
    print("RESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
