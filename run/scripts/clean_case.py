"""Clean generated reports and Python caches next to a release case's inputs."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"


def case_dirs(only: str | None) -> list[Path]:
    if only:
        folder = APP / only
        if not folder.is_dir() or folder.is_symlink():
            raise SystemExit(f"not a case dir: {folder}")
        return [folder]
    found = []
    for path in sorted(APP.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_dir():
            continue
        if (path / f"{path.name}.hex").is_file():
            found.append(path)
    return found


def clean(folder: Path) -> tuple[list[str], list[str], list[str]]:
    kept, removed, failed = [], [], []
    for path in sorted(folder.iterdir(), key=lambda item: item.name):
        if path.name not in {"bitmatch.txt", "check_report.md", "__pycache__"}:
            kept.append(path.name)
            continue
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
            removed.append(path.name)
        except OSError as exc:
            failed.append(f"{path.name}: {exc}")
    return kept, removed, failed


def main() -> int:
    if len(sys.argv) > 2:
        print("usage: python clean_case.py [case]")
        return 2
    only = sys.argv[1] if len(sys.argv) == 2 else None
    failed_cases = 0
    removed_n = 0
    for folder in case_dirs(only):
        kept, removed, failed = clean(folder)
        removed_n += len(removed)
        print(f"{folder.name}: keep {len(kept)}  remove {len(removed)}")
        if removed:
            print("  - " + ", ".join(removed))
        if failed:
            failed_cases += 1
            print("  failed: " + "; ".join(failed))
    print(f"removed entries: {removed_n}")
    return 1 if failed_cases else 0


if __name__ == "__main__":
    raise SystemExit(main())
