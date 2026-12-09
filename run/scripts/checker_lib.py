#!/usr/bin/env python3
"""Shim: checkers insert run/scripts on sys.path and import checker_lib.

Canonical: run/scripts/utilities/checker_lib.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_impl = Path(__file__).resolve().parent / "utilities" / "checker_lib.py"
_spec = importlib.util.spec_from_file_location("_checker_lib_impl", _impl)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load {_impl}")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith(chr(95))})
del _impl, _spec, _mod, importlib, Path
