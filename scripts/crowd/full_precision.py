"""Rounded values that keep the value before rounding, for writers that round what they write.

A writer that rounds a number for its table (round(x, 3)) can call keep(x, 3) instead: the result is the same float
(the table is written byte for byte as before) and carries the value before rounding in .full. unrounded() turns a
row, a list of rows or a nested dict back into the unrounded values, so that the writer can write the same table
with full precision into a second folder (the results root's full_precision/ folder, which is not copied into the
public tables). The manuscript's numbers are then rounded once, from the unrounded value, not a second time from a
value the writer had rounded already.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


class Kept(float):
    """A rounded float; .full is the value before rounding."""

    full: float

    def __new__(cls, rounded: float, full: float) -> "Kept":
        obj = super().__new__(cls, rounded)
        obj.full = float(full)
        return obj

    def __reduce__(self):  # copies and pickles keep the value before rounding
        return (Kept, (float(self), self.full))


def keep(x, ndigits: int | None = None):
    """round(x, ndigits), carrying the unrounded value when the result is a float (integers stay integers)."""
    r = round(x, ndigits)
    if isinstance(r, float) and not isinstance(r, bool):
        return Kept(r, x)
    return r


def keep_sig(x: float, digits: int) -> float:
    """float(f"{x:.{digits}g}") (significant digits), carrying the unrounded value."""
    r = float(f"{x:.{digits}g}")
    return Kept(r, x) if math.isfinite(r) else r


def unrounded(obj):
    """The same structure with every kept value replaced by its value before rounding."""
    if isinstance(obj, Kept):
        return obj.full
    if isinstance(obj, dict):
        return {k: unrounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(unrounded(v) for v in obj)
    return obj


def full_path(folder: Path | None, name: str) -> Path | None:
    """folder/name with the folder made, or None when no full-precision folder was given."""
    if folder is None:
        return None
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def write_json(folder: Path | None, name: str, obj, **kw) -> None:
    """The unrounded obj as JSON in folder/name (nothing when folder is None)."""
    path = full_path(folder, name)
    if path is not None:
        path.write_text(json.dumps(unrounded(obj), **kw), encoding="utf-8")


def write_rows(folder: Path | None, name: str, rows: list[dict]) -> None:
    """The unrounded rows as CSV in folder/name, the way pandas writes them (nothing when folder is None)."""
    path = full_path(folder, name)
    if path is not None:
        import pandas as pd
        pd.DataFrame(unrounded(list(rows))).to_csv(path, index=False)
