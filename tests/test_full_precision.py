"""scripts/crowd/full_precision.py: rounded values written as before, the unrounded ones kept beside them."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from full_precision import keep, keep_sig, unrounded, write_json, write_rows  # noqa: E402


def test_written_exactly_as_round():
    values = [0.123456, -2.5e-7, np.float64(1.23456789), 1234.56789, float("nan")]
    for x in values:
        assert json.dumps(keep(x, 3)) == json.dumps(round(x, 3))
        assert repr(float(keep(x, 3))) == repr(float(round(x, 3)))
    assert json.dumps(keep_sig(0.000123456, 3)) == json.dumps(float(f"{0.000123456:.3g}"))
    assert keep(7, 2) == 7 and isinstance(keep(7, 2), int)
    assert isinstance(keep(2.5), int)


def test_unrounded_and_writers(tmp_path):
    pd = pytest.importorskip("pandas")
    rows = [{"a": keep(0.12345, 2), "n": 3, "s": "x"}, {"a": keep(np.float64(0.555), 2), "n": 4, "s": "y"}]
    assert unrounded(rows) == [{"a": 0.12345, "n": 3, "s": "x"}, {"a": 0.555, "n": 4, "s": "y"}]
    pd.DataFrame(rows).to_csv(tmp_path / "rounded.csv", index=False)
    plain = [{"a": 0.12, "n": 3, "s": "x"}, {"a": 0.56, "n": 4, "s": "y"}]
    pd.DataFrame(plain).to_csv(tmp_path / "plain.csv", index=False)
    assert (tmp_path / "rounded.csv").read_bytes() == (tmp_path / "plain.csv").read_bytes()
    write_rows(tmp_path / "full", "t.csv", rows)
    assert pd.read_csv(tmp_path / "full" / "t.csv")["a"].tolist() == [0.12345, 0.555]
    write_json(tmp_path / "full", "t.json", {"k": [keep(1.23456, 1)]})
    assert json.loads((tmp_path / "full" / "t.json").read_text()) == {"k": [1.23456]}
    write_rows(None, "t.csv", rows)  # no folder: nothing written
