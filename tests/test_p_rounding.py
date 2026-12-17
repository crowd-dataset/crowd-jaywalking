"""Rounding of P values (scripts/crowd/source_values.py, rounding "p")."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from source_values import decimals  # noqa: E402


def test_p_rounding():
    row = {"rounding": "p", "decimals": "2"}
    assert decimals(row, 0.34) == 2
    assert decimals(row, 0.0458) == 3  # would print 0.05
    assert decimals(row, 0.05) == 2  # equal to 0.05
    assert decimals(row, 0.0023) == 3
    assert decimals(row, 0.0016) == 3
    assert decimals(row, 0.00104) == 4  # would print 0.001
    assert decimals(row, 0.0102) == 3  # would print 0.01
    assert decimals({"rounding": "p", "decimals": "4"}, 0.00049975) == 4  # below 0.001: as printed
