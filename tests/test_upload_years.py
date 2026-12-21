"""Upload years: parsing of the video key and of the upload date, and the hours-weighted median."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import upload_years as uy  # noqa: E402


def test_video_id_keeps_underscores():
    assert uy.video_id("crowd_-GgafjL-HR4_s000010_e000710") == "-GgafjL-HR4"
    assert uy.video_id("crowd_ab_cd_s000000_e000060") == "ab_cd"


def test_year_reads_short_and_long_dates_and_rejects_others():
    assert uy.year("1022019") == 2019
    assert uy.year("31122023") == 2023
    with pytest.raises(ValueError):
        uy.year("0")
    with pytest.raises(ValueError):
        uy.year("None")


def test_weighted_median_and_summary():
    pairs = [(2015, 1.0), (2020, 1.0), (2024, 3.0)]
    assert uy.weighted_median(pairs) == 2024
    s = uy.summary(pairs)
    assert (s["first_year"], s["last_year"]) == (2015, 2024)
    assert s["share_hours_before_2020"] == pytest.approx(0.2)
