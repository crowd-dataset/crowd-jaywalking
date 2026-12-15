"""scripts/crowd/figure_files.py: a PNG as before and a vector PDF beside it, with embedded TrueType fonts."""

import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from figure_files import large_layers, pdf_path, save_matplotlib, save_plotly  # noqa: E402


def small_figure():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [1, 0, 1], label="line")
    ax.scatter([0, 1], [0, 1], label="dots")
    ax.set_title("A title")
    return fig


def pdf_text(path: Path) -> bytes:
    return path.read_bytes()


def test_pdf_path_is_beside_the_png(tmp_path):
    assert pdf_path(tmp_path / "a.png") == tmp_path / "a.pdf"


def test_matplotlib_writes_png_and_one_page_vector_pdf(tmp_path):
    fig = small_figure()
    assert save_matplotlib(fig, tmp_path / "f.png", dpi=100) == []
    png, pdf = tmp_path / "f.png", tmp_path / "f.pdf"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    data = pdf_text(pdf)
    assert data.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page[^s]", data)) == 1
    assert b"/FontFile2" in data and b"/Type3" not in data  # TrueType embedded, no Type 3
    assert b"/Subtype /Image" not in data  # nothing rasterised
    plt.close(fig)


def test_png_is_unchanged_by_the_pdf(tmp_path):
    fig = small_figure()
    fig.savefig(tmp_path / "plain.png", dpi=100)
    save_matplotlib(fig, tmp_path / "helper.png", dpi=100)
    assert (tmp_path / "plain.png").read_bytes() == (tmp_path / "helper.png").read_bytes()
    plt.close(fig)


def test_large_layer_is_rasterised_in_the_pdf_only_and_restored(tmp_path):
    fig, ax = plt.subplots(figsize=(3, 2))
    rng = np.random.default_rng(0)
    big = ax.scatter(rng.normal(size=25_000), rng.normal(size=25_000), s=1, label="cloud")
    ax.plot([0, 1], [0, 1])
    assert large_layers(fig) == [big]
    out = save_matplotlib(fig, tmp_path / "g.png", dpi=100)
    assert len(out) == 1 and "cloud" in out[0] and "25,000" in out[0]
    assert big.get_rasterized() is False
    assert b"/Subtype /Image" in pdf_text(tmp_path / "g.pdf")
    plt.close(fig)


def test_plotly_writes_png_and_pdf(tmp_path):
    go = pytest.importorskip("plotly.graph_objects")
    pytest.importorskip("kaleido")
    fig = go.Figure(go.Scatter(x=[0, 1, 2], y=[1, 0, 1]))
    try:
        out = save_plotly(fig, tmp_path / "p.png", scale=1, width=300, height=200)
    except Exception as e:  # kaleido needs a browser it may not find on a test machine
        pytest.skip(f"kaleido could not export: {e}")
    assert out == []
    assert (tmp_path / "p.png").read_bytes()[:4] == b"\x89PNG"
    assert pdf_text(tmp_path / "p.pdf").startswith(b"%PDF")
