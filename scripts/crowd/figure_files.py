"""Save a figure as PNG and, beside it, as a vector PDF (same name, .pdf), for matplotlib and Plotly figures.

The PDF keeps text as text with embedded TrueType fonts (matplotlib pdf.fonttype 42; Plotly through kaleido, whose
PDF embeds the fonts it uses). A matplotlib layer of more than RASTER_POINTS points (a scatter, a line or a set of
patches) is rasterised inside the PDF at the PNG's resolution (at least RASTER_DPI), and only there: the PNG is
written first and unchanged, and every other layer stays vector. Both functions return the labels of the layers they
rasterised (Plotly: none; a Plotly figure with more points than that is reported, not rasterised), so a script can
print them.

    from figure_files import save_matplotlib, save_plotly
    save_matplotlib(fig, out / "name.png", dpi=300, bbox_inches="tight")
    save_plotly(fig, out / "name.png", scale=2)
"""

from __future__ import annotations

from pathlib import Path

RASTER_POINTS = 20_000
RASTER_DPI = 300


def pdf_path(png: Path | str) -> Path:
    """The PDF that goes beside a PNG."""
    return Path(png).with_suffix(".pdf")


def _layer_size(artist) -> int:
    """Number of points (or paths) an artist draws."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D

    if isinstance(artist, Collection):
        offsets = artist.get_offsets()
        n = len(offsets) if offsets is not None else 0
        return max(n, len(artist.get_paths()))
    if isinstance(artist, Line2D):
        return len(artist.get_xdata())
    return 0


def large_layers(fig, limit: int = RASTER_POINTS) -> list:
    """The artists of a matplotlib figure that draw more than `limit` points."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D

    return [a for a in fig.findobj(lambda a: isinstance(a, (Collection, Line2D))) if _layer_size(a) > limit]


def save_matplotlib(fig, png: Path | str, limit: int = RASTER_POINTS, **savefig_kwargs) -> list[str]:
    """fig.savefig(png, **savefig_kwargs) as before, then the vector PDF beside it; returns the rasterised layers."""
    import matplotlib.pyplot as plt

    png = Path(png)
    fig.savefig(png, **savefig_kwargs)
    big = large_layers(fig, limit)
    before = [a.get_rasterized() for a in big]
    for a in big:
        a.set_rasterized(True)
    kwargs = {k: v for k, v in savefig_kwargs.items() if k not in ("format", "metadata")}
    dpi = kwargs.get("dpi") or plt.rcParams["savefig.dpi"]
    dpi = fig.dpi if dpi == "figure" else float(dpi)
    kwargs["dpi"] = max(dpi, RASTER_DPI) if big else dpi  # only rasterised layers and images depend on it
    try:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(pdf_path(png), format="pdf", metadata={"CreationDate": None}, **kwargs)
    finally:
        for a, r in zip(big, before):
            a.set_rasterized(r)
    return [f"{type(a).__name__} {a.get_label() or ''} ({_layer_size(a):,} points)".replace("  ", " ") for a in big]


def plotly_points(fig) -> int:
    """Number of data points in the traces of a Plotly figure."""
    n = 0
    for t in fig.data:
        for key in ("x", "lat", "r"):
            v = getattr(t, key, None)
            if v is not None:
                n += len(v)
                break
    return n


def save_plotly(fig, png: Path | str, **write_image_kwargs) -> list[str]:
    """fig.write_image(png, **kwargs) as before, then the vector PDF beside it (same size; scale only affects PNG)."""
    png = Path(png)
    fig.write_image(png, **write_image_kwargs)
    kwargs = {k: v for k, v in write_image_kwargs.items() if k not in ("format", "scale")}
    fig.write_image(pdf_path(png), format="pdf", **kwargs)
    n = plotly_points(fig)
    return [f"Plotly figure with {n:,} points (not rasterised)"] if n > RASTER_POINTS else []
