"""Markdown + PNG reporting."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Colour-blind-safe order; assign by position and never cycle past the end.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "lines.linewidth": 1.8, "font.size": 9, "axes.prop_cycle": plt.cycler(color=PALETTE),
})


class Report:
    """Accumulates sections and writes ``<out>/README.md`` with its figures beside it."""

    def __init__(self, title: str, out: str | Path):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.parts = [f"# {title}\n"]

    def text(self, body: str) -> None:
        self.parts.append(body.strip() + "\n")

    def table(self, heading: str, frame: pd.DataFrame, fmt: str = ".3f", note: str = "") -> None:
        frame = frame.copy()
        if isinstance(frame.index, pd.MultiIndex):
            frame.index = [": ".join(map(str, key)) for key in frame.index]
        # Counts read better without decimals, and a string keeps tabulate from adding them back.
        for i, column in enumerate(frame.columns):
            values = frame.iloc[:, i]
            if pd.api.types.is_numeric_dtype(values):
                whole = values.notna().all() and (values % 1 == 0).all() and values.abs().max() > 1
                frame.isetitem(i, [f"{v:,.0f}" if whole else "" if pd.isna(v) else f"{v:{fmt}}" for v in values])
        align = ["left"] + ["right"] * frame.shape[1]
        self.parts.append(f"## {heading}\n")
        self.parts.append(frame.to_markdown(disable_numparse=True, colalign=align) + "\n")
        if note:
            self.parts.append(note.strip() + "\n")

    def figure(self, fig: plt.Figure, name: str, alt: str) -> None:
        fig.savefig(self.out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        self.parts.append(f"![{alt}]({name}.png)\n")

    def write(self) -> Path:
        path = self.out / "README.md"
        path.write_text("\n".join(self.parts))
        return path
