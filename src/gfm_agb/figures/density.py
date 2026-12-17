"""Density scatter plots of predicted against true AGB over all test pixels (Fig. 4.4).

Hexbin counts on a logarithmic color scale, marginal histograms, the identity line
and the regression line of each run. Fig. 4.4 shows the 12 runs of U-Net, LP and
MLP with 100/10/5/1 % training data in a grid exactly as wide as the text of the
thesis. ``plot_single`` draws one of its panels on its own. The predictions come
from ``gfm-agb evaluate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import ticker
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from gfm_agb.config import DATA_VOLUMES, MODELS, ConfigError
from gfm_agb.data import DataError
from gfm_agb.data.dataset import read_label
from gfm_agb.evaluation.evaluate import PREDICTIONS, TILE_IDS, predictions_path
from gfm_agb.evaluation.regression_stats import regression_stats
from gfm_agb.tables import MODEL_NAMES

AXES_MAX = 650.0
AXES_TICK_INTERVAL = 100.0
GRID_RESOLUTION = int(AXES_MAX)
# The prediction axis starts at -100 t to show negative LP predictions. The true
# axis spans the same length (0 to 750 t), so the plots stay square.
Y_MIN = -100.0
X_TICK_INTERVAL = 200.0
ZERO_LINE_COLOR = "#C8C8C8"
ZERO_LINE_WIDTH = 0.5
X_LABEL = r"True AGB [tons per 10 x 10 $\mathrm{m^2}$]"
Y_LABEL = r"Predicted AGB [tons per 10 x 10 $\mathrm{m^2}$]"
XY_LINE_COLOR = "#000000"
REGRESSION_LINE_COLOR = "#FF007F"
HIST_BIN_WIDTH = 10.0
HIST_BAR_COLOR = "#2C5F8A"
HIST_BAR_EDGE_COLOR = "#12283A"
HIST_COUNT_LABEL = "Freq"
HIST_LOG_TICK_INTERVAL = 4
HIST_COUNT_LOWER = 0.3
CMAP = "turbo"
CBAR_LABEL = "Pixel count per bin"
LEGEND_LABELS = ("y = x", "Linear Regression Line")
METRICS_TEXT_POS = (0.04, 0.96)

TEXT_WIDTH_IN = 15.4 / 2.54
TEXT_HEIGHT_IN = (29.7 - 2.7 - 3.5) / 2.54
HIST_HEIGHT = 0.34
HIST_DIST = 0.05
COL_GAP = 0.10
ROW_GAP = 0.08
MARGIN_LEFT = 0.62
MARGIN_RIGHT = 0.12
MARGIN_TOP = 0.20
MARGIN_BOTTOM = 0.78
X_LABEL_OFFSET = 0.26
Y_LABEL_OFFSET = 0.26
ROW_LABEL_X = 0.10
COL_TITLE_OFFSET = 0.04
HIST_LABEL_PAD = 2.0
BOTTOM_ROW_Y = 0.20
LEGEND_X_FRAC = 0.24
CBAR_X_FRAC = (0.56, 0.96)
CBAR_HEIGHT = 0.07

TICK_FONT_SIZE = 6.0
LABEL_FONT_SIZE = 7.5
TITLE_FONT_SIZE = 8.0
METRICS_FONT_SIZE = 6.0
LEGEND_FONT_SIZE = 7.0
LINE_WIDTH = 0.9
HIST_EDGE_LINEWIDTH = 0.15
TICK_LENGTH = 2.0
AXES_LINEWIDTH = 0.5
PDF_DPI = 600
PNG_DPI = 300

# Maxima over the 12 panels of Fig. 4.4 in the thesis: pixels per hexagon and per
# histogram bin. They fix the color scale and the count axes of single plots.
FIG_4_4_MAX_HEX = 44_127_674
FIG_4_4_MAX_COUNT = 62_873_373

RC = {
    "font.size": TICK_FONT_SIZE,
    "xtick.labelsize": TICK_FONT_SIZE,
    "ytick.labelsize": TICK_FONT_SIZE,
    "axes.labelsize": LABEL_FONT_SIZE,
    "axes.linewidth": AXES_LINEWIDTH,
    "xtick.major.width": AXES_LINEWIDTH,
    "ytick.major.width": AXES_LINEWIDTH,
    "xtick.minor.width": AXES_LINEWIDTH * 0.8,
    "ytick.minor.width": AXES_LINEWIDTH * 0.8,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
}

FIGURE_RUNS = [(volume, model) for volume in DATA_VOLUMES for model in MODELS]


@dataclass
class Panel:
    run_id: str
    hexbin: object
    hist_top: object
    hist_right: object
    max_count: float
    max_hex: float
    stats: dict
    n_outside: int


def main_plot_size(fig_width: float = TEXT_WIDTH_IN, n_cols: int = 3) -> float:
    grid_w = fig_width - MARGIN_LEFT - MARGIN_RIGHT
    block_w = (grid_w - (n_cols - 1) * COL_GAP) / n_cols
    return block_w - HIST_DIST - HIST_HEIGHT


def load_labels(files: dict[str, Path], tile_ids: list[str]) -> np.ndarray:
    """True AGB of all test pixels, flat, in the order of ``tile_ids``."""
    labels = np.empty((len(tile_ids), 256, 256), dtype=np.float32)
    for i, tile in enumerate(tile_ids):
        labels[i] = read_label(files[tile])[0]
    return labels.ravel()


def check_predictions(evaluation_dir: Path, run_ids: list[str], tile_ids: list[str]) -> list[str]:
    """Return the run IDs without predictions and raise if the stored tile order differs."""
    order_file = evaluation_dir / PREDICTIONS / TILE_IDS
    missing = [r for r in run_ids if not predictions_path(evaluation_dir, r).is_file()]
    if len(missing) < len(run_ids) and order_file.is_file():
        if order_file.read_text(encoding="utf-8").split() != tile_ids:
            raise DataError(f"{order_file} does not match the test set. Run 'gfm-agb evaluate' again.")
    return missing


def load_predictions(evaluation_dir: Path, run_id: str, n_pixels: int) -> np.ndarray:
    pred = np.load(predictions_path(evaluation_dir, run_id))
    if pred.dtype != np.float32 or pred.size != n_pixels:
        raise DataError(f"{predictions_path(evaluation_dir, run_id)}: expected float32 with "
                        f"{n_pixels} values, got {pred.dtype} with {pred.size}.")
    return pred.ravel()


def _axes_ranges() -> tuple[float, float, float, float]:
    return 0.0, AXES_MAX - Y_MIN, Y_MIN, AXES_MAX


def _draw_panel(fig: Figure, frac, x0: float, y0: float, m: float, run_id: str,
                y_true: np.ndarray, y_pred: np.ndarray, norm, show_x: bool, show_y: bool,
                hist_height: float = HIST_HEIGHT, hist_dist: float = HIST_DIST) -> Panel:
    x_lo, x_hi, y_lo, y_hi = _axes_ranges()
    ax_main = fig.add_axes(frac(x0, y0, m, m))
    ax_top = fig.add_axes(frac(x0, y0 + m + hist_dist, m, hist_height), sharex=ax_main)
    ax_right = fig.add_axes(frac(x0 + m + hist_dist, y0, hist_height, m), sharey=ax_main)
    ax_main.set_xlim(x_lo, x_hi)
    ax_main.set_ylim(y_lo, y_hi)
    ax_main.xaxis.set_major_locator(ticker.MultipleLocator(X_TICK_INTERVAL))
    ax_main.xaxis.set_minor_locator(ticker.MultipleLocator(AXES_TICK_INTERVAL))
    ax_main.tick_params(axis="x", which="minor", length=TICK_LENGTH * 0.6)
    ax_main.yaxis.set_major_locator(ticker.MultipleLocator(AXES_TICK_INTERVAL))
    ax_main.tick_params(axis="both", which="major", length=TICK_LENGTH,
                        labelbottom=show_x, labelleft=show_y)
    ax_top.tick_params(axis="x", labelbottom=False, length=TICK_LENGTH)
    ax_top.tick_params(axis="y", which="both", labelleft=show_y)
    ax_top.tick_params(axis="y", which="major", length=TICK_LENGTH)
    ax_top.tick_params(axis="y", which="minor", length=TICK_LENGTH * 0.5)
    ax_right.tick_params(axis="y", labelleft=False, length=TICK_LENGTH)
    ax_right.tick_params(axis="x", which="both", labelbottom=show_x)
    ax_right.tick_params(axis="x", which="major", length=TICK_LENGTH)
    ax_right.tick_params(axis="x", which="minor", length=TICK_LENGTH * 0.5)

    # Hexagons as large in data units as on a 0-650 t axis.
    grid_nx = int(round(GRID_RESOLUTION * (x_hi - x_lo) / AXES_MAX))
    hb = ax_main.hexbin(y_true, y_pred, gridsize=grid_nx, cmap=CMAP, norm=norm, mincnt=1,
                        extent=(x_lo, x_hi, y_lo, y_hi), linewidths=1.0 * m / 6.0)
    hb.set_rasterized(True)
    ax_main.set_xlim(x_lo, x_hi)
    ax_main.set_ylim(y_lo, y_hi)
    ax_main.axhline(0.0, color=ZERO_LINE_COLOR, linestyle="--", linewidth=ZERO_LINE_WIDTH,
                    zorder=hb.get_zorder() + 0.5)
    n_outside = int(np.count_nonzero((y_true < x_lo) | (y_true > x_hi)
                                     | (y_pred < y_lo) | (y_pred > y_hi)))
    d0, d1 = max(x_lo, y_lo), min(x_hi, y_hi)
    ax_main.plot([d0, d1], [d0, d1], color=XY_LINE_COLOR, linestyle="--", linewidth=LINE_WIDTH)
    stats = regression_stats(y_true, y_pred)
    rx = np.array([x_lo, x_hi])
    ax_main.plot(rx, stats["slope"] * rx + stats["intercept"], color=REGRESSION_LINE_COLOR,
                 linestyle="--", linewidth=LINE_WIDTH)
    ax_main.text(*METRICS_TEXT_POS, f"RMSE = {stats['rmse']:.2f}\n $R^2$ = {stats['r2']:.3f}",
                 transform=ax_main.transAxes, ha="left", va="top", fontsize=METRICS_FONT_SIZE,
                 color="#000000")
    bins_x = np.arange(x_lo, x_hi + HIST_BIN_WIDTH, HIST_BIN_WIDTH)
    bins_y = np.arange(y_lo, y_hi + HIST_BIN_WIDTH, HIST_BIN_WIDTH)
    counts_top, _, _ = ax_top.hist(y_true, bins=bins_x, color=HIST_BAR_COLOR,
                                   edgecolor=HIST_BAR_EDGE_COLOR,
                                   linewidth=HIST_EDGE_LINEWIDTH, log=True)
    counts_right, _, _ = ax_right.hist(y_pred, bins=bins_y, color=HIST_BAR_COLOR,
                                       edgecolor=HIST_BAR_EDGE_COLOR,
                                       linewidth=HIST_EDGE_LINEWIDTH, log=True,
                                       orientation="horizontal")
    max_hex = float(hb.get_array().max()) if hb.get_array().size else 0.0
    return Panel(run_id, hb, ax_top, ax_right, max(float(np.max(counts_top)),
                                                  float(np.max(counts_right))),
                 max_hex, stats, n_outside)


def _finish_count_axes(panels: list[Panel], max_count: float) -> None:
    max_pow = int(np.ceil(np.log10(max_count))) if max_count > 0 else 1
    log_ticks = [10**i for i in range(0, max_pow + 1, HIST_LOG_TICK_INTERVAL)]
    for p in panels:
        p.hist_top.set_ylim(HIST_COUNT_LOWER, 10**max_pow)
        p.hist_top.set_yticks(log_ticks)
        p.hist_top.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
        p.hist_top.yaxis.set_minor_locator(ticker.NullLocator())
        p.hist_right.set_xlim(HIST_COUNT_LOWER, 10**max_pow)
        p.hist_right.set_xticks(log_ticks)
        p.hist_right.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
        p.hist_right.xaxis.set_minor_locator(ticker.NullLocator())
        p.hist_right.tick_params(axis="x", labelrotation=90)


def _legend_and_colorbar(fig: Figure, frac, W: float, H: float, hexbin, max_hex: float,
                         legend_xy: tuple[float, float], legend_cols: int,
                         cbar_rect: tuple[float, float, float, float]) -> None:
    handles = [Line2D([0], [0], color=color, linestyle="--", linewidth=LINE_WIDTH, label=label)
               for color, label in zip((XY_LINE_COLOR, REGRESSION_LINE_COLOR), LEGEND_LABELS)]
    fig.legend(handles=handles, loc="center", ncol=legend_cols, fontsize=LEGEND_FONT_SIZE,
               bbox_to_anchor=(legend_xy[0] / W, legend_xy[1] / H), frameon=False,
               handlelength=2.6, columnspacing=1.5)
    cbar_ax = fig.add_axes(frac(*cbar_rect))
    cbar = fig.colorbar(hexbin, cax=cbar_ax, orientation="horizontal")
    cbar.outline.set_linewidth(AXES_LINEWIDTH)
    cbar_ax.xaxis.set_ticks_position("bottom")
    cbar_ax.tick_params(length=TICK_LENGTH, labelsize=TICK_FONT_SIZE)
    cbar.set_label(CBAR_LABEL, fontsize=LABEL_FONT_SIZE, labelpad=2)
    cbar_ax.xaxis.set_label_position("top")
    # One tick per power of ten up to the largest one within the color range.
    cbar.set_ticks([10**i for i in range(0, int(np.floor(np.log10(max(max_hex, 1)))) + 1)])


def _save(fig: Figure, output_dir: Path, base: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for ext, dpi in ((".pdf", PDF_DPI), (".png", PNG_DPI)):
        path = output_dir / f"{base}{ext}"
        fig.savefig(path, dpi=dpi)
        files.append(path)
    return files


def plot_grid(y_true: np.ndarray, load_pred, output_dir: Path, base: str = "figure_4_4",
              log=print) -> tuple[list[Panel], list[Path], dict]:
    """Fig. 4.4. ``load_pred(run_id)`` returns the flat predictions of a run."""
    n_rows, n_cols = len(DATA_VOLUMES), len(MODELS)
    W = TEXT_WIDTH_IN
    m = main_plot_size(W, n_cols)
    block_w = m + HIST_DIST + HIST_HEIGHT
    block_h = HIST_HEIGHT + HIST_DIST + m
    H = MARGIN_BOTTOM + n_rows * block_h + (n_rows - 1) * ROW_GAP + MARGIN_TOP

    def frac(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / W, y / H, w / W, h / H]

    panels = []
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(W, H))
        norm = mcolors.LogNorm(vmin=1)
        for r, volume in enumerate(DATA_VOLUMES):
            y0 = MARGIN_BOTTOM + (n_rows - 1 - r) * (block_h + ROW_GAP)
            for c, model in enumerate(MODELS):
                run_id = f"{model}_{volume}"
                log(f"  {run_id}")
                x0 = MARGIN_LEFT + c * (block_w + COL_GAP)
                panels.append(_draw_panel(fig, frac, x0, y0, m, run_id, y_true, load_pred(run_id),
                                          norm, show_x=r == n_rows - 1, show_y=c == 0))
        max_count = max(p.max_count for p in panels)
        max_hex = max(p.max_hex for p in panels)
        _finish_count_axes(panels, max_count)
        norm = mcolors.LogNorm(vmin=1, vmax=max_hex)
        for p in panels:
            p.hexbin.set_norm(norm)

        grid_x0 = MARGIN_LEFT
        grid_x1 = MARGIN_LEFT + (n_cols - 1) * (block_w + COL_GAP) + m
        mains_y1 = MARGIN_BOTTOM + (n_rows - 1) * (block_h + ROW_GAP) + m
        fig.text((grid_x0 + grid_x1) / 2 / W, (MARGIN_BOTTOM - X_LABEL_OFFSET) / H, X_LABEL,
                 ha="center", va="top", fontsize=LABEL_FONT_SIZE)
        fig.text((MARGIN_LEFT - Y_LABEL_OFFSET) / W, (MARGIN_BOTTOM + mains_y1) / 2 / H, Y_LABEL,
                 ha="right", va="center", rotation=90, fontsize=LABEL_FONT_SIZE)
        for c, model in enumerate(MODELS):
            x0 = MARGIN_LEFT + c * (block_w + COL_GAP)
            fig.text((x0 + m / 2) / W, (H - MARGIN_TOP + COL_TITLE_OFFSET) / H, MODEL_NAMES[model],
                     ha="center", va="bottom", fontsize=TITLE_FONT_SIZE, fontweight="bold")
        for r, volume in enumerate(DATA_VOLUMES):
            y0 = MARGIN_BOTTOM + (n_rows - 1 - r) * (block_h + ROW_GAP)
            fig.text(ROW_LABEL_X / W, (y0 + block_h / 2) / H, f"{volume}%", ha="center",
                     va="center", rotation=90, fontsize=TITLE_FONT_SIZE, fontweight="bold")
        panels[0].hist_top.set_ylabel(HIST_COUNT_LABEL, labelpad=HIST_LABEL_PAD,
                                      fontsize=LABEL_FONT_SIZE)
        panels[-1].hist_right.set_xlabel(HIST_COUNT_LABEL, labelpad=HIST_LABEL_PAD,
                                         fontsize=LABEL_FONT_SIZE)
        span = grid_x1 - grid_x0
        cx0, cx1 = grid_x0 + CBAR_X_FRAC[0] * span, grid_x0 + CBAR_X_FRAC[1] * span
        _legend_and_colorbar(fig, frac, W, H, panels[0].hexbin, max_hex,
                             (grid_x0 + LEGEND_X_FRAC * span, BOTTOM_ROW_Y), 2,
                             (cx0, BOTTOM_ROW_Y - CBAR_HEIGHT / 2, cx1 - cx0, CBAR_HEIGHT))
        files = _save(fig, output_dir, base)
    return panels, files, {"width_in": W, "height_in": H, "main_in": m, "max_count": max_count,
                           "max_hex": max_hex}


# Single plot, distances below the main plot: x label, legend (two lines), color bar
# with its label on top. Text distances stay fixed when the width changes.
SINGLE_LEGEND_BELOW = 0.74
SINGLE_CBAR_BELOW = 1.1
SINGLE_MARGIN_BOTTOM = 1.3
SINGLE_MIN_SCALE = 0.5
SINGLE_X_LABEL = "True AGB\n[tons per 10 x 10 $\\mathrm{m^2}$]"
SINGLE_Y_LABEL = "Predicted AGB\n[tons per 10 x 10 $\\mathrm{m^2}$]"


def single_width_mm() -> float:
    return (MARGIN_LEFT + main_plot_size() + HIST_DIST + HIST_HEIGHT + MARGIN_RIGHT) * 25.4


def plot_single(y_true: np.ndarray, y_pred: np.ndarray, model: str, volume: int,
                output_dir: Path, width_mm: float | None = None, own_scale: bool = False,
                base: str | None = None) -> tuple[Panel, list[Path], dict]:
    """One panel of Fig. 4.4. ``width_mm`` sets the figure width: the plot scales, the text stays."""
    plot_w = main_plot_size() + HIST_DIST + HIST_HEIGHT
    s = 1.0 if width_mm is None else (width_mm / 25.4 - MARGIN_LEFT - MARGIN_RIGHT) / plot_w
    if s < SINGLE_MIN_SCALE:
        # Below about half the size of Fig. 4.4 the fixed-size text no longer fits.
        smallest = (MARGIN_LEFT + MARGIN_RIGHT + SINGLE_MIN_SCALE * plot_w) * 25.4
        raise ConfigError(f"The width must be at least {smallest:.0f} mm.")
    m, hist_h, hist_d = main_plot_size() * s, HIST_HEIGHT * s, HIST_DIST * s
    left, bottom = MARGIN_LEFT, SINGLE_MARGIN_BOTTOM
    W = left + m + hist_d + hist_h + MARGIN_RIGHT
    H = bottom + m + hist_d + hist_h + MARGIN_TOP

    def frac(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / W, y / H, w / W, h / H]

    run_id = f"{model}_{volume}"
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(W, H))
        norm = mcolors.LogNorm(vmin=1, vmax=None if own_scale else FIG_4_4_MAX_HEX)
        panel = _draw_panel(fig, frac, left, bottom, m, run_id, y_true, y_pred, norm,
                            show_x=True, show_y=True, hist_height=hist_h, hist_dist=hist_d)
        max_count = panel.max_count if own_scale else FIG_4_4_MAX_COUNT
        max_hex = panel.max_hex if own_scale else FIG_4_4_MAX_HEX
        _finish_count_axes([panel], max_count)
        panel.hexbin.set_norm(mcolors.LogNorm(vmin=1, vmax=max(max_hex, 1)))
        fig.text((left + m / 2) / W, (H - MARGIN_TOP + COL_TITLE_OFFSET) / H,
                 f"{MODEL_NAMES[model]}, {volume}%", ha="center", va="bottom",
                 fontsize=TITLE_FONT_SIZE, fontweight="bold")
        fig.text((left + m / 2) / W, (bottom - X_LABEL_OFFSET) / H, SINGLE_X_LABEL, ha="center",
                 va="top", fontsize=LABEL_FONT_SIZE, multialignment="center")
        fig.text((left - Y_LABEL_OFFSET) / W, (bottom + m / 2) / H, SINGLE_Y_LABEL, ha="right",
                 va="center", rotation=90, fontsize=LABEL_FONT_SIZE, multialignment="center")
        panel.hist_top.set_ylabel(HIST_COUNT_LABEL, labelpad=HIST_LABEL_PAD,
                                  fontsize=LABEL_FONT_SIZE)
        panel.hist_right.set_xlabel(HIST_COUNT_LABEL, labelpad=HIST_LABEL_PAD,
                                    fontsize=LABEL_FONT_SIZE)
        panel_w = m + hist_d + hist_h
        _legend_and_colorbar(fig, frac, W, H, panel.hexbin, max_hex,
                             (left + panel_w / 2, bottom - SINGLE_LEGEND_BELOW), 1,
                             (left, bottom - SINGLE_CBAR_BELOW - CBAR_HEIGHT / 2, panel_w,
                              CBAR_HEIGHT))
        files = _save(fig, output_dir, base or f"density_{run_id}")
    return panel, files, {"width_in": W, "height_in": H, "main_in": m, "max_count": max_count,
                          "max_hex": max_hex}
