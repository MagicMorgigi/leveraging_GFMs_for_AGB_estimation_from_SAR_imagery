"""AGB maps of targets and predictions for a few test tiles (Fig. 4.1-4.3).

Three layouts: one model over the training data volumes (by volume, which gives
Fig. 4.1-4.3 with the five tiles of the thesis), the three models at one volume
(by model) and one tile over models and volumes (by tile). Every figure is
exactly as wide as the text of the thesis, so it is included at scale 1:1. The
height follows from the number of rows. Layout and styling are those of the
figures in the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
import torch
from matplotlib import ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from gfm_agb import env_check
from gfm_agb.config import DATA_VOLUMES, MODELS, ConfigError, RunConfig
from gfm_agb.data import DataError
from gfm_agb.data.dataset import BiomassDataset
from gfm_agb.data.splits import tile_ids as split_tile_ids
from gfm_agb.data.stats import load_stats
from gfm_agb.evaluation.evaluate import (
    Paths,
    environment_section,
    flash_attention_label,
    precision_label,
    provenance_lines,
)
from gfm_agb.models import anysat
from gfm_agb.models.checkpoints import checkpoint_path
from gfm_agb.models.factory import build_model, set_mode
from gfm_agb.tables import MODEL_NAMES
from gfm_agb.training.checkpoint import load_best_model
from gfm_agb.training.seed import seed_everything

Log = Callable[[str], None]

TARGET = "target"
FIGURE_TILES = ("f6afd8c1", "6b5ff8ab", "532b7f55", "9af4f59a", "dd2a9ba2")
AXIS_LABEL = "BioMassters Tile ID"

TEXT_WIDTH_MM = 154.0
TEXT_HEIGHT_MM = 235.0
TITLE_FONT = (8, "bold")
TITLE_PAD_MM = 2.0
COL_TITLE_FONT = (7, "bold")
COL_TITLE_PAD_MM = 1.2
ROW_LABEL_FONT = (7, "bold")
ROW_LABEL_PAD_MM = 1.2
TILE_ID_FONT = (5, "normal")
AXIS_LABEL_FONT = (6, "normal")
AXIS_LABEL_PAD_MM = 1.2
CMAP = "viridis"
VMIN = 0.0
CBAR_LABEL = "AGB in metric tons per pixel (10 x 10 sqm)"
CBAR_LABEL_FONTSIZE = 6
CBAR_LABEL_PAD_MM = 1.2
CBAR_TICK_FONTSIZE = 5
CBAR_TICK_LENGTH_PT = 2.0
CBAR_TICK_WIDTH_PT = 0.5
CBAR_TICK_PAD_PT = 1.5
CBAR_OUTLINE_WIDTH_PT = 0.5
CBAR_NBINS = 5
CBAR_TICK_STEPS = [1, 2, 2.5, 5, 10]
# Spacing relative to the edge length of one map.
H_GAP_FRAC = 0.165
V_GAP_FRAC = 0.15
CBAR_GAP_FRAC = 0.11
CBAR_WIDTH_FRAC = 0.07
MARGIN_MM = {"left": 0.0, "right": 0.0, "top": 0.5, "bottom": 0.5}
FONT_FAMILY = "DejaVu Sans"
PNG_DPI = 600


@dataclass(frozen=True)
class Plan:
    """What a figure shows: per row a label and the cells (tile ID, run ID or None for the target)."""

    base: str
    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, tuple[tuple[str, str | None], ...]], ...]
    shared_scale: bool = False
    transpose: bool = False
    axis_label: str | None = None
    tile_id_rows: bool = False

    @property
    def run_ids(self) -> list[str]:
        cells = [run_id for _, row in self.rows for _, run_id in row if run_id is not None]
        return list(dict.fromkeys(cells))

    @property
    def tile_ids(self) -> list[str]:
        return list(dict.fromkeys(tile for _, row in self.rows for tile, _ in row))


def _check_order(order: list[str], allowed: list[str], what: str) -> list[str]:
    order = list(order)
    if not order:
        raise ConfigError(f"{what} is empty.")
    duplicates = sorted({o for o in order if order.count(o) > 1})
    if duplicates:
        raise ConfigError(f"{what} contains duplicates: {', '.join(duplicates)}")
    unknown = [o for o in order if o not in allowed]
    if unknown:
        raise ConfigError(f"{what} contains unknown entries {unknown}, allowed: {allowed}")
    return order


def _check_tiles(tiles) -> list[str]:
    return _check_order(list(tiles), list(dict.fromkeys(tiles)), "Tiles")


def _transposed_suffix(transpose: bool) -> str:
    return "_T" if transpose else ""


def by_volume(model: str, tiles=FIGURE_TILES, order: list[str] | None = None,
              transpose: bool = False, base: str | None = None) -> Plan:
    """One model over the training data volumes, one row per tile."""
    tiles = _check_tiles(tiles)
    volumes = [str(v) for v in DATA_VOLUMES]
    order = _check_order(order or [TARGET, *volumes], [TARGET, *volumes], "Order")
    columns = tuple("Target" if c == TARGET else f"{c}%" for c in order)
    rows = tuple((tile, tuple((tile, None if c == TARGET else f"{model}_{c}") for c in order))
                 for tile in tiles)
    return Plan(base or f"agb_maps_by_volume_{model}_{'_'.join(tiles)}{_transposed_suffix(transpose)}",
                MODEL_NAMES[model], columns, rows, transpose=transpose, axis_label=AXIS_LABEL,
                tile_id_rows=True)


def by_model(volume: int, tiles=FIGURE_TILES, order: list[str] | None = None,
             transpose: bool = False) -> Plan:
    """The three models at one training data volume, one row per tile."""
    tiles = _check_tiles(tiles)
    order = _check_order(order or [TARGET, *MODELS], [TARGET, *MODELS], "Order")
    columns = tuple("Target" if c == TARGET else MODEL_NAMES[c] for c in order)
    rows = tuple((tile, tuple((tile, None if c == TARGET else f"{c}_{volume}") for c in order))
                 for tile in tiles)
    return Plan(f"agb_maps_by_model_{volume}_{'_'.join(tiles)}{_transposed_suffix(transpose)}",
                f"{volume}% Training Data Volume", columns, rows, transpose=transpose,
                axis_label=AXIS_LABEL, tile_id_rows=True)


def by_tile(tile: str, order: list[str] | None = None, volumes: list[str] | None = None,
            transpose: bool = False) -> Plan:
    """One tile: rows are the training data volumes, one color scale for all maps."""
    order = _check_order(order or [TARGET, *MODELS], [TARGET, *MODELS], "Order")
    all_volumes = [str(v) for v in DATA_VOLUMES]
    volumes = _check_order(volumes or all_volumes, all_volumes, "Volumes")
    columns = tuple("Target" if c == TARGET else MODEL_NAMES[c] for c in order)
    rows = tuple((f"{v}%", tuple((tile, None if c == TARGET else f"{c}_{v}") for c in order))
                 for v in volumes)
    return Plan(f"agb_maps_by_tile_{tile}{_transposed_suffix(transpose)}", f"Tile {tile}",
                columns, rows, shared_scale=True, transpose=transpose)


FIGURES = {
    "4.1": lambda: by_volume("unet", base="figure_4_1"),
    "4.2": lambda: by_volume("lp", base="figure_4_2"),
    "4.3": lambda: by_volume("mlp", base="figure_4_3"),
}


@dataclass
class Predictions:
    targets: dict[str, np.ndarray] = field(default_factory=dict)
    maps: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    best_epochs: dict[str, int] = field(default_factory=dict)


@torch.no_grad()
def predict(plan: Plan, runs: list[RunConfig], setups: dict[str, env_check.RunSetup],
            paths: Paths, log: Log = print) -> Predictions:
    """Predict the tiles of the plan one at a time (batch size 1)."""
    result = Predictions()
    encoder = None
    anysat_setups = [setups[cfg.run_id] for cfg in runs if cfg.is_anysat]
    if anysat_setups:
        setup = anysat_setups[0]
        log(f"Loading the AnySat encoder (FlashAttention: {flash_attention_label(setup)})")
        encoder = anysat.load_encoder(setup.use_flash_attn, setup.device, paths.anysat_dir)
    for cfg in runs:
        setup = setups[cfg.run_id]
        device = torch.device(setup.device)
        seed_everything(cfg.training.seed)
        model = build_model(cfg, encoder if cfg.is_anysat else None)
        ckpt = load_best_model(checkpoint_path(cfg.run_id, paths.checkpoint_dir), model, log=log)
        model.to(device)
        set_mode(model, False)
        result.best_epochs[cfg.run_id] = ckpt["epoch"]
        dataset = BiomassDataset("test", paths.data_dir, load_stats(cfg.data_volume, paths.root),
                                 paths.root)
        index = {tile: i for i, tile in enumerate(dataset.tile_ids())}
        for tile in plan.tile_ids:
            sar, label, _, _ = dataset[index[tile]]
            with torch.autocast(device_type=device.type, enabled=setup.use_amp):
                pred = model(sar.unsqueeze(0).to(device))
            result.maps[(tile, cfg.run_id)] = pred.float()[0, 0].cpu().numpy()
            result.targets.setdefault(tile, label[0].numpy())
        log(f"  {cfg.run_id} done")
        del model
    missing = [tile for tile in plan.tile_ids if tile not in result.targets]
    if missing:
        dataset = BiomassDataset("test", paths.data_dir, root=paths.root)
        index = {tile: i for i, tile in enumerate(dataset.tile_ids())}
        for tile in missing:
            result.targets[tile] = dataset[index[tile]][1][0].numpy()
    return result


def maps_by_row(plan: Plan, predictions: Predictions) -> list[list[np.ndarray]]:
    return [[predictions.targets[tile] if run_id is None else predictions.maps[(tile, run_id)]
             for tile, run_id in row] for _, row in plan.rows]


def value_ranges(plan: Plan, maps: list[list[np.ndarray]]) -> str:
    """Table of [min, max] per map, as printed while creating the figures of the thesis."""
    lines = [f"{'':<10}" + "".join(f"{c:>18}" for c in plan.columns)]
    for (label, _), row in zip(plan.rows, maps):
        lines.append(f"{label:<10}" + "".join(f"  [{m.min():6.1f},{m.max():6.1f}]" for m in row))
    lines.append("(Ranges [min, max]. Negative values are shown in the color of 0.)")
    return "\n".join(lines)


def _mm2in(v: float) -> float:
    return v / 25.4


def _pt2mm(v: float) -> float:
    return v * 25.4 / 72.0


def _fmt_tick(v: float) -> str:
    return f"{v:g}"


def measure_text_mm(s: str, fontsize: float, fontweight: str = "normal",
                    rotation: float = 0) -> tuple[float, float]:
    """Width and height of the rendered text in mm."""
    fig = Figure(dpi=100)
    canvas = FigureCanvasAgg(fig)
    t = fig.text(0, 0, s, fontsize=fontsize, fontweight=fontweight, rotation=rotation,
                 multialignment="center")
    bb = t.get_window_extent(renderer=canvas.get_renderer())
    return bb.width / fig.dpi * 25.4, bb.height / fig.dpi * 25.4


def cbar_ticks(vmin: float, vmax: float) -> list[float]:
    loc = ticker.MaxNLocator(nbins=CBAR_NBINS, steps=CBAR_TICK_STEPS)
    return [float(t) for t in loc.tick_values(vmin, vmax) if vmin - 1e-9 <= t <= vmax + 1e-9]


def _safe_vmax(maps: list[np.ndarray]) -> float:
    vmax = float(max(np.nanmax(m) for m in maps))
    return vmax if np.isfinite(vmax) and vmax > VMIN else VMIN + 1.0


def _style_colorbar(cb, cax, axis) -> None:
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, p: _fmt_tick(v)))
    axis.set_minor_locator(ticker.NullLocator())
    cax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=CBAR_TICK_LENGTH_PT,
                    width=CBAR_TICK_WIDTH_PT, pad=CBAR_TICK_PAD_PT)
    cb.outline.set_linewidth(CBAR_OUTLINE_WIDTH_PT)


def _render(rows: list[dict], columns: list[str], title: str, shared: bool,
            axis_label: str | None, label_font: tuple) -> tuple[Figure, dict, list[str]]:
    n, ncols = len(rows), len(columns)
    warnings = []
    gl_fs, gl_fw = label_font
    row_dims = [measure_text_mm(r["label"], gl_fs, gl_fw, 90) for r in rows]
    rowlab_w = max(w for w, _ in row_dims)
    rowlab_len = max(h for _, h in row_dims)
    col_dims = [measure_text_mm(c, *COL_TITLE_FONT) for c in columns]
    coltit_w = max(w for w, _ in col_dims)
    coltit_h = max(h for _, h in col_dims)
    title_w, title_h = measure_text_mm(title, *TITLE_FONT)
    ticklab_w = max(measure_text_mm(_fmt_tick(t), CBAR_TICK_FONTSIZE)[0]
                    for r in rows for t in r["ticks"])
    tick_h = measure_text_mm("0123456789", CBAR_TICK_FONTSIZE)[1]
    cblab_w, cblab_len = measure_text_mm(CBAR_LABEL, CBAR_LABEL_FONTSIZE, "normal", 90)
    axlab_w, axlab_len = (measure_text_mm(axis_label, *AXIS_LABEL_FONT, 90)
                          if axis_label else (0.0, 0.0))

    left = (MARGIN_MM["left"] + rowlab_w + ROW_LABEL_PAD_MM
            + ((axlab_w + AXIS_LABEL_PAD_MM) if axis_label else 0.0))
    right_fixed = (_pt2mm(CBAR_TICK_LENGTH_PT) + _pt2mm(CBAR_TICK_PAD_PT) + ticklab_w
                   + CBAR_LABEL_PAD_MM + cblab_w + MARGIN_MM["right"])
    top = MARGIN_MM["top"] + COL_TITLE_PAD_MM + coltit_h + TITLE_PAD_MM + title_h
    # The "0" label sits centered on the lower edge.
    bottom = MARGIN_MM["bottom"] + 0.5 * tick_h

    m = (TEXT_WIDTH_MM - left - right_fixed) / (ncols + (ncols - 1) * H_GAP_FRAC
                                               + CBAR_GAP_FRAC + CBAR_WIDTH_FRAC)
    if m <= 0:
        raise ValueError("No room for the maps.")
    g_h, g_v = H_GAP_FRAC * m, V_GAP_FRAC * m
    cb_gap, cb_w = CBAR_GAP_FRAC * m, CBAR_WIDTH_FRAC * m
    maps_w = ncols * m + (ncols - 1) * g_h
    maps_h = n * m + (n - 1) * g_v
    # A vertical label longer than the block of maps (e.g. a single row) widens the figure
    # evenly at top and bottom.
    need_h = max(cblab_len, axlab_len)
    if need_h > maps_h:
        pad = 0.5 * (need_h - maps_h)
        top, bottom = top + pad, bottom + pad
    content_w = left + maps_w + cb_gap + cb_w + right_fixed
    W = TEXT_WIDTH_MM
    H = top + maps_h + bottom
    x0 = (W - content_w) / 2.0 + left

    if rowlab_len > m:
        warnings.append(f"Row label ({rowlab_len:.1f} mm) is longer than a map ({m:.1f} mm).")
    if coltit_w > m + g_h:
        warnings.append(f"Column title ({coltit_w:.1f} mm) is wider than map and gap "
                        f"({m + g_h:.1f} mm).")
    if title_w > W:
        warnings.append(f"Title ({title_w:.1f} mm) is wider than the figure ({W:.1f} mm).")
    cb_len = maps_h if shared else m
    for r in (rows[:1] if shared else rows):
        if len(r["ticks"]) >= 2:
            spacing = cb_len * (r["ticks"][1] - r["ticks"][0]) / (r["vmax"] - VMIN)
            if spacing < 1.15 * tick_h:
                warnings.append(f"[{r['label']}] Color bar ticks too dense ({spacing:.1f} mm).")

    fig = Figure(figsize=(_mm2in(W), _mm2in(H)), facecolor="white")

    def rect(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / W, y / H, w / W, h / H]

    for r_i, r in enumerate(rows):
        y = bottom + (n - 1 - r_i) * (m + g_v)
        im = None
        for c_i, img in enumerate(r["maps"]):
            x = x0 + c_i * (m + g_h)
            ax = fig.add_axes(rect(x, y, m, m))
            im = ax.imshow(img, cmap=CMAP, vmin=VMIN, vmax=r["vmax"], interpolation="none",
                           aspect="auto")
            ax.set_axis_off()
            if r_i == 0:
                fig.text((x + m / 2) / W, (y + m + COL_TITLE_PAD_MM) / H, columns[c_i],
                         ha="center", va="bottom", fontsize=COL_TITLE_FONT[0],
                         fontweight=COL_TITLE_FONT[1])
        fig.text((x0 - ROW_LABEL_PAD_MM) / W, (y + m / 2) / H, r["label"], rotation=90,
                 ha="right", va="center", fontsize=gl_fs, fontweight=gl_fw)
        if shared and r_i != n - 1:
            continue
        cax = (fig.add_axes(rect(x0 + maps_w + cb_gap, bottom, cb_w, maps_h)) if shared
               else fig.add_axes(rect(x0 + maps_w + cb_gap, y, cb_w, m)))
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks(r["ticks"])
        _style_colorbar(cb, cax, cax.yaxis)

    lx = (x0 + maps_w + cb_gap + cb_w + _pt2mm(CBAR_TICK_LENGTH_PT) + _pt2mm(CBAR_TICK_PAD_PT)
          + ticklab_w + CBAR_LABEL_PAD_MM)
    fig.text(lx / W, (bottom + maps_h / 2) / H, CBAR_LABEL, rotation=90, ha="left",
             va="center", fontsize=CBAR_LABEL_FONTSIZE)
    if axis_label:
        ax_x = x0 - ROW_LABEL_PAD_MM - rowlab_w - AXIS_LABEL_PAD_MM
        fig.text(ax_x / W, (bottom + maps_h / 2) / H, axis_label, rotation=90, ha="right",
                 va="center", fontsize=AXIS_LABEL_FONT[0], fontweight=AXIS_LABEL_FONT[1])
    ty = bottom + maps_h + COL_TITLE_PAD_MM + coltit_h + TITLE_PAD_MM
    fig.text(0.5, ty / H, title, ha="center", va="bottom", fontsize=TITLE_FONT[0],
             fontweight=TITLE_FONT[1])
    if H > TEXT_HEIGHT_MM:
        warnings.append(f"The figure ({H:.1f} mm) is higher than the text area "
                        f"({TEXT_HEIGHT_MM} mm).")
    return fig, {"width_mm": W, "height_mm": H, "map_mm": m}, warnings


def _render_transposed(rows: list[dict], items: list[str], title: str, shared: bool,
                       axis_label: str | None, label_font: tuple) -> tuple[Figure, dict, list[str]]:
    """Rows become columns: the maps of a row are stacked, color bars below each column."""
    ng, ni = len(rows), len(items)
    warnings = []
    gl_fs, gl_fw = label_font
    top_dims = [measure_text_mm(r["label"], gl_fs, gl_fw) for r in rows]
    toplab_w = max(w for w, _ in top_dims)
    toplab_h = max(h for _, h in top_dims)
    side_dims = [measure_text_mm(c, *ROW_LABEL_FONT, 90) for c in items]
    sidelab_w = max(w for w, _ in side_dims)
    sidelab_len = max(h for _, h in side_dims)
    title_w, title_h = measure_text_mm(title, *TITLE_FONT)
    ticklab_w = max(measure_text_mm(_fmt_tick(t), CBAR_TICK_FONTSIZE)[0]
                    for r in rows for t in r["ticks"])
    tick_h = measure_text_mm("0123456789", CBAR_TICK_FONTSIZE)[1]
    tick_off = _pt2mm(CBAR_TICK_LENGTH_PT) + _pt2mm(CBAR_TICK_PAD_PT)
    if shared:
        cblab_w, cblab_len = measure_text_mm(CBAR_LABEL, CBAR_LABEL_FONTSIZE, "normal", 90)
    else:
        cblab_len, cblab_h = measure_text_mm(CBAR_LABEL, CBAR_LABEL_FONTSIZE)
    axlab_w, axlab_h = measure_text_mm(axis_label, *AXIS_LABEL_FONT) if axis_label else (0.0, 0.0)
    ax_extra = (AXIS_LABEL_PAD_MM + axlab_h) if axis_label else 0.0

    W = TEXT_WIDTH_MM
    left = MARGIN_MM["left"] + sidelab_w + ROW_LABEL_PAD_MM
    top = MARGIN_MM["top"] + COL_TITLE_PAD_MM + toplab_h + ax_extra + TITLE_PAD_MM + title_h
    if shared:
        right = tick_off + ticklab_w + CBAR_LABEL_PAD_MM + cblab_w + MARGIN_MM["right"]
        bottom = MARGIN_MM["bottom"] + 0.5 * tick_h
    else:
        # Plus the overhang of the last tick label, determined below.
        right = MARGIN_MM["right"]
        bottom = tick_off + tick_h + CBAR_LABEL_PAD_MM + cblab_h + MARGIN_MM["bottom"]

    def fit(right: float) -> tuple[float, float]:
        m = (W - left - right) / (ng + (ng - 1) * H_GAP_FRAC
                                  + ((CBAR_GAP_FRAC + CBAR_WIDTH_FRAC) if shared else 0.0))
        g_h = H_GAP_FRAC * m
        if not shared and ng > 1:
            # End labels of neighboring color bars (e.g. "400" | "0") must not touch.
            g_min = ticklab_w + 1.0
            if g_h < g_min:
                g_h = g_min
                m = (W - left - right - (ng - 1) * g_h) / ng
        return m, g_h

    def pick_ticks(r: dict, m: float) -> list[float]:
        # Fewer ticks until the labels of a horizontal color bar no longer overlap.
        t = r["ticks"]
        for nb in range(CBAR_NBINS, 0, -1):
            loc = ticker.MaxNLocator(nbins=nb, steps=CBAR_TICK_STEPS)
            t = [float(v) for v in loc.tick_values(VMIN, r["vmax"])
                 if VMIN - 1e-9 <= v <= r["vmax"] + 1e-9]
            if len(t) < 2:
                break
            lw = max(measure_text_mm(_fmt_tick(v), CBAR_TICK_FONTSIZE)[0] for v in t)
            if m * (t[1] - t[0]) / (r["vmax"] - VMIN) >= 1.3 * lw:
                break
        return t

    m, g_h = fit(right)
    if not shared:
        # The right margin depends on how far the last tick label of the last column
        # reaches beyond its color bar, so it takes a few iterations until it is stable.
        for _ in range(5):
            for r in rows:
                r["ticks"] = pick_ticks(r, m)
            last = rows[-1]
            tl = last["ticks"][-1]
            pos = m * (tl - VMIN) / (last["vmax"] - VMIN)
            half = 0.5 * measure_text_mm(_fmt_tick(tl), CBAR_TICK_FONTSIZE)[0]
            new_right = MARGIN_MM["right"] + max(0.0, pos + half - m)
            if abs(new_right - right) < 1e-4:
                break
            right = new_right
            m, g_h = fit(right)
    if m <= 0:
        raise ValueError("No room for the maps.")

    g_v = V_GAP_FRAC * m
    cb_gap, cb_w = CBAR_GAP_FRAC * m, CBAR_WIDTH_FRAC * m
    maps_w = ng * m + (ng - 1) * g_h
    maps_h = ni * m + (ni - 1) * g_v
    if shared and cblab_len > maps_h:
        pad = 0.5 * (cblab_len - maps_h)
        top, bottom = top + pad, bottom + pad
    if shared:
        content_w = left + maps_w + cb_gap + cb_w + right
        y_maps = bottom
        H = top + maps_h + bottom
    else:
        content_w = left + maps_w + right
        y_maps = bottom + cb_w + cb_gap
        H = top + maps_h + cb_gap + cb_w + bottom
    x0 = (W - content_w) / 2.0 + left

    if axis_label and axlab_w > maps_w:
        warnings.append(f"Axis label ({axlab_w:.1f} mm) is wider than the maps ({maps_w:.1f} mm).")
    if not shared and cblab_len > W - 2 * MARGIN_MM["left"]:
        warnings.append(f"Color bar label ({cblab_len:.1f} mm) is wider than the figure.")
    if sidelab_len > m:
        warnings.append(f"Row label ({sidelab_len:.1f} mm) is longer than a map ({m:.1f} mm).")
    if toplab_w > m + 0.5 * g_h:
        warnings.append(f"Column title ({toplab_w:.1f} mm) leaves too little room to the next "
                        f"column (map {m:.1f} mm).")
    if title_w > W:
        warnings.append(f"Title ({title_w:.1f} mm) is wider than the figure ({W:.1f} mm).")
    for r in (rows[:1] if shared else rows):
        if len(r["ticks"]) >= 2:
            cb_len = maps_h if shared else m
            spacing = cb_len * (r["ticks"][1] - r["ticks"][0]) / (r["vmax"] - VMIN)
            need = (1.15 * tick_h if shared else
                    1.15 * max(measure_text_mm(_fmt_tick(v), CBAR_TICK_FONTSIZE)[0]
                               for v in r["ticks"]))
            if spacing < need:
                warnings.append(f"[{r['label']}] Color bar ticks too dense ({spacing:.1f} mm).")

    fig = Figure(figsize=(_mm2in(W), _mm2in(H)), facecolor="white")

    def rect(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / W, y / H, w / W, h / H]

    im = None
    for g_i, r in enumerate(rows):
        x = x0 + g_i * (m + g_h)
        for i_i, img in enumerate(r["maps"]):
            y = y_maps + (ni - 1 - i_i) * (m + g_v)
            ax = fig.add_axes(rect(x, y, m, m))
            im = ax.imshow(img, cmap=CMAP, vmin=VMIN, vmax=r["vmax"], interpolation="none",
                           aspect="auto")
            ax.set_axis_off()
            if i_i == 0:
                fig.text((x + m / 2) / W, (y + m + COL_TITLE_PAD_MM) / H, r["label"],
                         ha="center", va="bottom", fontsize=gl_fs, fontweight=gl_fw)
            if g_i == 0:
                fig.text((x0 - ROW_LABEL_PAD_MM) / W, (y + m / 2) / H, items[i_i], rotation=90,
                         ha="right", va="center", fontsize=ROW_LABEL_FONT[0],
                         fontweight=ROW_LABEL_FONT[1])
        if not shared:
            cax = fig.add_axes(rect(x, y_maps - cb_gap - cb_w, m, cb_w))
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_ticks(r["ticks"])
            _style_colorbar(cb, cax, cax.xaxis)

    if shared:
        cax = fig.add_axes(rect(x0 + maps_w + cb_gap, y_maps, cb_w, maps_h))
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks(rows[0]["ticks"])
        _style_colorbar(cb, cax, cax.yaxis)
        lx = x0 + maps_w + cb_gap + cb_w + tick_off + ticklab_w + CBAR_LABEL_PAD_MM
        fig.text(lx / W, (y_maps + maps_h / 2) / H, CBAR_LABEL, rotation=90, ha="left",
                 va="center", fontsize=CBAR_LABEL_FONTSIZE)
    else:
        ly = y_maps - cb_gap - cb_w - tick_off - tick_h - CBAR_LABEL_PAD_MM
        fig.text((x0 + maps_w / 2) / W, ly / H, CBAR_LABEL, ha="center", va="top",
                 fontsize=CBAR_LABEL_FONTSIZE)
    if axis_label:
        ay = y_maps + maps_h + COL_TITLE_PAD_MM + toplab_h + AXIS_LABEL_PAD_MM
        fig.text((x0 + maps_w / 2) / W, ay / H, axis_label, ha="center", va="bottom",
                 fontsize=AXIS_LABEL_FONT[0], fontweight=AXIS_LABEL_FONT[1])
    ty = y_maps + maps_h + COL_TITLE_PAD_MM + toplab_h + ax_extra + TITLE_PAD_MM
    fig.text(0.5, ty / H, title, ha="center", va="bottom", fontsize=TITLE_FONT[0],
             fontweight=TITLE_FONT[1])
    if H > TEXT_HEIGHT_MM:
        warnings.append(f"The figure ({H:.1f} mm) is higher than the text area "
                        f"({TEXT_HEIGHT_MM} mm).")
    return fig, {"width_mm": W, "height_mm": H, "map_mm": m}, warnings


def render(plan: Plan, maps: list[list[np.ndarray]], output_dir: Path) -> tuple[dict, list[str], list[Path]]:
    """Draw the figure and save it as PDF and PNG. Return layout, warnings and files."""
    rows = [{"label": label, "maps": row, "vmax": _safe_vmax(row)}
            for (label, _), row in zip(plan.rows, maps)]
    if plan.shared_scale:
        vmax = max(r["vmax"] for r in rows)
        for r in rows:
            r["vmax"] = vmax
    for r in rows:
        r["ticks"] = cbar_ticks(VMIN, r["vmax"])
    label_font = TILE_ID_FONT if plan.tile_id_rows else (
        COL_TITLE_FONT if plan.transpose else ROW_LABEL_FONT)
    output_dir.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"font.family": FONT_FAMILY, "pdf.fonttype": 42,
                                "ps.fonttype": 42}):
        draw = _render_transposed if plan.transpose else _render
        fig, layout, warnings = draw(rows, list(plan.columns), plan.title, plan.shared_scale,
                                     plan.axis_label, label_font)
        files = []
        for fmt in ("pdf", "png"):
            path = output_dir / f"{plan.base}.{fmt}"
            fig.savefig(path, dpi=PNG_DPI, facecolor="white")
            files.append(path)
    return layout, warnings, files


def info_text(plan: Plan, runs: list[RunConfig], setups: dict[str, env_check.RunSetup],
              predictions: Predictions, ranges: str, layout: dict, root: Path | None = None) -> str:
    """Content of ``<base>.txt`` next to the figure: runs, value ranges and environment."""
    lines = ["=== Figure ===", f"title        : {plan.title}",
             f"tiles        : {' '.join(plan.tile_ids)}",
             f"size_mm      : {layout['width_mm']:.1f} x {layout['height_mm']:.1f} "
             f"(map {layout['map_mm']:.1f})",
             "", "=== Runs ==="]
    for cfg in runs:
        setup = setups[cfg.run_id]
        details = f"best epoch {predictions.best_epochs[cfg.run_id]}, {precision_label(setup)}"
        if cfg.is_anysat:
            details += f", FlashAttention: {flash_attention_label(setup)}"
        if setup.fallbacks:
            details += f", fallbacks: {', '.join(setup.fallbacks)}"
        lines.append(f"{cfg.run_id:<13}: {details}")
    lines += ["", "=== Value ranges ===", ranges, ""]
    lines += [*environment_section(), *provenance_lines(root)]
    return "\n".join(lines) + "\n"


def check_plan(plan: Plan, root: Path | None = None) -> None:
    test_ids = set(split_tile_ids("test", root))
    unknown = [t for t in plan.tile_ids if t not in test_ids]
    if unknown:
        raise DataError(f"Not in the test set: {', '.join(unknown)}")
