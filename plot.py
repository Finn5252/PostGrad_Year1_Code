# libraries

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from geometry import foil_outline
from settings import RHO, RUN_DIR

# settings

FIELD_DIR = RUN_DIR / "fields"
FIG_DIR = RUN_DIR / "figures"
PARITY_FILE = RUN_DIR / "parity_test.npz" # every case in the split, subsampled
FORCES_FILE = RUN_DIR / "forces_test.json" # written by forces.py

GRID_N = 400 # interpolation grid resolution along x
SMOOTH_SIGMA = 1.5 # gaussian smoothing of the interpolated grid
N_CONTOURS = 25

DRAW_FOIL = True # draw the analytic outline

MASK_RADIUS = 0.01 # grid points further than this from any cell centre are masked

DPI = 150

# paper figures (parity, force parity, history) are drawn at their printed size,
# so include them unscaled: width=\columnwidth or \textwidth
COL_W = 3.5 # one column of a two-column paper, inches
PAGE_W = 7.2 # full page width, inches
PAPER_DPI = 300 # for the png, and for the rasterised scatter inside the pdf/svg
PAPER_FORMATS = ("png", "pdf", "svg")

PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42, # embed TrueType, which journals ask for
    "svg.fonttype": "none", # keep text as editable text in the svg
}

# name, unit, scale factor, colour map
FIELD_LABELS = {
    "static_pressure": ("Pressure", "kPa", 1e-3, "autumn_r"),
    "x_velocity": ("x velocity", "m/s", 1.0, "viridis"),
    "y_velocity": ("y velocity", "m/s", 1.0, "viridis"),
    "velocity_magnitude": ("Velocity magnitude", "m/s", 1.0, "viridis"),
}
DEFAULT_FIELD = ("", "", 1.0, "viridis") # for a field with no entry above

# file name, name, symbol, error band drawn
FORCE_LABELS = {
    "Cl": ("lift", "lift coefficient", "$C_l$", 0.05),
    "Cdp": ("pressure_drag", "pressure drag coefficient", "$C_{d,p}$", 0.10),
    "Cdf": ("friction_drag", "friction drag coefficient", "$C_{d,f}$", 0.05),
    "Cd": ("total_drag", "total drag coefficient", "$C_d$", 0.05),
}


def load_case(path: Path) -> dict:
    # allow_pickle because the column names are stored as an object array of strings
    z = np.load(path, allow_pickle = True)
    return {
        "x": z["x"],
        "y": z["y"],
        "pred": z["pred"],
        "true": z["true"],
        "scalars": z["scalars"],
        "target_columns": [str(c) for c in z["target_columns"]],
        "scalar_columns": [str(c) for c in z["scalar_columns"]],
        "dp_id": int(path.stem.replace("dp", "")),
    }


def to_grid(x, y, values):
    "Interpolate scattered cell-centre values onto a regular grid, masking empty regions"
    xi = np.linspace(x.min(), x.max(), GRID_N)
    # aspect keeps the grid cells square, so the contours are not distorted
    aspect = (y.max() - y.min()) / (x.max() - x.min())
    yi = np.linspace(y.min(), y.max(), max(int(GRID_N * aspect), 50))
    XI, YI = np.meshgrid(xi, yi)

    ZI = griddata((x, y), values, (XI, YI), method = "linear")

    # mask grid points with no nearby data, e.g. inside the foil
    tree = cKDTree(np.stack([x, y], axis = 1))
    dist, _ = tree.query(np.stack([XI.ravel(), YI.ravel()], axis = 1))
    ZI = np.ma.masked_where(
        (dist.reshape(XI.shape) > MASK_RADIUS) | np.isnan(ZI), ZI
    )

    if SMOOTH_SIGMA > 0:
        # normalised convolution: values and mask are smoothed separately and divided, so masked cells do not leak in
        filled = ZI.filled(np.nan)
        valid = ~np.isnan(filled)
        smoothed = filled.copy()
        smoothed[~valid] = 0.0
        num = gaussian_filter(smoothed, SMOOTH_SIGMA)
        den = gaussian_filter(valid.astype(float), SMOOTH_SIGMA)
        with np.errstate(invalid = "ignore", divide = "ignore"):
            out = num / den
        ZI = np.ma.masked_where(~valid, out)

    return XI, YI, ZI


def case_outline(case: dict) -> np.ndarray:
    "The foil of a case, rebuilt from its scalars"
    names = case["scalar_columns"]
    return foil_outline(*(float(case["scalars"][names.index(n)]) for n in ("m", "p", "t", "AoA")))


def draw_foil(ax, case: dict) -> None:
    xy = case_outline(case)
    # z order 5 puts it over the contours
    ax.fill(xy[:, 0], xy[:, 1], facecolor = "white", edgecolor = "k",
            linewidth = 0.8, zorder = 5)


def case_title(case: dict) -> str:
    pairs = zip(case["scalar_columns"], case["scalars"])
    return f"dp {case['dp_id']}  (" + ", ".join(f"{n}={v:.3g}" for n, v in pairs) + ")"


def plot_contours(case: dict, field_index: int) -> None:
    "Predicted and actual, on a shared colour scale"
    name = case["target_columns"][field_index]
    label, unit, scale, cmap = FIELD_LABELS.get(name, (name,) + DEFAULT_FIELD[1:])

    pred = case["pred"][:, field_index] * scale
    true = case["true"][:, field_index] * scale
    # Shared levels across both panels. With independent scales the two would look alike
    lo, hi = min(pred.min(), true.min()), max(pred.max(), true.max())
    levels = np.linspace(lo, hi, N_CONTOURS)

    XI, YI, ZP = to_grid(case["x"], case["y"], pred)
    _, _, ZT = to_grid(case["x"], case["y"], true)

    fig, ax = plt.subplots(2, 1, figsize = (9, 7), sharex = True, sharey = True)

    for a, Z, title in ((ax[0], ZP, "Predicted"), (ax[1], ZT, "Actual (CFD)")):
        cf = a.contourf(XI, YI, Z, levels = levels, cmap = cmap, extend = "both")
        a.contour(XI, YI, Z, levels = levels, colors = "k", linewidths = 0.25)
        if DRAW_FOIL:
            draw_foil(a, case)
        a.set_title(title)
        a.set_ylabel("y")
        a.set_aspect("equal")
        fig.colorbar(cf, ax = a, label = f"{label} [{unit}]" if unit else label)

    ax[1].set_xlabel("x")

    fig.suptitle(f"{label} -- {case_title(case)}", fontsize = 10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"dp{case['dp_id']}_{name}_contours.png", dpi = DPI, bbox_inches = "tight")
    plt.close(fig)


def plot_error(case: dict, field_index: int) -> None:
    "Signed difference, with the case NMAPE annotated"
    name = case["target_columns"][field_index]
    label, unit, scale, _ = FIELD_LABELS.get(name, (name,) + DEFAULT_FIELD[1:])

    # computed on raw Pa and m/s
    pred = case["pred"][:, field_index]
    true = case["true"][:, field_index]

    # the same per-case reference as the NMAPE in evaluate.py
    v_in = float(case["scalars"][case["scalar_columns"].index("V_in")])
    ref = 0.5 * RHO * v_in**2 if name == "static_pressure" else v_in
    nmape = 100.0 * float(np.abs(pred - true).mean() / ref)
    worst = 100.0 * float(np.abs(pred - true).max() / ref)

    diff = (pred - true) * scale
    span = np.abs(diff).max()

    fig, ax = plt.subplots(figsize = (9, 4))
    XI, YI, ZD = to_grid(case["x"], case["y"], diff)
    # diverging map on symmetric limits: red is over-prediction, blue under
    cf = ax.contourf(XI, YI, ZD, levels = np.linspace(-span, span, 41),
                     cmap = "RdBu_r", extend = "both")
    #ax.set_title(f"Predicted - actual   NMAPE = {nmape:.3f}%   "
                 #f"worst node = {worst:.2f}%")
    if DRAW_FOIL:
        draw_foil(ax, case)
    fig.colorbar(cf, ax = ax, label = f"difference [{unit}]" if unit else "difference")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.text(0.01, -0.28, f"max |error| = {span:.4g} {unit},  "
            f"normalised by {'0.5*rho*V_in^2' if name == 'static_pressure' else 'V_in'}"
            f" = {ref:.4g}",
            transform = ax.transAxes, fontsize = 8, color = "0.35")

    fig.suptitle(f"{label} error -- {case_title(case)}", fontsize = 10)
    fig.tight_layout()
    out = FIG_DIR / f"dp{case['dp_id']}_{name}_error.png"
    fig.savefig(out, dpi = DPI, bbox_inches = "tight")
    plt.close(fig)
    print(f"[plot] {out.name}  NMAPE={nmape:.3f}%")


def _save_paper(fig, stem: str) -> None:
    "Save a paper figure in every format in PAPER_FORMATS."
    for fmt in PAPER_FORMATS:
        fig.savefig(FIG_DIR / f"{stem}.{fmt}", dpi = PAPER_DPI, bbox_inches = "tight")


def _thin_to_pixels(x, y, c, n = 1500, seed = 0):
    """
    Keep one randomly chosen point per tiny cell (n per axis, finer than the
    printed pixels), sorted by c so the highest values are drawn last, on top.
    Thinning makes it draw far faster and looks the same.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    x, y, c = x[perm], y[perm], c[perm]
    qx = ((x - x.min()) / (np.ptp(x) or 1) * (n - 1)).astype(np.int64)
    qy = ((y - y.min()) / (np.ptp(y) or 1) * (n - 1)).astype(np.int64)
    _, keep = np.unique(qx * n + qy, return_index = True)
    keep = keep[np.argsort(c[keep], kind = "stable")] # high camber on top
    return x[keep], y[keep], c[keep]


def _panel_letter(ax, k: int) -> None:
    "(a), (b), ... in the lower right corner, for referring to panels in the text."
    ax.text(0.97, 0.04, f"({chr(ord('a') + k)})", transform = ax.transAxes,
            ha = "right", va = "bottom")


def _field_panel(ax, points, name):
    "One parity panel: predicted against actual at every cell, shaded by camber (highest on top)."
    label, unit, _, _ = FIELD_LABELS.get(name, (name,) + DEFAULT_FIELD[1:])
    x, y, c = points
    # larger, semi-transparent points, high camber on top
    sc = ax.scatter(x, y, c = c, s = 3, alpha = 0.6,
                    linewidths = 0, cmap = "viridis", vmin = 0.0, vmax = 0.04,
                    rasterized = True)

    # one range for both axes, so the 1:1 line runs corner to corner
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    line = np.array([lo, hi])
    ax.plot(line, line, "r--", label = "1:1 line")
    # true relative bands
    ax.plot(line, line * 1.1, "k--", linewidth = 0.6, label = "+10% error")
    ax.plot(line, line * 0.9, "k--", linewidth = 0.6, label = "-10% error")
    ax.set_xlim(line)
    ax.set_ylim(line)
    ax.set_xlabel(f"Actual {label.lower()} [{unit}]" if unit else f"Actual {label}")
    ax.set_ylabel(f"Predicted {label.lower()} [{unit}]" if unit else f"Predicted {label}")
    ax.set_aspect("equal", adjustable = "box")
    ax.grid(True, linewidth = 0.4, alpha = 0.5)
    ax.legend(loc = "upper left", frameon = True)
    return sc


@plt.rc_context(PAPER_RC)
def plot_parity() -> None:
    "Predicted against actual for every case in the split: all fields in one figure, and one figure per field."
    if not PARITY_FILE.exists():
        print(f"[plot] no {PARITY_FILE.name}, skipping parity "
              "(run evaluate.py with PARITY_ALL = True)")
        return

    z = np.load(PARITY_FILE, allow_pickle = True)
    pred, true, camber = z["pred"], z["true"], z["camber"]
    names = [str(c) for c in z["target_columns"]]

    points = []
    for k, name in enumerate(names):
        scale = FIELD_LABELS.get(name, DEFAULT_FIELD)[2]
        points.append(_thin_to_pixels(true[:, k] * scale, pred[:, k] * scale, camber))

    # one column wide with panels stacked, or full width in two columns for more than two fields.
    # constrained layout makes room for the shared colourbar
    cols = 1 if len(names) <= 2 else 2
    rows = -(-len(names) // cols) # rounded up
    fig, axes = plt.subplots(rows, cols, figsize = (COL_W if cols == 1 else PAGE_W, 2.75 * rows + 0.6),
                             layout = "constrained", squeeze = False)
    ax = axes.ravel()
    for unused in ax[len(names):]:
        unused.set_visible(False)
    for k, name in enumerate(names):
        sc = _field_panel(ax[k], points[k], name)
        _panel_letter(ax[k], k)
    fig.colorbar(sc, ax = ax, label = "maximum camber [m]", location = "bottom",
                 shrink = 0.8, aspect = 30)
    _save_paper(fig, "parity")
    plt.close(fig)

    for name, pts in zip(names, points):
        fig, a = plt.subplots(figsize = (COL_W, 3.6), layout = "constrained")
        sc = _field_panel(a, pts, name)
        fig.colorbar(sc, ax = a, label = "maximum camber [m]", location = "bottom",
                     shrink = 0.8, aspect = 30)
        _save_paper(fig, f"parity_{name}")
        plt.close(fig)
    print(f"[plot] parity  {', '.join(names)}")


def _force_panel(ax, true, pred, v_in, label, symbol, band):
    "One parity panel: predicted against CFD, one point per case."
    err = pred - true
    mean_abs = float(np.abs(err).mean())
    rel = float(100.0 * (
        np.abs(err) / np.maximum(np.abs(true), 1e-12)
    ).mean())
    bias = float(err.mean())

    sc = ax.scatter(
        true, pred, c=v_in, s=10, cmap="plasma",
        edgecolor="k", linewidth=0.25, zorder=3
    )

    lo = min(true.min(), pred.min())
    hi = max(true.max(), pred.max())
    pad = 0.05 * (hi - lo) if hi > lo else 0.05
    line = np.array([lo - pad, hi + pad])

    ax.plot(line, line, "r--",
            label="1:1 line", zorder=2)
    ax.plot(line, line * (1 + band), "k--", linewidth=0.6,
            label=rf"$\pm${band:.0%} error", zorder=2)
    ax.plot(line, line * (1 - band), "k--", linewidth=0.6, zorder=2)

    ax.set_xlim(line)
    ax.set_ylim(line)
    # the full name goes in the caption; the symbol keeps the label short
    ax.set_xlabel(f"CFD {symbol}")
    ax.set_ylabel(f"Predicted {symbol}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left")
    #ax.set_title(
        #f"{label}\nmean |error| = {mean_abs:.5f} ({rel:.2f}%), "
        #f"bias = {bias:+.5f}",
        #fontsize=10
    #)
    return sc, rel


@plt.rc_context(PAPER_RC)
def plot_force_parity() -> None:
    "Integrated forces, predicted against CFD: lift and pressure drag together, and one figure per force."
    if not FORCES_FILE.exists():
        print(
            f"[plot] no {FORCES_FILE.name}, "
            "skipping force parity (run forces.py)"
        )
        return

    rows = json.loads(FORCES_FILE.read_text())
    v_in = np.array([r["V_in"] for r in rows])

    def panel(ax, name):
        _, label, symbol, band = FORCE_LABELS[name]
        true = np.array([r[f"{name}_cfd"] for r in rows])
        pred = np.array([r[f"{name}_pred"] for r in rows])
        return _force_panel(ax, true, pred, v_in, label, symbol, band)

    # one column wide, panels stacked
    fig, ax = plt.subplots(2, 1, figsize=(COL_W, 6.3), layout="constrained")
    for k, name in enumerate(("Cl", "Cdp")):
        sc, _ = panel(ax[k], name)
        _panel_letter(ax[k], k)
    fig.colorbar(
        sc, ax=ax, label="inlet velocity [m/s]", location="bottom",
        shrink=0.8, aspect=30
    )
    _save_paper(fig, "force_parity")
    plt.close(fig)

    for name, (stem, label, _, _) in FORCE_LABELS.items():
        if f"{name}_cfd" not in rows[0]:
            print(f"[plot] no {label} in {FORCES_FILE.name}, run forces.py again")
            continue
        fig, a = plt.subplots(figsize=(COL_W, 3.6), layout="constrained")
        sc, rel = panel(a, name)
        fig.colorbar(
            sc, ax=a, label="inlet velocity [m/s]", location="bottom",
            shrink=0.8, aspect=30
        )
        _save_paper(fig, f"parity_{stem}")
        plt.close(fig)
        print(f"[plot] parity_{stem}  mean error {rel:.2f}%")


@plt.rc_context(PAPER_RC)
def plot_history() -> None:
    "Training and validation loss against epoch"
    path = RUN_DIR / "history.csv"
    if not path.exists():
        print(f"[plot] no history.csv in {RUN_DIR}, skipping")
        return

    epochs, train, val, test, lr = [], [], [], [], []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            epochs.append(int(row["epoch"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]))
            test.append(float(row["test_loss"]))
            lr.append(float(row["lr"]))

    # one column wide
    fig, ax = plt.subplots(figsize = (COL_W, 2.5), layout = "constrained")
    ax.semilogy(epochs, train, label = "training")
    ax.semilogy(epochs, val, label = "validation")
    # all-NaN when LOG_TEST_EACH_EPOCH is False
    if not np.all(np.isnan(test)):
        ax.semilogy(epochs, test, label = "test")

    best = int(np.nanargmin(val))
    ax.axvline(epochs[best], color = "k", linestyle = ":", linewidth = 0.6)
    ax.annotate(f"best epoch {epochs[best]}\nval = {val[best]:.2e}",
                xy = (epochs[best], val[best]), xytext = (-4, 45),
                textcoords = "offset points", fontsize = 7, ha = "right",
                bbox = dict(boxstyle = "square,pad=0.2", fc = "white", ec = "none"))

    # mark the learning-rate decay steps
    #for i in range(1, len(lr)):
        #if lr[i] < lr[i - 1]:
            #ax.axvline(epochs[i], color = "grey", linestyle = "--", linewidth = 0.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, which = "both", alpha = 0.2)
    _save_paper(fig, "history")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents = True, exist_ok = True)

    paths = sorted(FIELD_DIR.glob("dp*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no .npz files in {FIELD_DIR} -- run evaluate.py with EXPORT_CASES > 0"
        )
    cases = [load_case(p) for p in paths]

    # two figures per field per case: the fields themselves, and where they differ
    for case in cases:
        for k in range(len(case["target_columns"])):
            plot_contours(case, k)
            plot_error(case, k)

    # entire test split
    plot_parity()
    plot_force_parity()
    plot_history()
    print(f"[plot] figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
