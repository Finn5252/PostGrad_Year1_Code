# libraries

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.loader import DataLoader

from data import CropBox, DataConfig, build_splits, targets_to_physical
from evaluate import DEVICE, check_scalers
from geometry import CHORD, WALL_PANELS, first_cells, foil_outline, naca4_profile, panels
from model import GCNSurrogate, GCNSurrogateConfig
from plot import PAGE_W, COL_W, PAPER_DPI, PAPER_FORMATS, PAPER_RC, _panel_letter
from settings import H5_PATH, RHO

"""
Surface Cp of the CFD, the baseline and the drag-loss model on one reference foil, plus every foil in
the split. The point it makes: the drag loss lowers the net pressure-drag error by cancelling errors of
opposite sign around the surface, while the surface Cp itself, and the lift, get worse.

Cdp = -(1/c) * sum Cp n_x ds, so the net Cdp error is the sum of the panel errors dCp n_x ds. The gross
error sum |dCp n_x ds| is what it would be with no cancellation; a model that is right for the right
reasons lowers both, one that is right for the wrong reasons lowers only the net.
"""

# settings

BASE = Path(r"C:\Users\Finn Beckert\Documents\University\Masters\model_training\cosine\Normalisation")
RUNS = {
    "baseline": BASE,
    "drag loss": BASE / "dragloss_cov",
}
SPLIT = "val" # "train", "val" or "test"
REF_DP = None # dp_id of the reference foil, or None to pick it automatically
OUT_DIR = BASE / "dragloss_cov" / "cp_compare"

LE_REGION = 0.1 # x/c below which a panel counts as leading-edge region in the summary
DEV_FACTOR = 2.0 # flagged where the smoothed drag-loss dCp > DEV_FACTOR x the baseline's Cp RMS error on that foil
DEV_SMOOTH = 7 # panels in the running mean of dCp
DEV_MIN_PANELS = 3 # a region needs at least this many flagged panels to be shaded
DEV_GAP = 0.01 # flagged panels closer than this in x/c are shaded as one region
ZOOM_HALF = 0.03 # half width in x/c of the inset, centred on the largest drag-loss deviation

FULL_FIGURES = False # also draw the four-panel reference figure and the per-foil scatter
SHOW_TITLE = True # title on the running-total figure; turn off for a paper, where the caption says it
RUNNING_X = "x" # x-axis of the running-total figure: "s" arc length s/c, or "x" chordwise x/c on each surface

COLORS = {"CFD": "black", "baseline": "tab:blue", "drag loss": "tab:orange"}


# model loading

def load_model(run_dir: Path) -> tuple[GCNSurrogate, DataConfig]:
    "evaluate.load_run, but for any run directory rather than settings.RUN_DIR"
    saved = json.loads((run_dir / "config.json").read_text())
    d = saved["data"]
    data_cfg = DataConfig(
        h5_path = H5_PATH,
        node_columns = tuple(d["node_columns"]),
        target_columns = tuple(d["target_columns"]),
        scalar_columns = tuple(d["scalar_columns"]),
        crop = CropBox(**d["crop"]) if d.get("crop") else None,
        graph = d.get("graph", "knn"),
        knn_k = d["knn_k"],
        cache_dir = d["cache_dir"],
        split_fractions = tuple(d["split_fractions"]),
        split_seed = d["split_seed"],
        target_normalisation = d.get("target_normalisation", "none"),
        rho = d.get("rho", RHO),
    )
    check_scalers(data_cfg, run_dir)
    model = GCNSurrogate(GCNSurrogateConfig(**saved["model"])).to(DEVICE)
    ckpt = torch.load(run_dir / "best.pt", map_location = DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[cp] {run_dir.name}: epoch {ckpt['epoch']}, val loss {ckpt['val_loss']:.4e}")
    return model, data_cfg


def same_data(a: DataConfig, b: DataConfig) -> bool:
    "Both runs must see the same cases, crop, graphs and normalisation for the comparison to be fair"
    keys = ("node_columns", "target_columns", "scalar_columns", "crop", "graph", "knn_k",
            "split_fractions", "split_seed", "target_normalisation", "rho")
    return all(getattr(a, k) == getattr(b, k) for k in keys)


# surface panels

def surface_panels(s: dict, nodes: np.ndarray) -> dict:
    "Wall face of every first cell, as in forces.py, plus its x/c, side and arc length from the outline"
    design = (s["m"], s["p"], s["t"], s["AoA"])
    cell, _, normal, ds, _ = first_cells(nodes, design)
    mid, _, length = panels(foil_outline(*design, n = WALL_PANELS))

    flat = naca4_profile(*design[:3], n = WALL_PANELS)
    keep = np.linalg.norm(np.roll(flat, -1, axis = 0) - flat, axis = 1) > 1e-12 # as in panels()
    idx = np.flatnonzero(keep) # segment k joins outline points k and k+1
    flat_mid = 0.5 * (flat + np.roll(flat, -1, axis = 0))[keep]
    # points 0..n-1 are the upper surface LE->TE, n..2n-1 the lower surface TE->LE
    side = np.where(idx < WALL_PANELS - 1, "upper", np.where(idx >= WALL_PANELS, "lower", "te"))

    # arc length from the leading edge, negative on the lower surface, for the running total
    s_arc = np.zeros(len(length))
    up, lo = side == "upper", side == "lower"
    s_arc[up] = np.cumsum(length[up]) - 0.5 * length[up]
    s_arc[lo] = -(np.cumsum(length[lo][::-1]) - 0.5 * length[lo][::-1])[::-1]
    s_arc[side == "te"] = np.nan

    # each cell takes these from the outline segment nearest to it, in the order of the outline
    k = cKDTree(mid).query(nodes[cell, :2])[1]
    o = np.argsort(k, kind = "stable")
    k = k[o]
    return {"cell": cell[o], "normal": normal[o], "ds": ds[o], "x": flat_mid[k, 0] / CHORD, "side": side[k],
            "s": s_arc[k] / CHORD}


def surface_cp(pressure: dict[str, np.ndarray], pan: dict, q: float) -> tuple[dict, np.ndarray]:
    "Cp in the first cell of each panel, for the CFD and each model"
    return {name: p[pan["cell"]] / q for name, p in pressure.items()}, np.ones(len(pan["cell"]), dtype = bool)


# metrics

def case_metrics(cp: dict, pan: dict, ok: np.ndarray) -> dict:
    nx_ds = pan["normal"][:, 0] * pan["ds"] / CHORD
    ny_ds = pan["normal"][:, 1] * pan["ds"] / CHORD
    w = pan["ds"] * ok
    le = (pan["x"] < LE_REGION) & ok
    out = {
        "Cdp_cfd": float(-(cp["CFD"] * nx_ds)[ok].sum()),
        "Cl_cfd": float(-(cp["CFD"] * ny_ds)[ok].sum()),
    }
    for name in RUNS:
        dcp = cp[name] - cp["CFD"]
        contrib = -dcp * nx_ds # this panel's share of the Cdp error
        out[name] = {
            "Cdp_error": float(contrib[ok].sum()),
            "Cdp_gross_error": float(np.abs(contrib[ok]).sum()),
            "Cdp_error_upstream_facing": float(contrib[ok & (nx_ds < 0)].sum()),
            "Cdp_error_downstream_facing": float(contrib[ok & (nx_ds > 0)].sum()),
            "Cl_error": float(-(dcp * ny_ds)[ok].sum()),
            "Cp_rms": float(np.sqrt((w * dcp**2).sum() / w.sum())),
            "Cp_rms_le": float(np.sqrt((pan["ds"][le] * dcp[le]**2).sum() / pan["ds"][le].sum())),
        }
    return out


@torch.no_grad()
def collect() -> list[dict]:
    "Run both models over the split and keep the surface Cp and metrics of every case"
    models, cfgs = {}, {}
    for name, run_dir in RUNS.items():
        models[name], cfgs[name] = load_model(run_dir)
    a, b = cfgs.values()
    if not same_data(a, b):
        raise ValueError("the two runs use different data settings, so their cases are not comparable")

    train_ds, val_ds, test_ds, scalers, store = build_splits(a, verbose = False)
    dataset = {"train": train_ds, "val": val_ds, "test": test_ds}[SPLIT]
    names = list(scalers.scalar_columns)
    i_p = list(scalers.target_columns).index("static_pressure")
    node_columns = [list(scalers.node_columns).index(n) for n in ("x", "y", "cell_volume")]

    cases = []
    for k, batch in enumerate(DataLoader(dataset, batch_size = 1)):
        batch = batch.to(DEVICE)
        pressure = {"CFD": targets_to_physical(batch.y.double(), batch, scalers).cpu().numpy()[:, i_p]}
        for name, model in models.items():
            pred = model(batch.x, batch.edge_index, batch.scalars, batch.batch)
            pressure[name] = targets_to_physical(pred.double(), batch, scalers).cpu().numpy()[:, i_p]

        raw = scalers.scalar.inverse_transform(batch.scalars.cpu().numpy())[0]
        s = {n: float(raw[names.index(n)]) for n in ("m", "p", "t", "AoA", "V_in")}
        nodes = store.cropped_case(int(batch.case_id[0].item()))[0][:, node_columns]
        pan = surface_panels(s, nodes)
        cp, ok = surface_cp(pressure, pan, 0.5 * RHO * s["V_in"]**2)
        cases.append({"dp_id": int(batch.dp_id[0].item()), "scalars": s, "pan": pan, "cp": cp, "ok": ok,
                      **case_metrics(cp, pan, ok)})
        if (k + 1) % 20 == 0:
            print(f"[cp]   {k + 1}/{len(dataset)} cases")
    store.close()
    return cases


def pick_reference(cases: list[dict]) -> dict:
    """The foil that shows the effect most clearly: among those where the drag loss at least halves the
    |Cdp error|, the one whose surface Cp RMS error grows the most. Set REF_DP to choose one yourself"""
    if REF_DP is not None:
        return next(c for c in cases if c["dp_id"] == REF_DP)
    cdp = lambda c, n: abs(c[n]["Cdp_error"])
    pool = [c for c in cases if cdp(c, "drag loss") < 0.5 * cdp(c, "baseline")] or cases
    return max(pool, key = lambda c: c["drag loss"]["Cp_rms"] / c["baseline"]["Cp_rms"])


# figures

def _save(fig, stem: str) -> None:
    for fmt in PAPER_FORMATS:
        fig.savefig(OUT_DIR / f"{stem}.{fmt}", dpi = PAPER_DPI, bbox_inches = "tight")


def _by_side(c: dict, side: str, key: str = "x"):
    m = (c["pan"]["side"] == side) & c["ok"]
    order = np.argsort(c["pan"][key][m])
    return m, order


def deviations(c: dict, side: str) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Panels on one side where the drag-loss Cp is shifted off the CFD: the running mean of dCp over
    DEV_SMOOTH panels exceeds DEV_FACTOR x the baseline's RMS error, so single-panel noise is not flagged.
    Returns (x, Cp) of the flagged panels and the x/c ranges they form"""
    thr = DEV_FACTOR * c["baseline"]["Cp_rms"]
    m, o = _by_side(c, side)
    x = c["pan"]["x"][m][o]
    cp = c["cp"]["drag loss"][m][o]
    smooth = np.convolve(cp - c["cp"]["CFD"][m][o], np.ones(DEV_SMOOTH) / DEV_SMOOTH, mode = "same")
    bad = np.abs(smooth) > thr
    spans = [] # [start, end, flagged panels]
    for xi in x[bad]:
        if spans and xi - spans[-1][1] < DEV_GAP:
            spans[-1][1] = xi
            spans[-1][2] += 1
        else:
            spans.append([xi, xi, 1])
    spans = [(a, b) for a, b, n in spans if n >= DEV_MIN_PANELS]
    keep = np.zeros_like(bad)
    for a, b in spans:
        keep |= bad & (x >= a) & (x <= b)
    return x[keep], cp[keep], spans


def _draw_cp(ax, c: dict, label: bool) -> None:
    "Cp of all three, the CFD thin and on top so that a prediction shows wherever it leaves the CFD"
    for side, ls in (("upper", "-"), ("lower", "--")):
        m, o = _by_side(c, side)
        x = c["pan"]["x"][m][o]
        for name in ("CFD", *RUNS):
            ax.plot(x, c["cp"][name][m][o], ls, color = COLORS[name],
                    lw = 0.7 if name == "CFD" else 1.1, zorder = 4 if name == "CFD" else 2,
                    label = f"{name}, {side}" if label else None)
        xb, cpb, _ = deviations(c, side)
        ax.scatter(xb, cpb, s = 6 if label else 9, marker = "o" if side == "upper" else "s",
                   facecolor = "none", edgecolor = "tab:red", linewidth = 0.5, zorder = 5,
                   label = f"drag loss off CFD, {side}" if label else None)


@plt.rc_context(PAPER_RC)
def plot_reference(c: dict, cases: list[dict]) -> None:
    fig = plt.figure(figsize = (PAGE_W, 5.6), layout = "constrained")
    gs = fig.add_gridspec(2, 2, height_ratios = [1.25, 1])
    ax_cp = fig.add_subplot(gs[0, 0])
    ax_err = fig.add_subplot(gs[0, 1])
    ax_run = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])

    # (a) surface Cp, upper solid and lower dashed
    _draw_cp(ax_cp, c, label = True)
    ax_cp.invert_yaxis()
    ax_cp.set_xlabel("$x/c$")
    ax_cp.set_ylabel("$C_p$")
    # zoom on the largest drag-loss deviation, past the stagnation point so Cp = 1 does not set the y range
    dev = np.abs(c["cp"]["drag loss"] - c["cp"]["CFD"])
    dev[~c["ok"] | (c["pan"]["x"] < 0.003) | (c["pan"]["side"] == "te")] = 0
    x0 = float(c["pan"]["x"][dev.argmax()])
    x_lo, x_hi = max(0.003, x0 - ZOOM_HALF), x0 + ZOOM_HALF
    ins = ax_cp.inset_axes([0.3, 0.07, 0.52, 0.34])
    _draw_cp(ins, c, label = False)
    ins.set_xlim(x_lo, x_hi)
    zoom = (c["pan"]["x"] > x_lo) & (c["pan"]["x"] < x_hi) & c["ok"]
    lo = min(c["cp"][n][zoom].min() for n in c["cp"])
    hi = max(c["cp"][n][zoom].max() for n in c["cp"])
    pad = 0.08 * (hi - lo)
    ins.set_ylim(hi + pad, lo - pad)
    ins.tick_params(labelsize = 5)
    ins.text(0.97, 0.05, "zoom on largest deviation", transform = ins.transAxes, ha = "right", fontsize = 6)
    ax_cp.indicate_inset_zoom(ins, edgecolor = "0.4", linewidth = 0.5)
    ins.grid(True, alpha = 0.2)
    ax_cp.grid(True, alpha = 0.2)

    # (b) Cp error along the chord
    for side, ls in (("upper", "-"), ("lower", "--")):
        m, o = _by_side(c, side)
        x = c["pan"]["x"][m][o]
        for name in RUNS:
            ax_err.plot(x, (c["cp"][name] - c["cp"]["CFD"])[m][o], ls, color = COLORS[name])
    ax_err.axhline(0, color = "k", lw = 0.5)
    # the flagging threshold, and the same shaded regions as (a)
    thr = DEV_FACTOR * c["baseline"]["Cp_rms"]
    for t in (thr, -thr):
        ax_err.axhline(t, color = "tab:red", lw = 0.5, ls = ":")
    ax_err.text(1.0, thr, rf" ${DEV_FACTOR:g}\times$ baseline RMS ({DEV_SMOOTH}-panel mean)", color = "tab:red", fontsize = 6,
                bbox = dict(facecolor = "white", edgecolor = "none", pad = 0.5),
                ha = "right", va = "bottom", transform = ax_err.get_yaxis_transform())
    for side in ("upper", "lower"):
        for a, b in deviations(c, side)[2]:
            ax_err.axvspan(a - 0.002, b + 0.002, color = COLORS["drag loss"], alpha = 0.12, lw = 0, zorder = 0)
    ax_err.set_xlabel("$x/c$")
    ax_err.set_ylabel(r"$C_{p,\mathrm{pred}} - C_{p,\mathrm{CFD}}$")
    ax_err.grid(True, alpha = 0.2)

    # (c) running total of the Cdp error, lower TE -> LE -> upper TE
    m = c["ok"] & np.isfinite(c["pan"]["s"])
    o = np.argsort(c["pan"]["s"][m])
    s_arc = c["pan"]["s"][m][o]
    nx_ds = (c["pan"]["normal"][:, 0] * c["pan"]["ds"] / CHORD)[m][o]
    for name in RUNS:
        contrib = -(c["cp"][name] - c["cp"]["CFD"])[m][o] * nx_ds
        run = np.cumsum(contrib) * 1e4
        ax_run.plot(s_arc, run, color = COLORS[name],
                    label = f"{name}: net {c[name]['Cdp_error'] * 1e4:+.2f}, "
                            f"gross {c[name]['Cdp_gross_error'] * 1e4:.2f}")
    ax_run.axhline(0, color = "k", lw = 0.5)
    ax_run.axvline(0, color = "k", lw = 0.4, ls = ":")
    ax_run.text(0, 1.0, "leading edge", transform = ax_run.get_xaxis_transform(),
                ha = "center", va = "bottom", fontsize = 6)
    ax_run.set_xlabel(r"surface distance from the leading edge $s/c$ (lower $<0<$ upper)")
    ax_run.set_ylabel(r"running $C_{d,p}$ error $\times 10^4$")
    ax_run.legend(loc = "best", fontsize = 6, title = r"$C_{d,p}$ error $\times 10^4$", title_fontsize = 6)
    ax_run.grid(True, alpha = 0.2)

    # (d) every metric of the drag-loss model relative to the baseline, on this foil
    metrics = [
        (r"$|C_{d,p}|$ error", lambda r: abs(r["Cdp_error"])),
        (r"gross $C_{d,p}$" "\nerror", lambda r: r["Cdp_gross_error"]),
        (r"$C_p$ RMS", lambda r: r["Cp_rms"]),
        (r"$C_p$ RMS" "\n" rf"$x/c<{LE_REGION}$", lambda r: r["Cp_rms_le"]),
        (r"$|C_l|$ error", lambda r: abs(r["Cl_error"])),
    ]
    ratio = [f(c["drag loss"]) / f(c["baseline"]) for _, f in metrics]
    y = np.arange(len(metrics))
    ax_bar.barh(y, ratio, color = COLORS["drag loss"], height = 0.6)
    ax_bar.axvline(1, color = "k", lw = 0.6)
    for yi, r in zip(y, ratio):
        ax_bar.text(r, yi, f" {r:.2f}x", va = "center", ha = "left", fontsize = 6)
    ax_bar.set_xscale("log")
    ax_bar.set_yticks(y, [lab for lab, _ in metrics])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(min(ratio) / 2, max(ratio) * 2.5)
    ax_bar.set_xlabel("drag loss / baseline (log scale, <1 is better)")
    n_same = sum(abs(k["drag loss"]["Cdp_error"]) < abs(k["baseline"]["Cdp_error"])
                 and k["drag loss"]["Cp_rms"] > k["baseline"]["Cp_rms"] for k in cases)
    ax_bar.set_title(f"same pattern in {n_same}/{len(cases)} {SPLIT} foils", fontsize = 7)
    ax_bar.grid(True, axis = "x", alpha = 0.2, which = "both")

    # one legend for (a) and (b), above the figure
    handles, labels = ax_cp.get_legend_handles_labels()
    fig.legend(handles, labels, loc = "outside upper center", ncol = 4)
    for k, a in enumerate((ax_cp, ax_err, ax_run, ax_bar)):
        _panel_letter(a, k)

    s = c["scalars"]
    print(f"[cp] reference dp {c['dp_id']}: m={s['m']:.4f} p={s['p']:.3f} t={s['t']:.3f} "
          f"AoA={s['AoA']:.2f} V_in={s['V_in']:.2f}, CFD Cdp={c['Cdp_cfd']:.5f}")
    for side in ("upper", "lower"):
        xb, _, spans = deviations(c, side)
        regions = ", ".join(f"{a:.3f}-{b:.3f}" for a, b in spans) or "none"
        print(f"[cp]   drag loss shifted off CFD, {side}: {len(xb)} panels, x/c {regions}")
    _save(fig, f"cp_compare_dp{c['dp_id']}_{SPLIT}")
    plt.close(fig)


@plt.rc_context(PAPER_RC)
def plot_population(cases: list[dict], ref: dict) -> None:
    "One point per foil: change in |Cdp error| against change in surface Cp RMS error"
    def ratios(key, f = lambda v: v):
        return np.array([f(c["drag loss"][key]) / max(f(c["baseline"][key]), 1e-12) for c in cases])
    x = ratios("Cdp_error", abs)
    y = ratios("Cp_rms")
    fig, ax = plt.subplots(figsize = (COL_W, 3.0), layout = "constrained")
    ax.axvline(1, color = "k", lw = 0.5)
    ax.axhline(1, color = "k", lw = 0.5)
    ax.scatter(x, y, s = 10, color = COLORS["drag loss"], edgecolor = "white", linewidth = 0.4, zorder = 3)
    i = cases.index(ref)
    ax.scatter(x[i], y[i], s = 30, facecolor = "none", edgecolor = "k", linewidth = 0.8, zorder = 4,
               label = f"reference, dp {ref['dp_id']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$|C_{d,p}$ error$|$, drag loss / baseline")
    ax.set_ylabel(r"surface $C_p$ RMS error, drag loss / baseline")
    q = int(((x < 1) & (y > 1)).sum())
    ax.text(0.03, 0.03, f"better drag, worse $C_p$: {q}/{len(cases)}\n"
                        f"worse $C_p$: {int((y > 1).sum())}/{len(cases)}",
            transform = ax.transAxes, va = "bottom", fontsize = 7)
    ax.legend(loc = "lower right")
    ax.yaxis.set_major_formatter(plt.ScalarFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([1, 1.5, 2, 3])
    ax.set_ylim(0.75, None) # room under the y = 1 line for the counts and the legend
    ax.grid(True, alpha = 0.2, which = "both")
    _save(fig, f"cp_compare_population_{SPLIT}")
    plt.close(fig)


@plt.rc_context(PAPER_RC)
def plot_running(c: dict, x_axis: str = RUNNING_X) -> None:
    """Running total of the pressure-drag error around the reference foil, from the lower trailing edge
    over the leading edge to the upper trailing edge. Where it ends is the net Cdp error; how far it
    wanders on the way shows how much error cancels.

    The walk goes once round the foil, so the x-axis has to as well. x/c alone runs 0 -> 1 on both surfaces,
    so with "x" the lower surface is plotted at -x/c and the tick labels show |x/c|. Arc length ("s") gives
    the leading edge, where x/c barely changes, its true width on the surface"""
    m = c["ok"] & np.isfinite(c["pan"]["s"])
    o = np.argsort(c["pan"]["s"][m])
    if x_axis == "s":
        s_arc = c["pan"]["s"][m][o]
    else:
        s_arc = np.where(c["pan"]["side"] == "lower", -c["pan"]["x"], c["pan"]["x"])[m][o]
    nx_ds = (c["pan"]["normal"][:, 0] * c["pan"]["ds"] / CHORD)[m][o]

    fig, ax = plt.subplots(figsize = (COL_W * 1.6, 2.9), layout = "constrained")
    ax.axhline(0, color = "k", lw = 0.5)
    ax.axvline(0, color = "0.5", lw = 0.5, ls = ":")
    for name, label in (("baseline", "Baseline"), ("drag loss", "Drag loss")):
        run = np.cumsum(-(c["cp"][name] - c["cp"]["CFD"])[m][o] * nx_ds) * 1e4
        ax.plot(s_arc, run, color = COLORS[name], lw = 1.1, label = label)
        ax.plot(s_arc[-1], run[-1], "o", ms = 3.5, color = COLORS[name], zorder = 4)

    # where each surface is, and the two ends of the walk round the foil
    for x, text, ha in ((-0.5, "lower surface", "center"), (0.5, "upper surface", "center")):
        ax.text(x, 1.01, text, transform = ax.get_xaxis_transform(), ha = ha, va = "bottom", fontsize = 7)
    ax.text(0, 1.01, "LE", transform = ax.get_xaxis_transform(), ha = "center", va = "bottom", fontsize = 7)
    for x in (s_arc[0], s_arc[-1]):
        ax.text(x, 1.01, "TE", transform = ax.get_xaxis_transform(), ha = "center", va = "bottom", fontsize = 7)

    if x_axis == "s":
        ax.set_xlabel(r"Surface distance from the leading edge, $s/c$")
    else:
        ax.set_xlabel(r"$x/c$")
        ticks = np.linspace(-1, 1, 9)
        ax.set_xticks(ticks, [f"{abs(t):g}" for t in ticks])
    ax.set_ylabel(r"Cumulative $C_{d,p}$ error ($\times 10^{-4}$)")
    ax.legend(loc = "upper right")
    ax.grid(True, alpha = 0.2)
    ax.margins(x = 0.02)
    # extend the y-axis down to the next tick, so a negative running total gets a labelled tick
    step = np.diff(ax.get_yticks())[0]
    ax.set_ylim(np.floor(ax.dataLim.y0 / step) * step, ax.get_ylim()[1])
    if SHOW_TITLE:
        s = c["scalars"]
        fig.suptitle(
            f"Pressure-drag error accumulated around the foil (dp {c['dp_id']}: "
            rf"$\alpha$ = {s['AoA']:.1f}°, $V_\infty$ = {s['V_in']:.1f} m/s)", fontsize = 8)
    _save(fig, f"cdp_error_running_dp{c['dp_id']}_{SPLIT}" + ("" if x_axis == "s" else "_xc"))
    plt.close(fig)


def write_summary(cases: list[dict], ref: dict) -> None:
    keys = ["Cdp_error", "Cdp_gross_error", "Cdp_error_upstream_facing", "Cdp_error_downstream_facing",
            "Cl_error", "Cp_rms", "Cp_rms_le"]
    with open(OUT_DIR / f"cp_compare_{SPLIT}.csv", "w", newline = "") as f:
        w = csv.writer(f)
        w.writerow(["dp_id", "Cdp_cfd", "Cl_cfd"] + [f"{n}:{k}" for n in RUNS for k in keys])
        for c in cases:
            w.writerow([c["dp_id"], c["Cdp_cfd"], c["Cl_cfd"]] + [c[n][k] for n in RUNS for k in keys])

    def mean(name, key, f = abs):
        return float(np.mean([f(c[name][key]) for c in cases]))
    summary = {"split": SPLIT, "n_cases": len(cases), "reference_dp": ref["dp_id"], "mean": {}}
    print(f"\n[cp] {SPLIT} split, {len(cases)} foils, mean over foils")
    print(f"  {'':28s}{'baseline':>12s}{'drag loss':>12s}{'change':>9s}")
    for key, label in (("Cdp_error", "|Cdp error|"), ("Cdp_gross_error", "gross Cdp error"),
                       ("Cp_rms", "surface Cp RMS"), ("Cp_rms_le", f"Cp RMS x/c<{LE_REGION}"),
                       ("Cl_error", "|Cl error|")):
        b, d = mean("baseline", key), mean("drag loss", key)
        summary["mean"][key] = {"baseline": b, "drag loss": d}
        print(f"  {label:28s}{b:12.3e}{d:12.3e}{(d / b - 1):+9.0%}")

    # how much of the panel-by-panel error survives in the net Cdp: 1 means no cancellation at all
    kept = {n: float(np.median([abs(c[n]["Cdp_error"]) / c[n]["Cdp_gross_error"] for c in cases])) for n in RUNS}
    summary["median_net_over_gross"] = kept
    print(f"  {'median |net| / gross':28s}{kept['baseline']:12.3f}{kept['drag loss']:12.3f}")

    worse = lambda key, f = abs: sum(f(c["drag loss"][key]) > f(c["baseline"][key]) for c in cases)
    counts = {
        "lower |Cdp error|": len(cases) - worse("Cdp_error"),
        "higher gross Cdp error": worse("Cdp_gross_error"),
        "higher surface Cp RMS": worse("Cp_rms"),
        "higher |Cl error|": worse("Cl_error"),
    }
    summary["foils_where_drag_loss_has"] = counts
    print(f"  foils where the drag loss has ({len(cases)} in total):")
    for k, v in counts.items():
        print(f"    {k:26s}{v:4d}")
    (OUT_DIR / f"cp_compare_{SPLIT}.json").write_text(json.dumps(summary, indent = 2))


def main() -> None:
    OUT_DIR.mkdir(parents = True, exist_ok = True)
    cases = collect()
    ref = pick_reference(cases)
    plot_running(ref)
    if FULL_FIGURES:
        plot_reference(ref, cases)
        plot_population(cases, ref)
    write_summary(cases, ref)
    print(f"[cp] figures and tables -> {OUT_DIR}")


if __name__ == "__main__":
    main()
