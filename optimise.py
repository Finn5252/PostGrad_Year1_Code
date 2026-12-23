"""Surrogate-assisted GA for the hydrofoil section with the highest Cl / Cd,p.

    python optimise.py check-dp 2859   mesh one DOE design again and compare with its training case
    python optimise.py bench 1 2 4     time four DOE designs meshed with 1, 2 and 4 Workbench sessions
    python optimise.py doe-best        CFD Cl / Cd,p of every DOE case, the baseline to beat
    python optimise.py run --seed 0    the GA; run it again after a crash and it resumes
    python optimise.py verify          full CFD on the best GA designs
    python optimise.py compare-models  every trained model against the CFD that verify solved

Each candidate is meshed by the Workbench project (no solve), exported cell-centred by
Fluent and scored by the GATv2 surrogate in settings.RUN_DIR, whose drag is checked
against a quadratic fitted to the training CFD (needs doe-best to have been run). A
generation is shared between ansys_pipeline.WB_SESSIONS Workbench sessions running side
by side. verify meshes and solves the best designs in Workbench.
"""

# libraries

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

import ansys_pipeline
from ansys_pipeline import Candidate
from design_eval import (DESIGN_VARS, MIN_PANELS_MATCHED, cfd_coefficients, load_surrogate,
                         score_csv, score_nodes)
from pack_h5 import read_case
from settings import RUN_DIR

# settings

# "optimisation" holds the first run, which had no drag check. Kept, as it is part of the study
OPT_DIR = RUN_DIR / "optimisation_checked"
DOE_FILE = RUN_DIR / "optimisation" / "doe_cfd.csv" # written by doe-best
V_IN = 10.0 # m/s, fixed for the optimisation

# the DOE ranges of Table 2, so the search stays inside the training envelope
BOUNDS = {"m": (0.0, 0.04), "p": (0.3, 0.4), "t": (0.08, 0.24), "AoA": (0.0, 5.0)}
# designs are rounded to these decimals before meshing, so near-identical designs share one mesh
DECIMALS = {"m": 4, "p": 3, "t": 4, "AoA": 2}

# Pressure drag is checked against a quadratic fitted to the CFD of the training cases (DragTrend).
# A prediction below this fraction of the quadratic is replaced by the quadratic. In the first run
# the GA exploited false near-zero drag. 0.816 is the 2.5th percentile of surrogate / quadratic over
# the 120 test cases, so an ordinary prediction is rarely touched
DRAG_FLOOR = 0.816

POP_SIZE = 40
N_GEN = 50 # at most
PATIENCE = 10 # stop when the best has not improved by REL_TOL for this many generations. None = off
REL_TOL = 1e-3
SBX_PROB, SBX_ETA = 0.9, 15
PM_PROB_VAR, PM_ETA = 0.25, 20 # per-variable mutation probability, 1 / n_var

KEEP_FILES = False # keep each candidate's mesh and CSV. They are large and verify re-meshes anyway

TOP_K = 3 # distinct GA designs sent to full CFD by verify
VERIFY_DOE = False # solve the best DOE design again too. The first run did: dp 2941, Cl/Cdp 223.4 at 10 m/s
MIN_SEPARATION = 0.05 # in bounds-normalised units, so the top K are not one design repeated

# the trained models compare-models scores, beside the one in RUN_DIR
MODEL_DIRS = {
    "GATv2, no loss": RUN_DIR,
    "GATv2, surface": RUN_DIR.parent / "surfaceloss_fixed" / "GATv2",
    "GCN, surface": RUN_DIR.parent / "surfaceloss_fixed",
}

# the mesher, replaceable in tests
MESHER = ansys_pipeline.mesh_and_export

FIELDS = ["id", "gen", *DESIGN_VARS, "V_in", "ok", "Cl", "Cdp", "L_Dp", "panels_matched",
          "n_cells", "wb_seconds", "Cdp_surrogate", "Cdp_trend", "replaced", "error"]


def snap(x: np.ndarray) -> np.ndarray:
    "Round each design to DECIMALS, kept inside the bounds"
    x = np.array(x, dtype = np.float64, copy = True)
    for j, name in enumerate(DESIGN_VARS):
        lo, hi = BOUNDS[name]
        x[..., j] = np.clip(np.round(x[..., j], DECIMALS[name]), lo, hi)
    return x


def as_design(x) -> dict:
    return {name: float(x[j]) for j, name in enumerate(DESIGN_VARS)}


def key(design: dict) -> tuple:
    return tuple(round(design[n], DECIMALS[n]) for n in DESIGN_VARS)


class EvalLog:
    "Every evaluation of one GA run, appended to a CSV and used as a cache"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[tuple, dict] = {}
        if path.exists():
            with path.open(newline = "") as f:
                for r in csv.DictReader(f):
                    r = _parse(r)
                    self.rows[key(r)] = r

    def __contains__(self, design: dict) -> bool:
        return key(design) in self.rows

    def __getitem__(self, design: dict) -> dict:
        return self.rows[key(design)]

    def add(self, row: dict) -> None:
        self.rows[key(row)] = row
        new = not self.path.exists()
        with self.path.open("a", newline = "") as f:
            w = csv.DictWriter(f, fieldnames = FIELDS, extrasaction = "ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def _parse(r: dict) -> dict:
    out = dict(r)
    for name in (*DESIGN_VARS, "V_in", "Cl", "Cdp", "L_Dp", "panels_matched", "wb_seconds",
                 "Cdp_surrogate", "Cdp_trend"):
        out[name] = float(r[name]) if r.get(name) not in (None, "") else float("nan")
    out["ok"] = r["ok"] == "True"
    out["replaced"] = r.get("replaced") == "True"
    out["gen"] = int(r["gen"])
    out["n_cells"] = int(r["n_cells"]) if r.get("n_cells") else 0
    return out


def _blank(id_: str, gen: int, design: dict, error: str = "") -> dict:
    return {"id": id_, "gen": gen, **design, "V_in": V_IN, "ok": False,
            "Cl": float("nan"), "Cdp": float("nan"), "L_Dp": float("nan"),
            "panels_matched": float("nan"), "n_cells": 0, "wb_seconds": float("nan"),
            "Cdp_surrogate": float("nan"), "Cdp_trend": float("nan"), "replaced": False,
            "error": error}


class DragTrend:
    "Quadratic response surface of the CFD pressure drag of the cases the surrogate was trained on"

    def __init__(self) -> None:
        from data import _split_indices
        if not DOE_FILE.exists():
            raise SystemExit(f"{DOE_FILE} missing, run doe-best first")
        store, cfg = _store()
        train = _split_indices(store.n_cases, cfg.split_fractions, cfg.split_seed)[0]
        ids = {int(i) for i in np.asarray(store.dp_ids)[train]}
        store.close()
        with DOE_FILE.open(newline = "") as f:
            rows = [r for r in csv.DictReader(f) if int(r["dp_id"]) in ids]
        if len(rows) != len(ids):
            raise SystemExit(f"{DOE_FILE} has {len(rows)} of the {len(ids)} training cases, run doe-best again")
        X = np.array([[float(r[n]) for n in (*DESIGN_VARS, "V_in")] for r in rows])
        self.lo, self.span = X.min(axis = 0), np.ptp(X, axis = 0)
        self.coef = np.linalg.lstsq(self._terms(X), np.array([float(r["Cdp"]) for r in rows]), rcond = None)[0]

    def _terms(self, X: np.ndarray) -> np.ndarray:
        U = (np.atleast_2d(X) - self.lo) / self.span
        n = U.shape[1]
        return np.column_stack([np.ones(len(U)), U] + [U[:, i] * U[:, j] for i in range(n) for j in range(i, n)])

    def __call__(self, design: dict, v_in: float) -> float:
        return float((self._terms(np.array([*(design[n] for n in DESIGN_VARS), v_in])) @ self.coef)[0])


def _judge(row: dict, s: dict, trend: float) -> None:
    "Accept a score only if the mesh and the integration behaved, with implausibly low drag replaced"
    row.update(s)
    row["Cdp_surrogate"], row["Cdp_trend"] = s["Cdp"], trend
    if np.isfinite(s["Cdp"]) and s["Cdp"] < DRAG_FLOOR * trend:
        row["Cdp"], row["L_Dp"], row["replaced"] = trend, s["Cl"] / trend, True
    if s["panels_matched"] < MIN_PANELS_MATCHED:
        row["error"] = f"only {s['panels_matched']:.1%} of the outline matched to cells"
    elif not np.isfinite(row["L_Dp"]):
        row["error"] = f"pressure drag {row['Cdp']:.3g} is not usable"
    else:
        row["ok"] = True


def evaluate(sur, designs: list[dict], batch_dir: Path, gen: int, log: EvalLog,
             trend: DragTrend) -> list[dict]:
    "Surrogate results for every design, scoring only those not evaluated before"
    todo, seen = [], set()
    for d in designs:
        if d not in log and key(d) not in seen:
            seen.add(key(d))
            todo.append(d)

    if todo:
        cands = [Candidate(id = f"g{gen:03d}_{k:02d}", folder = batch_dir / f"c{k:02d}",
                           design = d, v_in = V_IN) for k, d in enumerate(todo)]
        MESHER(cands, batch_dir)
        for c in cands:
            row = _blank(c.id, gen, c.design, c.error)
            row["wb_seconds"] = c.wb_seconds
            if c.ok and c.csv is not None:
                try:
                    _judge(row, score_csv(sur, c.csv, c.design, c.v_in), trend(c.design, c.v_in))
                except Exception as exc: # noqa: BLE001
                    row["error"] = f"scoring: {exc}"
            log.add(row)
        if not KEEP_FILES:
            shutil.rmtree(batch_dir, ignore_errors = True)
    return [log[d] for d in designs]


# the GA

def run(seed: int) -> None:
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.evaluator import Evaluator
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.lhs import LHS
    from pymoo.problems.static import StaticProblem

    out = OPT_DIR / f"seed{seed}"
    out.mkdir(parents = True, exist_ok = True)
    history_path = out / "history.csv"

    # Resuming replays the run from the start: with the same seed the GA proposes the same
    # designs, which the evaluation log already holds, so nothing finished is meshed again.
    # That only holds for unchanged settings, so a changed setting refuses to resume
    config = {
        "seed": seed, "V_in": V_IN, "bounds": BOUNDS, "decimals": DECIMALS,
        "pop_size": POP_SIZE, "n_gen": N_GEN, "patience": PATIENCE, "rel_tol": REL_TOL,
        "sbx": {"prob": SBX_PROB, "eta": SBX_ETA},
        "pm": {"prob": 1.0, "prob_var": PM_PROB_VAR, "eta": PM_ETA},
        "drag_check": {"trend": "quadratic", "floor": DRAG_FLOOR},
        "min_panels_matched": MIN_PANELS_MATCHED, "run_dir": str(RUN_DIR),
        "mesh_component": ansys_pipeline.MESH_COMPONENT,
    }
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise SystemExit(f"{config_path} was written with other settings. Use another seed "
                         f"or move {out} away to start over")
    config_path.write_text(json.dumps(config, indent = 2))
    history_path.unlink(missing_ok = True) # rewritten by the replay

    sur = load_surrogate()
    trend = DragTrend()
    log = EvalLog(out / "evaluations.csv")
    if log.rows:
        print(f"[opt] resuming seed {seed}: {len(log.rows)} designs already evaluated")

    problem = Problem(n_var = len(DESIGN_VARS), n_obj = 1, n_ieq_constr = 1,
                      xl = np.array([BOUNDS[n][0] for n in DESIGN_VARS]),
                      xu = np.array([BOUNDS[n][1] for n in DESIGN_VARS]))
    algorithm = GA(pop_size = POP_SIZE, sampling = LHS(),
                   crossover = SBX(prob = SBX_PROB, eta = SBX_ETA),
                   mutation = PM(prob = 1.0, prob_var = PM_PROB_VAR, eta = PM_ETA),
                   eliminate_duplicates = True)
    algorithm.setup(problem, termination = ("n_gen", N_GEN), seed = seed, verbose = False)

    best_hist: list[float] = []
    while algorithm.has_next():
        gen = algorithm.n_gen if algorithm.n_gen is not None else 1
        t0 = time.time()
        pop = algorithm.ask()
        X = snap(pop.get("X"))
        pop.set("X", X)
        rows = evaluate(sur, [as_design(x) for x in X], out / f"gen{gen:03d}", gen, log, trend)

        ok = np.array([r["ok"] for r in rows])
        replaced = sum(r["replaced"] for r in rows)
        ratio = np.array([r["L_Dp"] if r["ok"] else 0.0 for r in rows])
        # minimised, so the ratio enters negated. A failed design is infeasible rather than given a made-up value
        F = -ratio[:, None]
        G = np.where(ok, -1.0, 1.0)[:, None]
        Evaluator().eval(StaticProblem(problem, F = F, G = G), pop)
        algorithm.tell(infills = pop)

        best = algorithm.opt[0]
        best_ratio = -float(best.F[0]) if best.FEAS[0] else float("nan")
        best_hist.append(best_ratio)
        best_row = log[as_design(best.X)]
        best_replaced = bool(best_row["replaced"])
        # near DRAG_FLOOR, the GA is probably exploiting the margin the check allows
        best_vs_trend = best_row["Cdp_surrogate"] / best_row["Cdp_trend"]
        _append_history(history_path, {
            "gen": gen, "n_evals": sum(r["gen"] <= gen for r in log.rows.values()), "failed": int((~ok).sum()),
            "drag_replaced": replaced, "best_replaced": best_replaced, "best_drag_vs_trend": best_vs_trend,
            "best_L_Dp": best_ratio, **as_design(best.X),
            "mean_L_Dp": float(ratio[ok].mean()) if ok.any() else float("nan"),
            "minutes": (time.time() - t0) / 60,
        })
        print(f"[opt] seed {seed} gen {gen:>3}: best Cl/Cdp {best_ratio:8.2f} at "
              + ", ".join(f"{k}={v:g}" for k, v in as_design(best.X).items())
              + f"  ({int((~ok).sum())} failed, {replaced} drag replaced, best drag {best_vs_trend:.2f}x trend, {(time.time() - t0) / 60:.1f} min)"
              + ("  [best uses the quadratic's drag]" if best_replaced else ""))
        if PATIENCE and len(best_hist) > PATIENCE:
            old, new = best_hist[-1 - PATIENCE], best_hist[-1]
            if np.isfinite(old) and new <= old * (1 + REL_TOL):
                print(f"[opt] no improvement over {PATIENCE} generations, stopping")
                break

    best = algorithm.opt[0]
    print(f"[opt] seed {seed} done: Cl/Cdp {-float(best.F[0]):.2f} at {as_design(best.X)}")


def _append_history(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline = "") as f:
        w = csv.DictWriter(f, fieldnames = list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# checks and baselines

def _store():
    from data import CaseStore
    from evaluate import load_run
    _, cfg = load_run(tag = "data")
    return CaseStore(cfg), cfg


def check_dp(dp_id: int) -> None:
    "Mesh a DOE design again through the pipeline and compare it with its training case"
    from scipy.spatial import cKDTree

    sur = load_surrogate()
    store, cfg = _store()
    where = np.nonzero(store.dp_ids == dp_id)[0]
    if where.size == 0:
        raise SystemExit(f"dp {dp_id} is not in {cfg.h5_path}")
    i = int(where[0])
    nodes_ref, _, scalars, _ = store.raw_case(i)
    s = dict(zip(cfg.scalar_columns, scalars))
    design = {n: float(s[n]) for n in DESIGN_VARS}
    v_in = float(s["V_in"])

    batch = OPT_DIR / f"check_dp{dp_id}"
    cand = Candidate(id = f"check_dp{dp_id}", folder = batch / "c00", design = design, v_in = v_in)
    MESHER([cand], batch)
    if not cand.ok:
        raise SystemExit(f"[check] failed: {cand.error}")
    nodes_new, _, _ = read_case(cand.csv)

    dist, idx = cKDTree(nodes_ref[:, :2]).query(nodes_new[:, :2])
    vol_rel = np.abs(nodes_new[:, 2] - nodes_ref[idx, 2]) / np.maximum(np.abs(nodes_ref[idx, 2]), 1e-30)
    ref = score_nodes(sur, nodes_ref, design, v_in)
    new = score_nodes(sur, nodes_new, design, v_in)
    report = {
        "dp_id": dp_id, "design": design, "V_in": v_in,
        "cells_training": int(nodes_ref.shape[0]), "cells_new": int(nodes_new.shape[0]),
        "centroid_distance_max": float(dist.max()), "centroid_distance_median": float(np.median(dist)),
        "cell_volume_rel_diff_max": float(vol_rel.max()),
        "surrogate_on_training_mesh": ref, "surrogate_on_new_mesh": new,
    }
    (batch / "check.json").write_text(json.dumps(report, indent = 2))
    print(json.dumps(report, indent = 2))
    same = nodes_ref.shape[0] == nodes_new.shape[0] and dist.max() < 1e-6
    print("[check] the pipeline reproduces the training mesh" if same else
          "[check] the meshes differ; compare the surrogate results above before running the GA")
    store.close()


BENCH_DPS = (2941, 2686, 3193, 2859) # designs check-dp has already been run on


def bench(session_counts: list[int]) -> None:
    "Mesh BENCH_DPS with each number of Workbench sessions, to see how far parallel sessions pay"
    sur = load_surrogate()
    store, cfg = _store()
    designs = {}
    for dp in BENCH_DPS:
        where = np.nonzero(store.dp_ids == dp)[0]
        if where.size == 0:
            raise SystemExit(f"dp {dp} is not in {cfg.h5_path}")
        s = dict(zip(cfg.scalar_columns, store.raw_case(int(where[0]))[2]))
        designs[dp] = ({n: float(s[n]) for n in DESIGN_VARS}, float(s["V_in"]))
    store.close()

    results = []
    for n in session_counts:
        batch = OPT_DIR / f"bench_{n}sessions"
        shutil.rmtree(batch, ignore_errors = True)
        cands = [Candidate(id = f"dp{dp}", folder = batch / f"dp{dp}", design = d, v_in = v)
                 for dp, (d, v) in designs.items()]
        t0 = time.time()
        MESHER(cands, batch, sessions = n)
        minutes = (time.time() - t0) / 60
        ratios = []
        for c in cands:
            if c.ok and c.csv is not None:
                ratios.append(f"{c.id} {score_csv(sur, c.csv, c.design, c.v_in)['L_Dp']:.1f}")
            else:
                ratios.append(f"{c.id} failed: {c.error}")
        wb = [c.wb_seconds for c in cands if np.isfinite(c.wb_seconds)]
        results.append((n, minutes, float(np.mean(wb)) if wb else float("nan"),
                        sum(c.ok for c in cands)))
        print(f"[bench] {n} session(s): {minutes:.1f} min for {len(cands)} designs, "
              f"Workbench {np.mean(wb) if wb else float('nan'):.0f} s per design. " + "; ".join(ratios))

    print(f"\n  {'sessions':>8} {'minutes':>8} {'s/design in WB':>15} {'ok':>4} {'speed-up':>9}")
    base = results[0][1]
    for n, minutes, wb, ok in results:
        print(f"  {n:>8} {minutes:8.1f} {wb:15.0f} {ok:>4} {base / minutes:8.2f}x")
    print(f"  ({results[0][0]} session(s) is the baseline; a session count is worth it while the "
          f"speed-up keeps rising)")


def doe_best() -> None:
    "CFD Cl / Cd,p of every case in the training file, integrated as for the surrogate"
    store, cfg = _store()
    rows = []
    for i in range(store.n_cases):
        nodes, targets, scalars, dp_id = store.raw_case(i)
        s = dict(zip(cfg.scalar_columns, scalars))
        design = {n: float(s[n]) for n in DESIGN_VARS}
        pressure = targets[:, list(cfg.target_columns).index("static_pressure")]
        c = cfd_coefficients(nodes, pressure, design, float(s["V_in"]), crop = cfg.crop)
        rows.append({"dp_id": dp_id, **design, "V_in": float(s["V_in"]), **c})
    store.close()
    rows.sort(key = lambda r: -np.nan_to_num(r["L_Dp"], nan = -np.inf))
    path = DOE_FILE
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("w", newline = "") as f:
        w = csv.DictWriter(f, fieldnames = list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[doe] {len(rows)} cases -> {path}")
    print(f"{'dp':>6} {'m':>7} {'p':>6} {'t':>7} {'AoA':>6} {'V_in':>6} {'Cl':>7} {'Cdp':>8} {'Cl/Cdp':>8}")
    for r in rows[:10]:
        print(f"{r['dp_id']:>6} {r['m']:>7.4f} {r['p']:>6.3f} {r['t']:>7.4f} {r['AoA']:>6.2f} "
              f"{r['V_in']:>6.2f} {r['Cl']:>7.4f} {r['Cdp']:>8.5f} {r['L_Dp']:>8.2f}")


def verify() -> None:
    "Full CFD at V_IN on the top GA designs of every seed, and with VERIFY_DOE on the best DOE geometry"
    rows = []
    for path in sorted(OPT_DIR.glob("seed*/evaluations.csv")):
        rows += [r for r in EvalLog(path).rows.values() if r["ok"]]
    if not rows:
        raise SystemExit(f"no GA evaluations under {OPT_DIR}; run the GA first")
    rows.sort(key = lambda r: -r["L_Dp"])

    span = np.array([BOUNDS[n][1] - BOUNDS[n][0] for n in DESIGN_VARS])
    picked = []
    for r in rows:
        x = np.array([r[n] for n in DESIGN_VARS]) / span
        if all(np.linalg.norm(x - np.array([p[n] for n in DESIGN_VARS]) / span) >= MIN_SEPARATION
               for p in picked):
            picked.append(r)
        if len(picked) == TOP_K:
            break

    cands = [Candidate(id = f"ga{k + 1}", folder = OPT_DIR / "verify" / f"ga{k + 1}",
                       design = {n: r[n] for n in DESIGN_VARS}, v_in = V_IN)
             for k, r in enumerate(picked)]
    if VERIFY_DOE and not DOE_FILE.exists():
        raise SystemExit(f"{DOE_FILE} missing, run doe-best first")
    if VERIFY_DOE:
        with DOE_FILE.open(newline = "") as f:
            top = next(csv.DictReader(f))
        cands.append(Candidate(id = f"doe_dp{top['dp_id']}", folder = OPT_DIR / "verify" / "doe",
                               design = {n: float(top[n]) for n in DESIGN_VARS}, v_in = V_IN))

    sur = load_surrogate()
    # what the GA saw: the surrogate on the mesh it was given during the run
    seen = {}
    for path in sorted(OPT_DIR.glob("seed*/evaluations.csv")):
        for r in EvalLog(path).rows.values():
            if r["ok"]:
                seen[key(r)] = r["L_Dp"]
    ga_pred = {c.id: seen.get(key(c.design), float("nan")) for c in cands}

    MESHER(cands, OPT_DIR / "verify", solve = True)
    out = []
    for c in cands:
        row = {"id": c.id, **c.design, "V_in": c.v_in, "ok": c.ok, "error": c.error,
               "L_Dp_ga": ga_pred[c.id]}
        if c.ok:
            nodes, targets, _ = read_case(c.csv)
            cfd = cfd_coefficients(nodes, targets[:, 0], c.design, c.v_in, crop = sur.crop)
            pred = score_nodes(sur, nodes, c.design, c.v_in)
            row.update({f"{k}_cfd": v for k, v in cfd.items()})
            row.update({f"{k}_pred": v for k, v in pred.items() if k != "n_cells"})
            row["L_Dp_error_pct"] = 100 * (pred["L_Dp"] - cfd["L_Dp"]) / cfd["L_Dp"]
        out.append(row)

    path = OPT_DIR / "verification.csv"
    fields = sorted({k for r in out for k in r}, key = lambda k: (k not in ("id", *DESIGN_VARS), k))
    with path.open("w", newline = "") as f:
        w = csv.DictWriter(f, fieldnames = fields)
        w.writeheader()
        w.writerows(out)
    print(f"[verify] -> {path}")
    print(f"  {'':<10} {'GA run':>8} {'solved mesh':>12} {'CFD':>9}   Cl/Cd,p")
    for r in out:
        if r["ok"]:
            print(f"  {r['id']:<10} {r['L_Dp_ga']:8.2f} {r['L_Dp_pred']:12.2f} {r['L_Dp_cfd']:9.2f}  "
                  f"(surrogate {r['L_Dp_error_pct']:+.1f}% vs CFD)")
        else:
            print(f"  {r['id']:<10} {r['L_Dp_ga']:8.2f}  failed: {r['error']}")


def compare_models() -> None:
    "Score each verified design with every model in MODEL_DIRS, on the mesh its CFD was solved on"
    path = OPT_DIR / "verification.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing, run verify first")
    cases = []
    with path.open(newline = "") as f:
        for r in csv.DictReader(f):
            cells = OPT_DIR / "verify" / ("doe" if r["id"].startswith("doe") else r["id"]) / "cells.csv"
            if r["ok"] != "True" or not cells.exists():
                print(f"[compare] {r['id']} skipped, it has no CFD result")
                continue
            nodes, targets, _ = read_case(cells)
            cases.append((r["id"], nodes, targets[:, 0], {n: float(r[n]) for n in DESIGN_VARS},
                          float(r["V_in"])))
    if not cases:
        raise SystemExit("[compare] no verified design has a CFD result")
    compare_cases(cases, OPT_DIR / "model_comparison.csv")


def compare_cases(cases: list[tuple], path: Path) -> list[dict]:
    "cases holds (id, nodes, CFD pressure, design, V_in). One row per case and model"
    rows = []
    for name, run_dir in MODEL_DIRS.items():
        if not (run_dir / "best.pt").exists():
            print(f"[compare] {name} skipped, no best.pt in {run_dir}")
            continue
        sur = load_surrogate(run_dir)
        for id_, nodes, pressure, design, v_in in cases:
            cfd = cfd_coefficients(nodes, pressure, design, v_in, crop = sur.crop)
            pred = score_nodes(sur, nodes, design, v_in)
            rows.append({"id": id_, "model": name, **design, "V_in": v_in,
                         **{f"{k}_cfd": cfd[k] for k in ("Cl", "Cdp", "L_Dp")},
                         **{f"{k}_pred": pred[k] for k in ("Cl", "Cdp", "L_Dp")},
                         "Cl_error_pct": 100 * (pred["Cl"] - cfd["Cl"]) / cfd["Cl"],
                         "Cdp_error_pct": 100 * (pred["Cdp"] - cfd["Cdp"]) / cfd["Cdp"]})
    if not rows:
        raise SystemExit("[compare] none of MODEL_DIRS holds a trained model")
    with path.open("w", newline = "") as f:
        w = csv.DictWriter(f, fieldnames = list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[compare] -> {path}")
    print(f"  {'id':<10} {'model':<15} {'Cd,p CFD':>9} {'Cd,p pred':>10} {'error':>8} {'Cl/Cd,p CFD':>12} {'pred':>10}")
    for r in sorted(rows, key = lambda r: r["id"]): # stable, so the models keep their order
        print(f"  {r['id']:<10} {r['model']:<15} {r['Cdp_cfd']:9.5f} {r['Cdp_pred']:10.5f} "
              f"{r['Cdp_error_pct']:+7.1f}% {r['L_Dp_cfd']:12.1f} {r['L_Dp_pred']:10.1f}")
    print("  mean absolute error")
    for name in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == name]
        print(f"  {name:<15} Cd,p {np.mean([abs(r['Cdp_error_pct']) for r in mine]):6.2f}%   "
              f"Cl {np.mean([abs(r['Cl_error_pct']) for r in mine]):5.2f}%")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description = __doc__,
                                 formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest = "cmd", required = True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--seed", type = int, default = 0)
    p_chk = sub.add_parser("check-dp")
    p_chk.add_argument("dp_id", type = int)
    p_bench = sub.add_parser("bench")
    p_bench.add_argument("sessions", type = int, nargs = "+")
    sub.add_parser("doe-best")
    sub.add_parser("verify")
    sub.add_parser("compare-models")
    args = ap.parse_args()

    if args.cmd == "run":
        run(args.seed)
    elif args.cmd == "check-dp":
        check_dp(args.dp_id)
    elif args.cmd == "bench":
        bench(args.sessions)
    elif args.cmd == "doe-best":
        doe_best()
    elif args.cmd == "compare-models":
        compare_models()
    else:
        verify()


if __name__ == "__main__":
    main()
