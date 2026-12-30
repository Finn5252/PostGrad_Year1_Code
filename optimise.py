# libraries

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.evaluator import Evaluator
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.problems.static import StaticProblem
from scipy.spatial import cKDTree

from ansys_pipeline import MESH_COMPONENT, Candidate, mesh_and_export
from data import CaseStore, DataConfig, _split_indices
from design_eval import (DESIGN_VARS, MIN_WALL_COVERED, Surrogate, cfd_coefficients, load_surrogate,
                         score_csv, score_nodes)
from evaluate import load_run
from pack_h5 import read_case
from settings import RUN_DIR

# settings

TASK = "compare_models" # "check_dp", "bench", "doe_best", "ga", "verify" or "compare_models"

# "optimisation" and "optimisation_checked" hold the earlier runs, scored with the old pressure drag. Point OPT_DIR at
# "optimisation_checked" to rescore the designs solved there with compare_models
OPT_DIR = RUN_DIR / "optimisation_wall"
DOE_FILE = RUN_DIR / "optimisation" / "doe_cfd_wall.csv" # written by doe_best, read by the drag check

# optimisation problem
V_IN = 10.0 # inlet velocity, m/s
BOUNDS = {"m": (0.0, 0.04), "p": (0.3, 0.4), "t": (0.08, 0.24), "AoA": (0.0, 5.0)} # the DOE ranges
DECIMALS = {"m": 4, "p": 3, "t": 4, "AoA": 2} # designs are rounded to these before meshing
DRAG_FLOOR = 0.917 # a predicted drag below this fraction of the quadratic fit is replaced by the fit
# (2.5th percentile of the CFD over the fit on the training cases, so the CFD itself rarely lies below it)

# genetic algorithm
SEED = 0 # for replicability
POP_SIZE = 40 # designs per generation
N_GEN = 50 # maximum number of generations
PATIENCE = 10 # how many generations the best must see no improvement for before stopping, None = off
REL_TOL = 1e-3 # smallest relative increase that counts as an improvement
SBX_PROB = 0.9 # crossover probability
SBX_ETA = 15 # crossover distribution index
PM_PROB_VAR = 0.25 # mutation probability per variable, 1 / number of variables
PM_ETA = 20 # mutation distribution index
KEEP_FILES = False # keep the mesh and CSV of every candidate

# verification
TOP_K = 3 # GA designs solved in CFD
MIN_SEPARATION = 0.05 # smallest distance between those designs, with each variable scaled by its bounds
VERIFY_DOE = True # also solve the best DOE design again

# checks
CHECK_DP = 2859 # DOE design meshed again by check_dp
BENCH_DPS = (2941, 2686, 3193, 2859) # DOE designs meshed by bench
BENCH_SESSIONS = (1, 2, 4) # numbers of Workbench sessions timed by bench

# models scored by compare_models
MODEL_DIRS = {
    "GATv2, no loss": RUN_DIR,
    "GATv2, surface": RUN_DIR.parent / "surfaceloss_fixed" / "GATv2",
    "GCN, surface": RUN_DIR.parent / "surfaceloss_fixed",
}

TASKS = ("check_dp", "bench", "doe_best", "ga", "verify", "compare_models")
LOG_COLUMNS = ["id", "gen", *DESIGN_VARS, "V_in", "ok", "Cl", "Cdp", "L_Dp", "wall_covered",
               "n_cells", "wb_seconds", "Cdp_surrogate", "Cdp_trend", "replaced", "error"]


# designs

def round_designs(x: np.ndarray) -> np.ndarray:
    "Round each design to DECIMALS, kept inside the bounds"
    x = np.array(x, dtype = np.float64)
    for j, name in enumerate(DESIGN_VARS):
        lo, hi = BOUNDS[name]
        x[..., j] = np.clip(np.round(x[..., j], DECIMALS[name]), lo, hi)
    return x


def as_design(x: np.ndarray) -> dict:
    return {name: float(x[j]) for j, name in enumerate(DESIGN_VARS)}


def design_key(design: dict) -> tuple:
    return tuple(round(design[n], DECIMALS[n]) for n in DESIGN_VARS)


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline = "") as fh:
        writer = csv.DictWriter(fh, fieldnames = columns)
        writer.writeheader()
        writer.writerows(rows)


def append_row(path: Path, row: dict, columns: list[str]) -> None:
    "Add one row, so a crash still leaves a usable file"
    new = not path.exists()
    with path.open("a", newline = "") as fh:
        writer = csv.DictWriter(fh, fieldnames = columns, extrasaction = "ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


class EvalLog:
    "Every design evaluated in one GA run, kept in a CSV so that none is meshed twice"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[tuple, dict] = {}
        if path.exists():
            with path.open(newline = "") as fh:
                for r in csv.DictReader(fh):
                    row = self._parse(r)
                    self.rows[design_key(row)] = row

    @staticmethod
    def _parse(r: dict) -> dict:
        "A CSV row back to numbers and flags"
        row = dict(r)
        for name in (*DESIGN_VARS, "V_in", "Cl", "Cdp", "L_Dp", "wall_covered", "wb_seconds",
                     "Cdp_surrogate", "Cdp_trend"):
            row[name] = float(r[name]) if r.get(name) else float("nan")
        for name in ("ok", "replaced"):
            row[name] = r.get(name) == "True"
        row["gen"] = int(r["gen"])
        row["n_cells"] = int(r["n_cells"]) if r.get("n_cells") else 0
        return row

    def __contains__(self, design: dict) -> bool:
        return design_key(design) in self.rows

    def __getitem__(self, design: dict) -> dict:
        return self.rows[design_key(design)]

    def add(self, row: dict) -> None:
        self.rows[design_key(row)] = row
        append_row(self.path, row, LOG_COLUMNS)


# DOE cases

def open_store() -> tuple[CaseStore, DataConfig]:
    "The training file, with the data config of the run"
    _, data_cfg = load_run(tag = "data")
    return CaseStore(data_cfg), data_cfg


def doe_case(store: CaseStore, data_cfg: DataConfig, dp_id: int) -> tuple[np.ndarray, dict, float]:
    "Cells, design and inlet velocity of one DOE case"
    where = np.flatnonzero(store.dp_ids == dp_id)
    if where.size == 0:
        raise ValueError(f"dp {dp_id} is not in {data_cfg.h5_path}")
    nodes, _, scalars, _ = store.raw_case(int(where[0]))
    s = dict(zip(data_cfg.scalar_columns, scalars))
    return nodes, {n: float(s[n]) for n in DESIGN_VARS}, float(s["V_in"])


# drag check

class DragTrend:
    "Quadratic response surface of Cdp, fitted to the CFD of the training cases"

    def __init__(self) -> None:
        if not DOE_FILE.exists():
            raise FileNotFoundError(f"no {DOE_FILE} -- run with TASK = 'doe_best' first")
        store, data_cfg = open_store()
        train_idx = _split_indices(store.n_cases, data_cfg.split_fractions, data_cfg.split_seed)[0]
        train_ids = {int(i) for i in np.asarray(store.dp_ids)[train_idx]}
        store.close()

        with DOE_FILE.open(newline = "") as fh:
            rows = [r for r in csv.DictReader(fh) if int(r["dp_id"]) in train_ids]
        if len(rows) != len(train_ids):
            raise ValueError(f"{DOE_FILE} has {len(rows)} of the {len(train_ids)} training cases")

        x = np.array([[float(r[n]) for n in (*DESIGN_VARS, "V_in")] for r in rows])
        cdp = np.array([float(r["Cdp"]) for r in rows])
        self.x_min = x.min(axis = 0)
        self.x_span = x.max(axis = 0) - self.x_min
        self.coef = np.linalg.lstsq(self._terms(x), cdp, rcond = None)[0]

    def _terms(self, x: np.ndarray) -> np.ndarray:
        "Constant, linear, squared and product terms of the scaled inputs"
        z = (x - self.x_min) / self.x_span
        n = z.shape[1]
        products = [z[:, i] * z[:, j] for i in range(n) for j in range(i, n)]
        return np.column_stack([np.ones(len(z)), z] + products)

    def __call__(self, design: dict, v_in: float) -> float:
        x = np.array([[*(design[n] for n in DESIGN_VARS), v_in]])
        return float((self._terms(x) @ self.coef)[0])


# evaluation

def result_row(cand: Candidate, gen: int, sur: Surrogate, trend: DragTrend) -> dict:
    "The surrogate's coefficients for one meshed candidate, after the drag check"
    nan = float("nan")
    row = {
        "id": cand.id, "gen": gen, **cand.design, "V_in": cand.v_in, "ok": False,
        "Cl": nan, "Cdp": nan, "L_Dp": nan, "wall_covered": nan, "n_cells": 0,
        "wb_seconds": cand.wb_seconds, "Cdp_surrogate": nan, "Cdp_trend": nan,
        "replaced": False, "error": cand.error,
    }
    if not cand.ok or cand.csv is None:
        return row

    try:
        score = score_csv(sur, cand.csv, cand.design, cand.v_in)
        cdp_trend = trend(cand.design, cand.v_in)
    except Exception as exc: # one failed design must not stop the generation
        row["error"] = f"scoring: {exc}"
        return row

    row.update(score)
    row["Cdp_surrogate"], row["Cdp_trend"] = score["Cdp"], cdp_trend
    # the GA seeks out drag that is predicted too low, so an implausible value is not used
    if np.isfinite(score["Cdp"]) and score["Cdp"] < DRAG_FLOOR * cdp_trend:
        row["Cdp"], row["L_Dp"], row["replaced"] = cdp_trend, score["Cl"] / cdp_trend, True

    if score["wall_covered"] < MIN_WALL_COVERED:
        row["error"] = f"only {score['wall_covered']:.1%} of the outline has first cells"
    elif not np.isfinite(row["L_Dp"]):
        row["error"] = f"pressure drag {row['Cdp']:.3g} is not usable"
    else:
        row["ok"] = True
    return row


def evaluate_designs(
        designs: list[dict],
        gen: int,
        batch_dir: Path,
        sur: Surrogate,
        trend: DragTrend,
        log: EvalLog,
) -> list[dict]:
    "Results for every design in a generation, meshing only those not in the log"
    # keyed by the rounded values, so a design proposed twice is meshed once
    new = {design_key(d): d for d in designs if d not in log}
    if new:
        cands = [
            Candidate(id = f"g{gen:03d}_{k:02d}", folder = batch_dir / f"c{k:02d}", design = d, v_in = V_IN)
            for k, d in enumerate(new.values())
        ]
        mesh_and_export(cands, batch_dir)
        for cand in cands:
            log.add(result_row(cand, gen, sur, trend))
        if not KEEP_FILES:
            shutil.rmtree(batch_dir, ignore_errors = True)
    return [log[d] for d in designs]


# genetic algorithm

def check_config(path: Path) -> None:
    "Write the settings of the run, or check that they match those it was started with"
    config = {
        "seed": SEED,
        "V_in": V_IN,
        "bounds": BOUNDS,
        "decimals": DECIMALS,
        "pop_size": POP_SIZE,
        "n_gen": N_GEN,
        "patience": PATIENCE,
        "rel_tol": REL_TOL,
        "sbx": {"prob": SBX_PROB, "eta": SBX_ETA},
        "pm": {"prob": 1.0, "prob_var": PM_PROB_VAR, "eta": PM_ETA},
        "drag_check": {"trend": "quadratic", "floor": DRAG_FLOOR},
        "min_wall_covered": MIN_WALL_COVERED,
        "run_dir": str(RUN_DIR),
        "mesh_component": MESH_COMPONENT,
    }
    text = json.dumps(config, indent = 2)
    # compared after a round trip through JSON, which turns the tuples into lists
    if path.exists() and json.loads(path.read_text()) != json.loads(text):
        raise ValueError(f"{path} was written with other settings. Change SEED or move {path.parent} away")
    path.write_text(text)


def run_ga() -> None:
    "Maximise Cl / Cdp over the design variables, scored by the surrogate"
    out = OPT_DIR / f"seed{SEED}"
    out.mkdir(parents = True, exist_ok = True)
    check_config(out / "config.json")

    # an interrupted run is replayed from the start: the same seed proposes the same designs, which
    # are already in the log, so only the unfinished ones are meshed
    history_path = out / "history.csv"
    history_path.unlink(missing_ok = True)
    log = EvalLog(out / "evaluations.csv")
    if log.rows:
        print(f"[opt] resuming seed {SEED}: {len(log.rows)} designs already evaluated")

    sur = load_surrogate()
    trend = DragTrend()

    problem = Problem(
        n_var = len(DESIGN_VARS),
        n_obj = 1,
        n_ieq_constr = 1,
        xl = np.array([BOUNDS[n][0] for n in DESIGN_VARS]),
        xu = np.array([BOUNDS[n][1] for n in DESIGN_VARS]),
    )
    algorithm = GA(
        pop_size = POP_SIZE,
        sampling = LHS(),
        crossover = SBX(prob = SBX_PROB, eta = SBX_ETA),
        mutation = PM(prob = 1.0, prob_var = PM_PROB_VAR, eta = PM_ETA),
        eliminate_duplicates = True,
    )
    algorithm.setup(problem, termination = ("n_gen", N_GEN), seed = SEED, verbose = False)

    best_history = []
    for gen in range(1, N_GEN + 1):
        t0 = time.time()
        pop = algorithm.ask()
        x = round_designs(pop.get("X"))
        pop.set("X", x)
        rows = evaluate_designs([as_design(xi) for xi in x], gen, out / f"gen{gen:03d}", sur, trend, log)

        ok = np.array([r["ok"] for r in rows])
        ratio = np.array([r["L_Dp"] if r["ok"] else 0.0 for r in rows])
        # pymoo minimises, so the ratio is negated. A failed design is marked infeasible (constraint > 0)
        objective = -ratio[:, None]
        constraint = np.where(ok, -1.0, 1.0)[:, None]
        Evaluator().eval(StaticProblem(problem, F = objective, G = constraint), pop)
        algorithm.tell(infills = pop)

        best = algorithm.opt[0]
        best_design = as_design(best.X)
        best_ratio = -float(best.F[0]) if best.FEAS[0] else float("nan")
        best_history.append(best_ratio)
        best_row = log[best_design]
        # close to DRAG_FLOOR, the GA is probably exploiting the margin that the drag check allows
        drag_vs_trend = best_row["Cdp_surrogate"] / best_row["Cdp_trend"]
        n_failed = int((~ok).sum())
        n_replaced = sum(r["replaced"] for r in rows)
        minutes = (time.time() - t0) / 60

        row = {
            "gen": gen,
            "n_evals": sum(r["gen"] <= gen for r in log.rows.values()),
            "failed": n_failed,
            "drag_replaced": n_replaced,
            "best_replaced": best_row["replaced"],
            "best_drag_vs_trend": drag_vs_trend,
            "best_L_Dp": best_ratio,
            **best_design,
            "mean_L_Dp": float(ratio[ok].mean()) if ok.any() else float("nan"),
            "minutes": minutes,
        }
        append_row(history_path, row, list(row))

        print(f"[opt] seed {SEED} gen {gen:>3}: best Cl/Cdp {best_ratio:8.2f} at "
              + ", ".join(f"{k}={v:g}" for k, v in best_design.items())
              + f"  ({n_failed} failed, {n_replaced} drag replaced, "
              f"best drag {drag_vs_trend:.2f}x trend, {minutes:.1f} min)"
              + ("  [best uses the quadratic's drag]" if best_row["replaced"] else ""))

        if PATIENCE is not None and len(best_history) > PATIENCE:
            previous = best_history[-1 - PATIENCE]
            if np.isfinite(previous) and best_ratio <= previous * (1 + REL_TOL):
                print(f"[opt] no improvement over {PATIENCE} generations, stopping")
                break

    print(f"[opt] seed {SEED} done: Cl/Cdp {best_ratio:.2f} at {best_design}")


# verification

def select_designs() -> list[dict]:
    "The TOP_K best GA designs that are at least MIN_SEPARATION apart"
    rows = []
    for path in sorted(OPT_DIR.glob("seed*/evaluations.csv")):
        rows += [r for r in EvalLog(path).rows.values() if r["ok"]]
    if not rows:
        raise FileNotFoundError(f"no GA evaluations in {OPT_DIR} -- run with TASK = 'ga' first")
    rows.sort(key = lambda r: -r["L_Dp"])

    span = np.array([BOUNDS[n][1] - BOUNDS[n][0] for n in DESIGN_VARS])
    selected, positions = [], []
    for r in rows:
        x = np.array([r[n] for n in DESIGN_VARS]) / span
        if all(np.linalg.norm(x - other) >= MIN_SEPARATION for other in positions):
            selected.append(r)
            positions.append(x)
        if len(selected) == TOP_K:
            break
    return selected


def verify() -> None:
    "Mesh and solve the best GA designs in CFD, and compare the surrogate with the result"
    out = OPT_DIR / "verify"
    cands, ga_ratio = [], {}
    for k, r in enumerate(select_designs(), start = 1):
        design = {n: r[n] for n in DESIGN_VARS}
        cands.append(Candidate(id = f"ga{k}", folder = out / f"ga{k}", design = design, v_in = V_IN))
        ga_ratio[f"ga{k}"] = r["L_Dp"]
    if VERIFY_DOE:
        if not DOE_FILE.exists():
            raise FileNotFoundError(f"no {DOE_FILE} -- run with TASK = 'doe_best' first")
        with DOE_FILE.open(newline = "") as fh:
            top = next(csv.DictReader(fh)) # sorted, so the first row is the best
        design = {n: float(top[n]) for n in DESIGN_VARS}
        cands.append(
            Candidate(id = f"doe_dp{top['dp_id']}", folder = out / "doe", design = design, v_in = V_IN)
        )

    sur = load_surrogate()
    mesh_and_export(cands, out, solve = True)

    rows = []
    for cand in cands:
        row = {"id": cand.id, **cand.design, "V_in": cand.v_in, "ok": cand.ok, "error": cand.error,
               "L_Dp_ga": ga_ratio.get(cand.id, float("nan"))}
        if cand.ok:
            nodes, targets, _ = read_case(cand.csv, columns = ("static_pressure",))
            cfd = cfd_coefficients(nodes, targets[:, 0], cand.design, cand.v_in, sur.crop)
            pred = score_nodes(sur, nodes, cand.design, cand.v_in)
            row.update({f"{k}_cfd": v for k, v in cfd.items()})
            row.update({f"{k}_pred": v for k, v in pred.items() if k != "n_cells"})
            row["L_Dp_error_pct"] = 100 * (pred["L_Dp"] - cfd["L_Dp"]) / cfd["L_Dp"]
        rows.append(row)

    # a failed design has fewer columns, so they are collected over all rows
    first = ["id", *DESIGN_VARS]
    columns = first + sorted({k for r in rows for k in r} - set(first))
    path = OPT_DIR / "verification.csv"
    write_rows(path, rows, columns)

    print("\n" + "=" * 78)
    print(f"{'Cl/Cdp':<10} {'GA run':>8} {'solved mesh':>12} {'CFD':>9}")
    print("=" * 78)
    for r in rows:
        if r["ok"]:
            print(f"{r['id']:<10} {r['L_Dp_ga']:>8.2f} {r['L_Dp_pred']:>12.2f} {r['L_Dp_cfd']:>9.2f}  "
                  f"(surrogate {r['L_Dp_error_pct']:+.1f}% vs CFD)")
        else:
            print(f"{r['id']:<10} {r['L_Dp_ga']:>8.2f}  failed: {r['error']}")
    print("=" * 78)
    print(f"[verify] -> {path}")


def compare_models() -> None:
    "Score every verified design with each trained model, on the mesh its CFD was solved on"
    path = OPT_DIR / "verification.csv"
    if not path.exists():
        raise FileNotFoundError(f"no {path} -- run with TASK = 'verify' first")
    with path.open(newline = "") as fh:
        verified = list(csv.DictReader(fh))

    cases = []
    for r in verified:
        folder = "doe" if r["id"].startswith("doe") else r["id"]
        cells = OPT_DIR / "verify" / folder / "cells.csv"
        if r["ok"] != "True" or not cells.exists():
            print(f"[compare] {r['id']} skipped, no CFD result")
            continue
        nodes, targets, _ = read_case(cells, columns = ("static_pressure",))
        cases.append((r["id"], nodes, targets[:, 0], {n: float(r[n]) for n in DESIGN_VARS}, float(r["V_in"])))
    if not cases:
        raise ValueError(f"no design in {path} has a CFD result")

    rows = []
    for name, run_dir in MODEL_DIRS.items():
        if not (run_dir / "best.pt").exists():
            print(f"[compare] {name} skipped, no best.pt in {run_dir}")
            continue
        sur = load_surrogate(run_dir)
        for case_id, nodes, pressure, design, v_in in cases:
            cfd = cfd_coefficients(nodes, pressure, design, v_in, sur.crop)
            pred = score_nodes(sur, nodes, design, v_in)
            rows.append({
                "id": case_id, "model": name, **design, "V_in": v_in,
                **{f"{k}_cfd": cfd[k] for k in ("Cl", "Cdp", "L_Dp")},
                **{f"{k}_pred": pred[k] for k in ("Cl", "Cdp", "L_Dp")},
                "Cl_error_pct": 100 * (pred["Cl"] - cfd["Cl"]) / cfd["Cl"],
                "Cdp_error_pct": 100 * (pred["Cdp"] - cfd["Cdp"]) / cfd["Cdp"],
            })
    if not rows:
        raise FileNotFoundError("no best.pt in any of MODEL_DIRS")
    out = OPT_DIR / "model_comparison.csv"
    write_rows(out, rows, list(rows[0]))

    print("\n" + "=" * 78)
    print(f"{'id':<10} {'model':<15} {'Cdp CFD':>9} {'Cdp pred':>9} {'error':>8} "
          f"{'Cl/Cdp CFD':>11} {'pred':>9}")
    print("=" * 78)
    for r in sorted(rows, key = lambda r: r["id"]):
        print(f"{r['id']:<10} {r['model']:<15} {r['Cdp_cfd']:>9.5f} {r['Cdp_pred']:>9.5f} "
              f"{r['Cdp_error_pct']:>+7.1f}% {r['L_Dp_cfd']:>11.1f} {r['L_Dp_pred']:>9.1f}")
    print("=" * 78)
    print("mean |error|")
    for name in MODEL_DIRS:
        own = [r for r in rows if r["model"] == name]
        if own:
            cdp_error = np.mean([abs(r["Cdp_error_pct"]) for r in own])
            cl_error = np.mean([abs(r["Cl_error_pct"]) for r in own])
            print(f"  {name:<15} Cdp {cdp_error:>6.2f}%   Cl {cl_error:>5.2f}%")
    print(f"[compare] -> {out}")


# checks and baseline

def doe_best() -> None:
    "Cl / Cdp of every DOE case from its CFD pressure, integrated as for the surrogate"
    store, data_cfg = open_store()
    i_pressure = list(data_cfg.target_columns).index("static_pressure")
    rows = []
    for i in range(store.n_cases):
        nodes, targets, scalars, dp_id = store.raw_case(i)
        s = dict(zip(data_cfg.scalar_columns, scalars))
        design = {n: float(s[n]) for n in DESIGN_VARS}
        v_in = float(s["V_in"])
        cfd = cfd_coefficients(nodes, targets[:, i_pressure], design, v_in, data_cfg.crop)
        rows.append({"dp_id": dp_id, **design, "V_in": v_in, **cfd})
    store.close()

    # best first, with any case that has no valid ratio at the end
    rows.sort(key = lambda r: -np.nan_to_num(r["L_Dp"], nan = -np.inf))
    DOE_FILE.parent.mkdir(parents = True, exist_ok = True)
    write_rows(DOE_FILE, rows, list(rows[0]))

    print("\n" + "=" * 78)
    print(f"{'dp':>6} {'m':>7} {'p':>6} {'t':>7} {'AoA':>6} {'V_in':>6} {'Cl':>7} {'Cdp':>8} {'Cl/Cdp':>8}")
    print("=" * 78)
    for r in rows[:10]:
        print(f"{r['dp_id']:>6} {r['m']:>7.4f} {r['p']:>6.3f} {r['t']:>7.4f} {r['AoA']:>6.2f} "
              f"{r['V_in']:>6.2f} {r['Cl']:>7.4f} {r['Cdp']:>8.5f} {r['L_Dp']:>8.2f}")
    print("=" * 78)
    print(f"[doe] {len(rows)} cases -> {DOE_FILE}")


def check_dp() -> None:
    "Mesh one DOE design again and compare it with its training case"
    sur = load_surrogate()
    store, data_cfg = open_store()
    nodes_ref, design, v_in = doe_case(store, data_cfg, CHECK_DP)
    store.close()

    out = OPT_DIR / f"check_dp{CHECK_DP}"
    cand = Candidate(id = f"check_dp{CHECK_DP}", folder = out / "c00", design = design, v_in = v_in)
    mesh_and_export([cand], out)
    if not cand.ok:
        raise RuntimeError(f"dp {CHECK_DP} failed: {cand.error}")
    nodes_new, _, _ = read_case(cand.csv, columns = ())

    # each new cell against the training cell nearest to it
    dist, idx = cKDTree(nodes_ref[:, :2]).query(nodes_new[:, :2])
    vol_ref = nodes_ref[idx, 2]
    vol_diff = np.abs(nodes_new[:, 2] - vol_ref) / np.maximum(np.abs(vol_ref), 1e-30)
    report = {
        "dp_id": CHECK_DP,
        "design": design,
        "V_in": v_in,
        "cells_training": int(nodes_ref.shape[0]),
        "cells_new": int(nodes_new.shape[0]),
        "centroid_distance_max": float(dist.max()),
        "centroid_distance_median": float(np.median(dist)),
        "cell_volume_rel_diff_max": float(vol_diff.max()),
        "surrogate_on_training_mesh": score_nodes(sur, nodes_ref, design, v_in),
        "surrogate_on_new_mesh": score_nodes(sur, nodes_new, design, v_in),
    }
    text = json.dumps(report, indent = 2)
    (out / "check.json").write_text(text)
    print(text)
    if nodes_ref.shape[0] == nodes_new.shape[0] and dist.max() < 1e-6:
        print("[check] the training mesh is reproduced")
    else:
        print("[check] the meshes differ, compare the two surrogate results above")


def bench() -> None:
    "Time the meshing of BENCH_DPS with each number of Workbench sessions"
    sur = load_surrogate()
    store, data_cfg = open_store()
    designs = {dp_id: doe_case(store, data_cfg, dp_id)[1:] for dp_id in BENCH_DPS}
    store.close()

    results = []
    for n in BENCH_SESSIONS:
        out = OPT_DIR / f"bench_{n}sessions"
        shutil.rmtree(out, ignore_errors = True)
        cands = [
            Candidate(id = f"dp{dp_id}", folder = out / f"dp{dp_id}", design = design, v_in = v_in)
            for dp_id, (design, v_in) in designs.items()
        ]
        t0 = time.time()
        mesh_and_export(cands, out, sessions = n)
        minutes = (time.time() - t0) / 60
        results.append((n, minutes, sum(c.ok for c in cands)))

        print(f"[bench] {n} session(s): {minutes:.1f} min")
        for c in cands:
            if c.ok:
                ratio = score_csv(sur, c.csv, c.design, c.v_in)["L_Dp"]
                print(f"    {c.id:<8} Cl/Cdp {ratio:>7.1f}  Workbench {c.wb_seconds:.0f} s")
            else:
                print(f"    {c.id:<8} failed: {c.error}")

    print("\n" + "=" * 78)
    print(f"{'sessions':>8} {'minutes':>8} {'ok':>4} {'speed-up':>9}")
    print("=" * 78)
    for n, minutes, n_ok in results:
        print(f"{n:>8} {minutes:>8.1f} {n_ok:>4} {results[0][1] / minutes:>8.2f}x")
    print("=" * 78)


def main() -> None:
    if TASK not in TASKS:
        raise ValueError(f"TASK must be one of {TASKS}, got {TASK!r}")
    if TASK == "check_dp":
        check_dp()
    elif TASK == "bench":
        bench()
    elif TASK == "doe_best":
        doe_best()
    elif TASK == "ga":
        run_ga()
    elif TASK == "verify":
        verify()
    else:
        compare_models()


if __name__ == "__main__":
    main()
