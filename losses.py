# libraries

from __future__ import annotations

import hashlib
import json
import shutil

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

from data import CaseStore, DataConfig, ScalerBundle, delaunay_pairs, targets_to_physical
from geometry import (
    CHORD, LEADING_EDGE_X, LEADING_EDGE_Y, MAX_FIRST_SPACING, N_PANELS, WALL_PANELS, WALL_SEARCH, first_cells,
    foil_outline, panels,
)
from settings import MU, RHO

SURFACE_LOSSES = ("drag", "cp") # use the pressure at the surface panels
PHYSICS_LOSSES = ("continuity", "momentum") # the PINN terms, residuals of the RANS equations
ADDITIONAL_LOSSES = SURFACE_LOSSES + PHYSICS_LOSSES
REG_MODES = ("error", "prediction") # smoothness term, on the error or on the prediction itself
WEIGHTING_MODES = ("fixed", "cov") # constant weights, or weights from each loss's coefficient of variation
GEOMETRY_COLUMNS = ("m", "p", "t", "AoA") # the scalars needed to rebuild the foil outline
PANEL_VERSION = "wall-faces-v1" # part of the cache key, change it whenever the panel construction changes

# cells closer to the foil than this (in chords) are left out of the physics losses. There the cells are
# stretched about 250:1 and the discrete residual of the CFD itself is larger than the error of a trained model
WALL_DISTANCE = 0.02
MIN_STENCIL_QUALITY = 1e-3 # 1 = neighbours in all directions, 0 = all on one line and no gradient across it


# panel geometry

class PanelCache:
    """On-disk cache of the surface panels, keyed like GraphCache. A panel is the wall face of one first cell,
    the same faces forces.py integrates over"""

    def __init__(self, cfg: DataConfig, store: CaseStore) -> None:
        names = list(cfg.scalar_columns)
        missing = [n for n in GEOMETRY_COLUMNS if n not in names]
        if missing:
            raise KeyError(f"the surface losses need scalar columns {missing} to rebuild the foil")
        self.geometry_pos = [names.index(n) for n in GEOMETRY_COLUMNS]
        self.node_pos = [store.x_pos, store.y_pos, list(cfg.node_columns).index("cell_volume")]

        # everything that affects the panels goes into the hash, as for the KNN cache
        payload = {
            "graphs": cfg.cache_key(store.fingerprint),
            "n_panels": WALL_PANELS,
            "wall_search": WALL_SEARCH,
            "max_first_spacing": MAX_FIRST_SPACING,
            "leading_edge": [LEADING_EDGE_X, LEADING_EDGE_Y],
            "version": PANEL_VERSION,
        }
        blob = json.dumps(payload, sort_keys = True).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:16]
        self.path = Path(cfg.cache_dir) / f"panels_{self.key}.npz"
        self.store = store
        self._arrays: Optional[dict[str, np.ndarray]] = None

    def build_or_load(self, verbose: bool = True) -> None:
        if self.path.exists():
            with np.load(self.path) as z:
                self._arrays = {name: z[name] for name in z.files}
            if verbose:
                print(f"[data] loaded cached surface panels from {self.path}")
        else:
            self._build(verbose)

        if len(self._arrays["offsets"]) != self.store.n_cases + 1:
            raise RuntimeError(f"panel cache {self.path} does not match the store; delete it to rebuild")

        covered = self._arrays["covered"]
        if verbose:
            worst = int(covered.argmin())
            print(
                f"[data] foil surface covered by first cells: {covered.mean():.2%} "
                f"(worst case {covered[worst]:.2%}, dp_id={int(self.store.dp_ids[worst])})"
            )

    def _build(self, verbose: bool) -> None:
        if verbose:
            print(f"[data] building surface panels -> {self.path}")
        parts = {name: [] for name in ("cell", "normal", "ds")}
        offsets, covered = [0], []
        for i in range(self.store.n_cases):
            nodes, _, scalars, _ = self.store.cropped_case(i)
            design = [float(scalars[j]) for j in self.geometry_pos]
            cell, _, normal, ds, fraction = first_cells(nodes[:, self.node_pos], design)
            for name, value in zip(parts, (cell, normal, ds)):
                parts[name].append(value)
            offsets.append(offsets[-1] + len(ds))
            covered.append(fraction)
            if verbose and (i + 1) % 100 == 0:
                print(f"[data]   {i + 1}/{self.store.n_cases} cases")

        arrays = {name: np.concatenate(values) for name, values in parts.items()}
        arrays["cell"] = arrays["cell"].astype(np.int64)
        arrays["offsets"] = np.asarray(offsets, dtype = np.int64)
        arrays["covered"] = np.asarray(covered)
        self.path.parent.mkdir(parents = True, exist_ok = True)
        np.savez_compressed(self.path, **arrays)
        self._arrays = arrays

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        "Cell, n_x * ds and ds of every panel of case i"
        if self._arrays is None:
            self.build_or_load()
        a, b = int(self._arrays["offsets"][i]), int(self._arrays["offsets"][i + 1])
        ds = self._arrays["ds"][a:b]
        return self._arrays["cell"][a:b], self._arrays["normal"][a:b, 0] * ds, ds


# stencils for the spatial derivatives

class StencilCache:
    """On-disk cache of the neighbours used for spatial derivatives and the distance of each cell to the foil,
    memory-mapped and read one case at a time. The neighbours come from a Delaunay triangulation of the cell
    centres, since in the stretched near-wall cells the nearest neighbours all lie along the wall normal"""
    VERSION = "delaunay-v2"

    def __init__(self, cfg: DataConfig, store: CaseStore) -> None:
        names = list(cfg.scalar_columns)
        missing = [n for n in GEOMETRY_COLUMNS if n not in names]
        if missing:
            raise KeyError(f"the physics losses need scalar columns {missing} to rebuild the foil")
        self.geometry_pos = [names.index(n) for n in GEOMETRY_COLUMNS]

        payload = {
            "graphs": cfg.cache_key(store.fingerprint),
            "n_panels": N_PANELS,
            "leading_edge": [LEADING_EDGE_X, LEADING_EDGE_Y],
            "version": self.VERSION,
        }
        blob = json.dumps(payload, sort_keys = True).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:16]
        self.dir = Path(cfg.cache_dir) / f"stencils_{self.key}"
        self.store = store
        self._offsets: Optional[np.ndarray] = None

    def build_or_load(self, verbose: bool = True) -> None:
        if not (self.dir / "offsets.npy").exists():
            self._build(verbose)
        elif verbose:
            print(f"[data] loaded cached derivative stencils from {self.dir}")

        self._offsets = np.load(self.dir / "offsets.npy") # (n_cases + 1, 2), pairs and cells
        self._pairs = np.memmap(self.dir / "pairs.bin", dtype = np.int32, mode = "r").reshape(-1, 2)
        self._distance = np.memmap(self.dir / "distance.bin", dtype = np.float32, mode = "r")
        n_pairs, n_cells = self._offsets[-1]
        if len(self._offsets) != self.store.n_cases + 1 or len(self._pairs) != n_pairs or len(self._distance) != n_cells:
            raise RuntimeError(f"stencil cache {self.dir} is inconsistent; delete it to rebuild")

    def _build(self, verbose: bool) -> None:
        # built in a _tmp folder and renamed when complete, so a half-built cache is never used
        tmp = self.dir.with_name(self.dir.name + "_tmp")
        if tmp.exists():
            shutil.rmtree(tmp) # left over from an interrupted build
        tmp.mkdir(parents = True)
        if verbose:
            print(f"[data] building derivative stencils -> {self.dir}")

        offsets = [(0, 0)]
        with open(tmp / "pairs.bin", "wb") as fp, open(tmp / "distance.bin", "wb") as fd:
            for i in range(self.store.n_cases):
                nodes, _, scalars, _ = self.store.cropped_case(i)
                xy = nodes[:, [self.store.x_pos, self.store.y_pos]]
                pairs, distance = delaunay_stencil(xy, [float(scalars[j]) for j in self.geometry_pos])
                pairs.tofile(fp)
                distance.tofile(fd)
                offsets.append((offsets[-1][0] + len(pairs), offsets[-1][1] + len(distance)))
                if verbose and (i + 1) % 100 == 0:
                    print(f"[data]   {i + 1}/{self.store.n_cases} cases")

        # offsets written last
        np.save(tmp / "offsets.npy", np.asarray(offsets, dtype = np.int64))
        tmp.rename(self.dir)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        "Neighbour pairs (E, 2) and distance to the foil (N,) of case i"
        if self._offsets is None:
            self.build_or_load()
        (a, c), (b, d) = self._offsets[i], self._offsets[i + 1]
        return self._pairs[a:b], self._distance[c:d]


def delaunay_stencil(xy: np.ndarray, design: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    "Unordered neighbour pairs (E, 2) and the distance to the foil (N,), which is 0 on the edge of the crop"
    pairs, crop_edge = delaunay_pairs(xy)
    mid, _, _ = panels(foil_outline(*design))
    distance, _ = cKDTree(mid).query(xy)
    distance[crop_edge] = 0.0 # one-sided stencils, left out like the near-wall cells
    return pairs.astype(np.int32), distance.astype(np.float32)


def stencil_weights(xy: Tensor, pairs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Least-squares derivative weights, inverse-distance weighted. Returns the directed pairs (src, dst), the
    weights (2E, 2) with d f / d x_k = sum over dst of w_k * (f_dst - f_src), and the quality (N,) of each stencil"""
    src, dst = torch.cat([pairs, pairs.flip(0)], dim = 1)
    d = xy[dst] - xy[src]
    w = 1.0 / d.pow(2).sum(dim = 1).clamp_min(1e-30)

    def node_sum(values: Tensor) -> Tensor:
        return values.new_zeros(xy.size(0)).index_add(0, src, values)

    # the 2 x 2 normal equations of each cell, solved in closed form
    a = node_sum(w * d[:, 0]**2)
    b = node_sum(w * d[:, 0] * d[:, 1])
    c = node_sum(w * d[:, 1]**2)
    det = a * c - b**2
    quality = 4 * det / (a + c).clamp_min(1e-30)**2
    det = torch.where(quality > MIN_STENCIL_QUALITY, det, torch.ones_like(det)) # those cells are left out later
    wx = w * (c[src] * d[:, 0] - b[src] * d[:, 1]) / det[src]
    wy = w * (a[src] * d[:, 1] - b[src] * d[:, 0]) / det[src]
    return src, dst, torch.stack([wx, wy], dim = 1), quality


def gradient(field: Tensor, src: Tensor, dst: Tensor, weights: Tensor) -> Tensor:
    "Spatial derivatives (N, C, 2) of a field (N, C) from the output of stencil_weights"
    diff = (field[dst] - field[src]).unsqueeze(2) * weights.unsqueeze(1)
    return field.new_zeros(field.size(0), field.size(1), 2).index_add(0, src, diff)


# surface losses

def pressure_drag_coefficients(
        pressure: Tensor, # (N,) Pa, every node in the batch
        panel_index: Tensor, # (P,) first cell of each panel
        panel_nx_ds: Tensor, # (P,) outward normal x component times panel length
        node_batch: Tensor, # (N,) which case each node belongs to
        v_in: Tensor, # (B,) inlet velocity per case
        n_graphs: int,
) -> Tensor:
    "Cdp per case: F_x = -sum p n_x ds over 0.5 rho V^2 c"
    contrib = -pressure[panel_index] * panel_nx_ds
    # the case comes from the node a panel points at, so a wrong offset puts it in the wrong case
    case = node_batch[panel_index]
    drag = contrib.new_zeros(n_graphs).index_add(0, case, contrib) # panel contributions summed per case
    return drag / (0.5 * RHO * v_in**2 * CHORD)


class _PhysicalLoss:
    "What the additional losses share: the scalers and the fields in physical units"

    def __init__(self, scalers: ScalerBundle) -> None:
        if scalers.target_normalisation != "none" and scalers.rho != RHO:
            raise ValueError(f"scalers use rho={scalers.rho} but settings.py has RHO={RHO}")
        self.scalers = scalers
        self.names = list(scalers.target_columns)

    def fields(self, z: Tensor, batch, *names: str) -> tuple[Tensor, ...]:
        "The named fields in Pa and m/s at every node, from scaled targets or predictions"
        # double precision, since the forces are small differences of large pressures
        y = targets_to_physical(z.double(), batch, self.scalers)
        return tuple(y[:, self.names.index(n)] for n in names)

    def pressure(self, z: Tensor, batch) -> Tensor:
        return self.fields(z, batch, "static_pressure")[0]


class DragLoss(_PhysicalLoss):
    "Absolute error in pressure drag coefficient, per case, averaged over the cases in the batch"

    def coefficients(self, z: Tensor, batch) -> Tensor:
        "Cdp per case from scaled targets or predictions, shape (num_graphs,)"
        pressure = self.pressure(z, batch)
        v_in = batch.v_in.to(pressure) # raw, one per case
        return pressure_drag_coefficients(
            pressure, batch.panel_index, batch.panel_nx_ds, batch.batch, v_in, int(batch.num_graphs)
        )

    def __call__(self, pred: Tensor, batch) -> Tensor:
        cd_pred = self.coefficients(pred, batch)
        with torch.no_grad():
            cd_true = self.coefficients(batch.y, batch)
        return (cd_pred - cd_true).abs().mean().to(pred.dtype)


class SurfaceCpLoss(_PhysicalLoss):
    """Squared Cp error in the first cell of each surface panel, length-weighted per case
    (sum ds e^2 / sum ds), averaged over the cases in the batch. Same panels as DragLoss"""

    def surface_cp(self, z: Tensor, batch) -> Tensor:
        "Cp at every panel in the batch, from scaled targets or predictions"
        pressure = self.pressure(z, batch)
        case = batch.batch[batch.panel_index]
        q = 0.5 * RHO * batch.v_in.to(pressure)**2 # one per case
        return pressure[batch.panel_index] / q[case]

    def per_case(self, pred: Tensor, batch) -> Tensor:
        "Length-weighted mean squared Cp error of each case, shape (num_graphs,)"
        with torch.no_grad():
            cp_true = self.surface_cp(batch.y, batch)
        err2 = (self.surface_cp(pred, batch) - cp_true)**2
        ds = batch.panel_ds
        case = batch.batch[batch.panel_index]
        n = int(batch.num_graphs)
        num = err2.new_zeros(n).index_add(0, case, ds * err2)
        den = ds.new_zeros(n).index_add(0, case, ds)
        return num / den

    def __call__(self, pred: Tensor, batch) -> Tensor:
        return self.per_case(pred, batch).mean().to(pred.dtype)


# physics losses (PINN)

class _PhysicsLoss(_PhysicalLoss):
    """Mean squared residual of an equation, area-weighted per case (sum A R^2 / sum A), averaged over the cases
    in the batch. Everything is nondimensional: lengths over the chord, velocity over V_in, pressure as Cp.
    Derivatives are taken over neighbouring cells, not with autograd: the network passes messages between cells,
    so the derivative of its output with respect to the input x is not the slope of the field"""

    def __init__(self, scalers: ScalerBundle) -> None:
        super().__init__(scalers)
        missing = [n for n in ("x_velocity", "y_velocity") if n not in self.names]
        if missing:
            raise KeyError(f"the physics losses need {missing} among the target columns")

    def residuals(self, fields: Tensor, grads: Tensor, batch, v_in: Tensor, stencil) -> tuple[Tensor, ...]:
        raise NotImplementedError

    def __call__(self, pred: Tensor, batch) -> Tensor:
        u, v, p = self.fields(pred, batch, "x_velocity", "y_velocity", "static_pressure")
        v_in = batch.v_in.to(u)[batch.batch] # one per node
        fields = torch.stack([u / v_in, v / v_in, p / (0.5 * RHO * v_in**2)], dim = 1)

        *stencil, quality = stencil_weights(batch.cell_xy / CHORD, batch.stencil_index)
        grads = gradient(fields, *stencil) # (N, 3, 2)
        r2 = sum(r**2 for r in self.residuals(fields, grads, batch, v_in, stencil))

        area = batch.cell_area * (batch.wall_distance > WALL_DISTANCE * CHORD) * (quality > MIN_STENCIL_QUALITY)
        n = int(batch.num_graphs)
        num = r2.new_zeros(n).index_add(0, batch.batch, area * r2)
        den = r2.new_zeros(n).index_add(0, batch.batch, area)
        return (num / den).mean().to(pred.dtype)


class ContinuityLoss(_PhysicsLoss):
    "Conservation of mass: du/dx + dv/dy = 0"

    def residuals(self, fields, grads, batch, v_in, stencil):
        return (grads[:, 0, 0] + grads[:, 1, 1],)


class MomentumLoss(_PhysicsLoss):
    """Steady incompressible RANS momentum in x and y. The turbulent viscosity is the CFD's own, given as data
    and not predicted, since without it the equations are not the ones Fluent solved"""

    def residuals(self, fields, grads, batch, v_in, stencil):
        u, v = fields[:, 0], fields[:, 1]
        (ux, uy), (vx, vy), (cpx, cpy) = (grads[:, k].unbind(dim = 1) for k in range(3))
        nu = (MU + batch.turbulent_viscosity) / (RHO * v_in * CHORD) # 1 / Re, with the turbulent part
        shear = nu * (uy + vx)
        stress = gradient(torch.stack([2 * nu * ux, shear, 2 * nu * vy], dim = 1), *stencil)
        return (
            u * ux + v * uy + 0.5 * cpx - stress[:, 0, 0] - stress[:, 1, 1],
            u * vx + v * vy + 0.5 * cpy - stress[:, 1, 0] - stress[:, 2, 1],
        )


# smoothness loss

def laplacian_penalty(
        pred: Tensor,  # (N, n_outputs), scaled
        target: Tensor, # (N, n_outputs), scaled
        edge_index: Tensor, # (2, E) unordered pairs
        edge_weight: Tensor, # (E,) Gaussian kernel values
        mode: str = "error",
) -> Tensor:
    "Weighted mean squared difference between neighbouring nodes, of the error or of the prediction"
    if mode not in REG_MODES:
        raise ValueError(f"mode must be one of {REG_MODES}, got {mode!r}")
    field = pred - target if mode == "error" else pred
    src, dst = edge_index
    # mean over the output channels
    diff2 = (field[src] - field[dst]).pow(2).mean(dim = 1)
    # weighted mean over pairs
    return (edge_weight * diff2).sum() / edge_weight.sum().clamp_min(1e-12)


# building the losses that are switched on

LOSS_CLASSES = {"drag": DragLoss, "cp": SurfaceCpLoss, "continuity": ContinuityLoss, "momentum": MomentumLoss}


def build_losses(
        names: Sequence[str], cfg: DataConfig, store: CaseStore, scalers: ScalerBundle,
) -> tuple[dict, Optional[PanelCache], Optional[StencilCache]]:
    "The losses by name, with the caches their batches need. A new loss only needs an entry in LOSS_CLASSES"
    losses = {name: LOSS_CLASSES[name](scalers) for name in names}
    panel_cache = PanelCache(cfg, store) if set(names) & set(SURFACE_LOSSES) else None
    stencil_cache = StencilCache(cfg, store) if set(names) & set(PHYSICS_LOSSES) else None
    for cache in (panel_cache, stencil_cache):
        if cache is not None:
            cache.build_or_load()
    return losses, panel_cache, stencil_cache


# weighting of the field loss against the additional losses

class FixedWeighting:
    "Constant coefficients (field, then each additional loss) on the raw losses"

    def __init__(self, reference: Sequence[float]) -> None:
        self.reference = tuple(reference)

    def weights(self) -> tuple[float, ...]:
        return self.reference

    def observe(self, losses: Sequence[float]) -> None:
        pass # nothing to track, present so both weightings are used the same way

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass

    def summary(self) -> dict:
        return {"mode": "fixed", "weights": list(self.reference)}


class CoVWeighting:
    """Coefficient-of-variation weighting of the field loss and any number of additional losses. Each loss is
    divided by its own running mean, and a loss whose ratio varies more, relative to its mean, gets a larger weight"""
    STATE = ("step", "smoothed", "n", "mean_L", "mean_l", "M_l") # everything needed to continue a run

    def __init__(self, reference: Sequence[float], scales: Sequence[float], window: int, warmup: int) -> None:
        self.reference = tuple(reference) # used for the logged loss and for model selection only
        self.scales = np.asarray(scales, dtype = np.float64) # field loss reference / reference of each loss, 1 for the field
        self.window = window
        self.warmup = warmup
        self.step = 0
        self.smoothed = np.zeros(len(self.scales)) # each loss averaged over the last window steps
        self.n = 0 # observations fed to the CoV statistics
        self.mean_L = np.zeros(len(self.scales)) # running mean of the smoothed losses
        self.mean_l = np.zeros(len(self.scales)) # running mean of the loss ratios, smoothed / mean_L
        self.M_l = np.zeros(len(self.scales)) # running variance of the loss ratios

    def alphas(self) -> np.ndarray:
        "Weights summing to 1"
        equal = np.full(len(self.scales), 1 / len(self.scales))
        if self.step < self.warmup or self.n < 2:
            return equal
        c = np.sqrt(self.M_l) / self.mean_l # coefficient of variation of each loss ratio
        # equal weights if a statistic is not usable yet, e.g. a loss that has not varied
        if not np.all(np.isfinite(c)) or c.sum() <= 0:
            return equal
        return c / c.sum()

    def weights(self) -> tuple[float, ...]:
        "Coefficients on the raw losses"
        return tuple(float(w) for w in self.alphas() * self.scales)

    def observe(self, losses: Sequence[float]) -> None:
        self.step += 1
        self.smoothed += (np.asarray(losses) - self.smoothed) / min(self.step, self.window)
        # statistics start once the window has filled, so early single-case values never enter them
        if self.step < self.window:
            return
        self.n += 1
        t = self.n
        ratio = self.smoothed / self.mean_L if t > 1 else np.ones(len(self.scales)) # no mean to divide by on the first observation
        self.mean_L += (self.smoothed - self.mean_L) / t
        previous = self.mean_l.copy()
        self.mean_l += (ratio - self.mean_l) / t
        # variance updated in place from the mean before and after this observation
        self.M_l = (1 - 1 / t) * self.M_l + (ratio - previous) * (ratio - self.mean_l) / t

    def state_dict(self) -> dict:
        return {name: np.copy(getattr(self, name)) for name in self.STATE}

    def load_state_dict(self, state: dict) -> None:
        for name in self.STATE:
            value = state[name]
            setattr(self, name, int(value) if np.ndim(value) == 0 else np.copy(value))

    def summary(self) -> dict:
        return {
            "mode": "cov",
            "scales": self.scales.tolist(),
            "window_steps": self.window,
            "warmup_steps": self.warmup,
            "reference_weights": list(self.reference),
        }
