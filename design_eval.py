# libraries

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data import MIN_NODES_AFTER_CROP, ScalerBundle, freestream_reference, knn_edge_index
from evaluate import DEVICE, load_run
from forces import force_coefficient, integrate
from geometry import foil_outline
from pack_h5 import CSV_HEADER, read_case, read_header
from settings import RUN_DIR

# settings

MIN_PANELS_MATCHED = 0.95 # a design whose outline finds fewer cells than this is treated as failed

DESIGN_VARS = ("m", "p", "t", "AoA") # optimised, in this order


@dataclass
class Surrogate:
    "The trained model with everything needed to score a new mesh"
    model: torch.nn.Module
    crop: object
    knn_k: int
    scalers: ScalerBundle


def load_surrogate(run_dir: Path = RUN_DIR) -> Surrogate:
    "The model in run_dir, with its own crop, KNN size and scalers"
    model, data_cfg = load_run(tag = "design", run_dir = run_dir)
    scalers = ScalerBundle.load(run_dir / "scalers.json")
    return Surrogate(model, data_cfg.crop, data_cfg.knn_k, scalers)


@torch.no_grad()
def score_nodes(sur: Surrogate, nodes: np.ndarray, design: dict, v_in: float) -> dict:
    """Lift and pressure drag coefficients of one design from its uncropped cells.

    nodes holds x, y and cell volume per cell, as in the training CSVs. The same
    crop, KNN graph and scaling as in training are applied here.
    """
    nodes = np.asarray(nodes, dtype = np.float64)
    if sur.crop is not None:
        keep = sur.crop.mask(nodes[:, 0], nodes[:, 1])
        nodes = nodes[keep]
    if nodes.shape[0] < MIN_NODES_AFTER_CROP:
        raise ValueError(f"only {nodes.shape[0]} cells inside the crop box")

    xy = nodes[:, :2]
    edge_index = torch.from_numpy(knn_edge_index(xy, sur.knn_k)).to(DEVICE)
    x = torch.from_numpy(sur.scalers.node.transform(nodes)).to(DEVICE)

    # scalar inputs in the order the model was trained with
    values = {**design, "V_in": v_in}
    raw = np.array([[values[name] for name in sur.scalers.scalar_columns]], dtype = np.float64)
    scalars = torch.from_numpy(sur.scalers.scalar.transform(raw)).to(DEVICE)

    pred = sur.model(x, edge_index, scalars, None)
    y = sur.scalers.target.inverse_transform(pred)
    if sur.scalers.target_normalisation != "none":
        v = torch.full((y.shape[0],), v_in, dtype = y.dtype, device = y.device)
        y = y * freestream_reference(v, sur.scalers.target_columns, sur.scalers.rho, like = y)
    pressure = y[:, list(sur.scalers.target_columns).index("static_pressure")].cpu().numpy()

    outline = foil_outline(design["m"], design["p"], design["t"], design["AoA"])
    lift, drag, matched = integrate(xy, pressure, outline)
    cl, cdp = force_coefficient(lift, v_in), force_coefficient(drag, v_in)
    return {
        "Cl": cl,
        "Cdp": cdp,
        "L_Dp": cl / cdp if cdp > 0 else float("nan"),
        "panels_matched": matched,
        "n_cells": int(nodes.shape[0]),
    }


def score_csv(sur: Surrogate, path: Path, design: dict, v_in: float) -> dict:
    "Score a cell-centred Fluent export with the training CSV columns"
    header = read_header(path)
    if header != CSV_HEADER:
        raise ValueError(f"{path.name}: header {header}, expected {CSV_HEADER}")
    nodes, _, _ = read_case(path)
    return score_nodes(sur, nodes, design, v_in)


def cfd_coefficients(nodes: np.ndarray, pressure: np.ndarray, design: dict, v_in: float,
                     crop = None) -> dict:
    "The same integration applied to a CFD pressure field, for verification"
    nodes = np.asarray(nodes, dtype = np.float64)
    pressure = np.asarray(pressure, dtype = np.float64)
    if crop is not None:
        keep = crop.mask(nodes[:, 0], nodes[:, 1])
        nodes, pressure = nodes[keep], pressure[keep]
    outline = foil_outline(design["m"], design["p"], design["t"], design["AoA"])
    lift, drag, matched = integrate(nodes[:, :2], pressure, outline)
    cl, cdp = force_coefficient(lift, v_in), force_coefficient(drag, v_in)
    return {"Cl": cl, "Cdp": cdp, "L_Dp": cl / cdp if cdp > 0 else float("nan"),
            "panels_matched": matched}
