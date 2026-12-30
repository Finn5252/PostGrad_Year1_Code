# libraries

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from data import CropBox, MIN_NODES_AFTER_CROP, ScalerBundle, build_edge_index, freestream_reference
from evaluate import DEVICE, load_run
from forces import force_coefficient, pressure_forces
from geometry import first_cells
from model import GCNSurrogate
from pack_h5 import read_case
from settings import RUN_DIR

# settings

DESIGN_VARS = ("m", "p", "t", "AoA") # the variables being optimised
MIN_WALL_COVERED = 0.95 # a design with first cells on a smaller fraction of its outline has failed


@dataclass
class Surrogate:
    "A trained model with everything needed to score a new mesh"
    model: GCNSurrogate
    crop: Optional[CropBox]
    graph: str
    knn_k: int
    scalers: ScalerBundle


def load_surrogate(run_dir: Path = RUN_DIR) -> Surrogate:
    "The model in the run directory, with its own crop, graph and scalers"
    model, data_cfg = load_run(tag = "design", run_dir = run_dir)
    scalers = ScalerBundle.load(run_dir / "scalers.json")
    return Surrogate(model, data_cfg.crop, data_cfg.graph, data_cfg.knn_k, scalers)


def coefficients(nodes: np.ndarray, pressure: np.ndarray, design: dict, v_in: float) -> dict:
    "Cl, Cdp and their ratio from the pressure in Pa at each cell"
    wall = first_cells(nodes, [design[n] for n in DESIGN_VARS])
    lift, drag = pressure_forces(wall, pressure)
    cl, cdp = force_coefficient(lift, v_in), force_coefficient(drag, v_in)
    return {
        "Cl": cl,
        "Cdp": cdp,
        "L_Dp": cl / cdp if cdp > 0 else float("nan"), # a negative drag would give a meaningless ratio
        "wall_covered": wall[-1],
    }


@torch.no_grad()
def score_nodes(sur: Surrogate, nodes: np.ndarray, design: dict, v_in: float) -> dict:
    "Predicted coefficients of one design from its cells (x, y, volume), prepared as for training"
    nodes = np.asarray(nodes, dtype = np.float64)
    if sur.crop is not None:
        keep = sur.crop.mask(nodes[:, 0], nodes[:, 1])
        nodes = nodes[keep]
    if nodes.shape[0] < MIN_NODES_AFTER_CROP:
        raise ValueError(f"only {nodes.shape[0]} cells inside the crop box")

    xy = nodes[:, :2]
    edge_index = torch.from_numpy(build_edge_index(xy, sur.graph, sur.knn_k)).to(DEVICE)
    x = torch.from_numpy(sur.scalers.node.transform(nodes)).to(DEVICE)

    values = {**design, "V_in": v_in}
    raw = np.array([[values[n] for n in sur.scalers.scalar_columns]]) # in the order used for training
    scalars = torch.from_numpy(sur.scalers.scalar.transform(raw)).to(DEVICE)

    # batch = None: a single graph, so every node belongs to case 0
    pred = sur.model(x, edge_index, scalars, None)
    y = sur.scalers.target.inverse_transform(pred)
    if sur.scalers.target_normalisation != "none":
        v = torch.full((y.shape[0],), v_in, dtype = y.dtype, device = y.device)
        y = y * freestream_reference(v, sur.scalers.target_columns, sur.scalers.rho, like = y)
    i_pressure = list(sur.scalers.target_columns).index("static_pressure")
    pressure = y[:, i_pressure].cpu().numpy()
    return {**coefficients(nodes, pressure, design, v_in), "n_cells": int(nodes.shape[0])}


def score_csv(sur: Surrogate, path: Path, design: dict, v_in: float) -> dict:
    "Predicted coefficients of one design from its Fluent export"
    nodes, _, _ = read_case(path, columns = ())
    return score_nodes(sur, nodes, design, v_in)


def cfd_coefficients(
        nodes: np.ndarray, pressure: np.ndarray, design: dict, v_in: float, crop: Optional[CropBox] = None,
) -> dict:
    "Coefficients of one design from its CFD pressure, on the same cells as the prediction"
    nodes = np.asarray(nodes, dtype = np.float64)
    pressure = np.asarray(pressure, dtype = np.float64)
    if crop is not None:
        keep = crop.mask(nodes[:, 0], nodes[:, 1])
        nodes, pressure = nodes[keep], pressure[keep]
    return coefficients(nodes, pressure, design, v_in)
