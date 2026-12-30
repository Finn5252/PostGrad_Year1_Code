# libraries

from __future__ import annotations

import json

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from data import build_splits, targets_to_physical
from evaluate import DEVICE, load_run
from geometry import CHORD, first_cells
from settings import MU, RHO, RUN_DIR

# settings

SPLIT = "test" # "train", "val" or "test"

KAPPA, B = 0.41, 5.0 # constants of the law of the wall


def pressure_forces(wall: tuple, pressure: np.ndarray) -> tuple[float, float]:
    """Lift and pressure drag: the pressure in each first cell times the length and normal of its own wall face,
    as Fluent does. Within 0.5 % of Fluent's drag on dp 2941 and dp 2762"""
    cell, _, normal, face, _ = wall
    # pressure pushes against the outward normal, hence the minus sign
    force = -(pressure[cell][:, None] * normal * face[:, None]).sum(axis = 0)
    return float(force[1]), float(force[0])


def wall_shear(speed: np.ndarray, y: np.ndarray) -> np.ndarray:
    "Wall shear stress in Pa from the speed at distance y, with Spalding's law (viscous sublayer to log layer)"
    speed = np.maximum(speed, 1e-9)
    re = RHO * speed * y / MU # u+ times y+
    u = np.minimum(np.sqrt(re), 15.0) # u+, the start of the Newton iterations
    for _ in range(50):
        ku = KAPPA * u
        s = np.exp(-KAPPA * B) * (np.exp(ku) - 1 - ku - ku**2 / 2 - ku**3 / 6)
        ds = np.exp(-KAPPA * B) * KAPPA * (np.exp(ku) - 1 - ku - ku**2 / 2)
        u = u - (u * (u + s) - re) / (2 * u + s + u * ds)
    return RHO * (speed / u)**2


def friction_drag(wall: tuple, fields: np.ndarray, names: list[str]) -> float:
    "Drag from the wall shear, from the velocity in the first cells"
    cell, y, normal, face, _ = wall
    tangent = np.stack([normal[:, 1], -normal[:, 0]], axis = 1)
    tangent *= np.where(tangent[:, :1] < 0, -1.0, 1.0) # pointing downstream
    if "x_velocity" in names:
        velocity = fields[cell][:, [names.index("x_velocity"), names.index("y_velocity")]]
        along = (velocity * tangent).sum(axis = 1) # negative where the flow is reversed
    else:
        # |V| has no direction, so the flow is taken as downstream everywhere
        along = fields[cell, names.index("velocity_magnitude")]
    shear = np.sign(along) * wall_shear(np.abs(along), y)
    return float((shear * tangent[:, 0] * face).sum())


def force_coefficient(force: float, v_in: float) -> float:
    "Lift or drag over the dynamic pressure times the chord"
    return force / (0.5 * RHO * v_in**2 * CHORD)


@torch.no_grad()
def main() -> None:
    model, data_cfg = load_run(tag = "forces")
    train_ds, val_ds, test_ds, scalers, store = build_splits(data_cfg, verbose = False)
    dataset = {"train": train_ds, "val": val_ds, "test": test_ds}[SPLIT]
    loader = DataLoader(dataset, batch_size = 1)

    names = list(scalers.scalar_columns)
    i_m, i_p, i_t = names.index("m"), names.index("p"), names.index("t")
    i_aoa, i_v = names.index("AoA"), names.index("V_in")
    fields = list(scalers.target_columns)
    i_pressure = fields.index("static_pressure")

    node_columns = [list(scalers.node_columns).index(n) for n in ("x", "y", "cell_volume")]

    rows = []
    for batch in loader:
        batch = batch.to(DEVICE)
        pred = model(batch.x, batch.edge_index, batch.scalars, batch.batch)

        # everything back to physical units
        y_pred = targets_to_physical(pred, batch, scalers).cpu().numpy().astype(np.float64)
        y_true = targets_to_physical(batch.y, batch, scalers).cpu().numpy().astype(np.float64)
        s = scalers.scalar.inverse_transform(batch.scalars.cpu().numpy())[0]
        v_in = float(s[i_v])

        design = [float(s[i]) for i in (i_m, i_p, i_t, i_aoa)]
        # the raw cells, since the spacing at the wall is too small for the scaled coordinates
        nodes = store.cropped_case(int(batch.case_id[0].item()))[0][:, node_columns]
        wall = first_cells(nodes, design)
        lift_p, drag_p = pressure_forces(wall, y_pred[:, i_pressure])
        lift_t, drag_t = pressure_forces(wall, y_true[:, i_pressure])
        fric_p, fric_t = friction_drag(wall, y_pred, fields), friction_drag(wall, y_true, fields)

        rows.append({
            "dp_id": int(batch.dp_id[0].item()),
            "V_in": v_in,
            "Cl_cfd": force_coefficient(lift_t, v_in),
            "Cl_pred": force_coefficient(lift_p, v_in),
            "Cdp_cfd": force_coefficient(drag_t, v_in),
            "Cdp_pred": force_coefficient(drag_p, v_in),
            "Cdf_cfd": force_coefficient(fric_t, v_in),
            "Cdf_pred": force_coefficient(fric_p, v_in),
            "Cd_cfd": force_coefficient(drag_t + fric_t, v_in),
            "Cd_pred": force_coefficient(drag_p + fric_p, v_in),
            "wall_covered": wall[-1],
        })

    covered = np.array([r["wall_covered"] for r in rows])

    def summary(name, label):
        true = np.array([r[f"{name}_cfd"] for r in rows])
        pred = np.array([r[f"{name}_pred"] for r in rows])
        err = pred - true
        rel = 100.0 * np.abs(err) / np.maximum(np.abs(true), 1e-12) # np.maximum guards a CFD value of 0
        print(f"  {label}")
        print(f"    CFD range        {true.min():>9.4f} to {true.max():>9.4f}")
        print(f"    mean |error|     {np.abs(err).mean():>9.4f}  "
              f"({rel.mean():.2f}% of the CFD value)")
        print(f"    worst case       {np.abs(err).max():>9.4f}  "
              f"(dp {rows[int(np.abs(err).argmax())]['dp_id']})")
        print(f"    bias             {err.mean():>+9.4f}")

    print(f"Integrated forces, {SPLIT} split ({len(rows)} cases)")
    print(f"  foil surface covered by first cells: {covered.min():.1%} to {covered.max():.1%}")
    summary("Cl", "lift coefficient Cl")
    summary("Cdp", "pressure drag coefficient Cdp")
    summary("Cdf", f"friction drag coefficient Cdf (viscosity {MU:g} Pa s)")
    summary("Cd", "total drag coefficient Cd")
    out = RUN_DIR / f"forces_{SPLIT}.json"
    out.write_text(json.dumps(rows, indent = 2))
    print(f"[forces] per-case values -> {out.name}")
    store.close()


if __name__ == "__main__":
    main()
