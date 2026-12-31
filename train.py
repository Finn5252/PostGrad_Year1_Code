# libraries

from __future__ import annotations

import csv
import json
import math
import os
import random
import time

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from data import CropBox, DataConfig, ScalerBundle, build_splits
from evaluate import relative_errors
from losses import (ADDITIONAL_LOSSES, PHYSICS_LOSSES, REG_MODES, WEIGHTING_MODES, CoVWeighting, FixedWeighting,
                    build_losses, laplacian_penalty)
from metrics import MeanAccumulator, RelativeErrorConfig
from model import GCNSurrogate, GCNSurrogateConfig, count_parameters
from settings import H5_PATH, OUT_DIR, RHO

# settings

CROP = (-0.2, 1.50, 0.80, 1.4) # xmin, xmax, ymin, ymax
GRAPH = "knn" # "knn" or "delaunay", which also links the cells along the foil surface
KNN_K = 4 # k nearest neighbours for gcn, "knn" only
CACHE_DIR = "cache" # graphs, surface panels and derivative stencils

TARGET_NORMALISATION = "freestream" # "none" or "freestream" (Cp and V / V_in, then min-max)

# fields the model predicts. ("static_pressure", "x_velocity", "y_velocity") trains on the velocity components
TARGETS = ("static_pressure", "velocity_magnitude")

RESUME = False # True continues the run in OUT_DIR from its last epoch. Raise EPOCHS to train a finished run further
RESUME_LR = 1e-5 # cosine only: learning rate of the added epochs. LR_MIN keeps it constant, higher restarts the decay from there

EPOCHS = 1000 # total, including the epochs of a run being resumed
BATCH_SIZE = 1 # cases per optimiser step
LR = 1e-3 # initial learning rate
LR_SCHEDULE = "cosine" # "cosine" or "step"
LR_MIN = 1e-5 # learning rate reached at the final epoch (cosine only)
PATIENCE = 200 # how many epochs validation loss must see no improvement for before early stopping
SEED = 0 # for replicability

HIDDEN = 256 # neurons per layer
SHARED_BLOCKS = 4 # shared GCN/FC blocks
GCN_BLOCKS = 3 # residual GCN blocks after the shared ones
CONV = "gatv2" # "gcn", "gat" or "gatv2"
HEADS = 4 # attention heads
SHARE_WEIGHTS = True # gatv2 only: one weight matrix for both ends of an edge, about as many parameters as the gcn

# smoothness regularization
REG_K = None # neighbours in the gaussian graph for the smoothing loss, None = no graph
REG_LAMBDA = 0 # weight of the smoothing loss, 0 = not trained on
REG_MODE = "error" # "error" penalises roughness of prediction - target, "prediction" of the prediction itself

# additional losses
LOSSES = () # any of "drag", "cp", "continuity", "momentum", e.g. ("continuity", "momentum") for the PINN. () = none
LOSS_WEIGHTING = "fixed" # "fixed" or "cov"
FIELD_LOSS_REF = 4.7e-6 # typical field loss size
LOSS_REF = {"drag": 2e-4, "cp": 4.0e-5, "continuity": 0.6, "momentum": 0.6} # typical size of each loss, at that field loss
# weight of each loss against the field loss ("fixed"), and in the loss used to pick the best epoch (both modes).
# 0 with "fixed" = logged but not trained on
LOSS_LAMBDA = {"drag": 1.0, "cp": 1.0, "continuity": 0.1, "momentum": 0.1}
COV_WINDOW = None # optimiser steps averaged into each CoV observation; None = one epoch
COV_WARMUP = None # optimiser steps at equal weights before CoV takes over; None = two windows

ZERO_HANDLING = "mask" # "mask" or "floor": how near-zero targets are treated in the relative errors
ZERO_THRESHOLD = 1e-3 # as a fraction of the field RMS

LOG_TEST_EACH_EPOCH = False 

SMOKE = False # smoke test


# configuration

@dataclass
class TrainConfig:
    out_dir: str = OUT_DIR
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    lr: float = LR
    betas: tuple[float, float] = (0.9, 0.999)  # Adam momentum and scaling decay
    weight_decay: float = 0.0 # L2 penalty on the weights, off
    lr_decay_rate: float = 0.9 # step schedule only: the learning rate is multiplied by this
    lr_decay_every_epochs: int = 200 # step schedule only: epochs between decays
    lr_schedule: str = LR_SCHEDULE
    lr_min: float = LR_MIN
    resume: bool = RESUME
    resume_lr: float = RESUME_LR
    early_stopping_patience: int = PATIENCE
    early_stopping_min_delta: float = 0.0 # smallest drop in validation loss that counts as an improvement

    reg_lambda: float = REG_LAMBDA
    reg_mode: str = REG_MODE

    losses: tuple[str, ...] = LOSSES
    loss_weighting: str = LOSS_WEIGHTING
    field_loss_ref: float = FIELD_LOSS_REF
    loss_ref: dict = field(default_factory = lambda: dict(LOSS_REF))
    loss_lambda: dict = field(default_factory = lambda: dict(LOSS_LAMBDA))
    cov_window: Optional[int] = COV_WINDOW
    cov_warmup: Optional[int] = COV_WARMUP

    seed: int = SEED
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_test_each_epoch: bool = LOG_TEST_EACH_EPOCH

    relative_error: RelativeErrorConfig = field(
        default_factory = lambda: RelativeErrorConfig(
            mode = ZERO_HANDLING, threshold = ZERO_THRESHOLD
        )
    )

    def __post_init__(self) -> None:
        if self.reg_lambda < 0:
            raise ValueError("reg_lambda must be >= 0")
        if self.reg_mode not in REG_MODES:
            raise ValueError(f"reg_mode must be one of {REG_MODES}, got {self.reg_mode!r}")
        if self.lr_schedule not in ("cosine", "step"):
            raise ValueError(f"lr_schedule must be 'cosine' or 'step', got {self.lr_schedule!r}")
        self.losses = tuple(self.losses)
        unknown = [n for n in self.losses if n not in ADDITIONAL_LOSSES]
        if unknown or len(set(self.losses)) != len(self.losses):
            raise ValueError(f"losses must be different names out of {ADDITIONAL_LOSSES}, got {self.losses}")
        if self.loss_weighting not in WEIGHTING_MODES:
            raise ValueError(f"loss_weighting must be one of {WEIGHTING_MODES}, got {self.loss_weighting!r}")
        if any(self.loss_lambda[n] < 0 for n in self.losses):
            raise ValueError("loss_lambda must be >= 0")
        if self.field_loss_ref <= 0 or any(self.loss_ref[n] <= 0 for n in self.losses):
            raise ValueError("field_loss_ref and loss_ref must be > 0")
        if self.cov_window is not None and self.cov_window < 1:
            raise ValueError("cov_window must be >= 1, or None for one epoch")
        if self.cov_warmup is not None and self.cov_warmup < 0:
            raise ValueError("cov_warmup must be >= 0, or None for two windows")

def set_seed(seed: int) -> None:
    "Four separate generators, because each library keeps its own"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Epoch helpers

def _forward(model: GCNSurrogate, batch, device: str):
    # the whole batch is returned on the device, since the losses need more of it than the prediction
    batch = batch.to(device)
    pred = model(batch.x, batch.edge_index, batch.scalars, batch.batch)
    return pred, batch

def _losses(pred, batch, reg_lambda: float, reg_mode: str, losses: dict, weights):
    "Data term, smoothness term and a list of the additional terms"
    data_loss = 0.5 * nn.functional.mse_loss(pred, batch.y)
    reg = None
    if "reg_edge_index" in batch:
        args = (pred, batch.y, batch.reg_edge_index, batch.reg_edge_weight, reg_mode)
        if reg_lambda > 0:
            reg = laplacian_penalty(*args)
        else:
            # lambda = 0: the term is still measured
            with torch.no_grad():
                reg = laplacian_penalty(*args)
    extra = []
    for loss, w in zip(losses.values(), weights[1:]):
        # as for reg, a weight of 0 means measured only
        with torch.set_grad_enabled(torch.is_grad_enabled() and w > 0):
            extra.append(loss(pred, batch))
    return data_loss, reg, extra

def _combine(data_loss, reg, extra, reg_lambda: float, weights):
    "w_field * data + reg_lambda * reg + the sum of w * loss over the additional losses"
    total = weights[0] * data_loss
    if reg is not None and reg_lambda > 0:
        total = total + reg_lambda * reg
    for w, value in zip(weights[1:], extra):
        if w > 0:
            total = total + w * value
    return total

def run_epoch(model, loader, device, reg_lambda: float, reg_mode: str, losses: dict, weighting, optimizer = None) -> dict:
    "One complete pass over a dataset, returning the case-averaged total, data, smoothness and additional terms."
    training = optimizer is not None
    model.train(training)
    w_names = ["w_field"] + [f"w_{name}" for name in losses]
    acc = {name: MeanAccumulator() for name in ["loss", "data", "reg", *losses, *w_names]}
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            pred, batch = _forward(model, batch, device)
            w = weighting.weights() if training else weighting.reference
            data_loss, reg, extra = _losses(pred, batch, reg_lambda, reg_mode, losses, w)
            # the logged loss always uses the reference weights, so epochs stay comparable while the cov weights move
            loss = _combine(data_loss, reg, extra, reg_lambda, weighting.reference)
            if training:
                # clear the previous gradients, adjust weights
                optimizer.zero_grad(set_to_none = True)
                _combine(data_loss, reg, extra, reg_lambda, w).backward()
                optimizer.step()
                weighting.observe([data_loss.item(), *(value.item() for value in extra)])
                for name, value in zip(w_names, w):
                    acc[name].update(value)
            n_graphs = int(batch.num_graphs)
            # .item() keeps the number only, not the graph of operations behind it
            acc["loss"].update(loss.item(), n = n_graphs)
            acc["data"].update(data_loss.item(), n = n_graphs)
            if reg is not None:
                acc["reg"].update(reg.item(), n = n_graphs)
            for name, value in zip(losses, extra):
                acc[name].update(value.item(), n = n_graphs)
    # a term that is switched off was never updated, and comes out as nan
    return {name: a.mean for name, a in acc.items() if training or name not in w_names}

@torch.no_grad()
def cfd_residuals(loader, losses: dict, device: str) -> dict:
    "The physics losses of the CFD fields themselves: the discretisation error, below which a model cannot be judged"
    acc = {name: MeanAccumulator() for name in losses if name in PHYSICS_LOSSES}
    if acc:
        for batch in loader:
            batch = batch.to(device)
            for name in acc:
                acc[name].update(losses[name](batch.y, batch).item(), n = int(batch.num_graphs))
    return {name: a.mean for name, a in acc.items()}

# learning rate and resuming

def lr_at(epoch: int, cfg: TrainConfig, segments: list) -> float:
    "Learning rate of an epoch. segments holds (first epoch, last epoch, starting rate) of each cosine decay"
    if cfg.lr_schedule == "step":
        return cfg.lr * cfg.lr_decay_rate ** ((epoch - 1) // cfg.lr_decay_every_epochs)
    first, last, start = next(s for s in segments if epoch <= s[1])
    progress = (epoch - first) / (last - first + 1)
    return cfg.lr_min + 0.5 * (start - cfg.lr_min) * (1 + math.cos(math.pi * progress))

def rng_state() -> dict:
    "The state of the four generators in set_seed, so a resumed run shuffles as an uninterrupted one would"
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }

def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if len(state["cuda"]) == torch.cuda.device_count(): # resumed on a machine with other GPUs
        torch.cuda.set_rng_state_all(state["cuda"])

def save_checkpoint(state: dict, path: Path) -> None:
    "Written beside the old file and swapped in, so a crash while saving leaves the old one intact"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

# settings that may change when a run is resumed. Anything else would make it a different run
RESUME_MAY_CHANGE = {"h5_path", "cache_dir", "out_dir", "epochs", "resume", "resume_lr", "early_stopping_patience",
                     "early_stopping_min_delta", "device", "log_test_each_epoch", "relative_error"}

def check_resume(saved: dict, now: dict) -> None:
    changed = [
        f"{part}.{key}: {saved[part].get(key)!r} -> {now[part].get(key)!r}"
        for part in now for key in now[part]
        if key not in RESUME_MAY_CHANGE and saved[part].get(key) != now[part].get(key)
    ]
    if changed:
        raise ValueError("cannot resume, these settings differ from the saved run:\n  " + "\n  ".join(changed))

# training

def train(
        data_cfg: DataConfig,
        model_cfg: GCNSurrogateConfig,
        train_cfg: TrainConfig
) -> dict:
    out = Path(train_cfg.out_dir)
    out.mkdir(parents = True, exist_ok = True)
    set_seed(train_cfg.seed)
    device = train_cfg.device
    lam, mode = train_cfg.reg_lambda, train_cfg.reg_mode

    if lam > 0 and data_cfg.reg_k is None:
        raise ValueError("reg_lambda > 0 needs a regularization graph: set reg_k in DataConfig")

    history_path = out / "history.csv"
    ckpt_path = out / "best.pt" # the best epoch, for evaluation
    last_path = out / "last.pt" # the last epoch with everything needed to continue
    run_cfg = {
        "data": _jsonable(asdict(data_cfg)),
        "model": _jsonable(asdict(model_cfg)),
        "train": _jsonable(asdict(train_cfg)),
    }
    last = None
    if train_cfg.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"RESUME = True but there is no {last_path}")
        # on the cpu, since the generator states have to stay there
        last = torch.load(last_path, map_location = "cpu", weights_only = False)
        check_resume(last["config"], run_cfg)
        if last["epoch"] >= train_cfg.epochs:
            raise ValueError(f"the run already has {last['epoch']} epochs, set EPOCHS higher to continue it")
    elif ckpt_path.exists() or last_path.exists():
        raise FileExistsError(f"{out} already holds a trained model. Set RESUME = True to continue it, "
                              f"or change OUT_DIR in settings.py for a new run")

    train_ds, val_ds, test_ds, scalers, store = build_splits(data_cfg)
    scalers_path = out / "scalers.json"
    if last is not None and not same_scalers(ScalerBundle.load(scalers_path), scalers):
        raise ValueError(f"cannot resume, the data in {data_cfg.h5_path} gives other scalers than {scalers_path}")
    scalers.save(scalers_path)

    # shuffle on training only
    train_loader = DataLoader(train_ds, batch_size = train_cfg.batch_size, shuffle = True)
    val_loader = DataLoader(val_ds, batch_size = train_cfg.batch_size)
    test_loader = DataLoader(test_ds, batch_size = train_cfg.batch_size)
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}

    losses, panel_cache, stencil_cache = build_losses(train_cfg.losses, data_cfg, store, scalers)
    for ds in (train_ds, val_ds, test_ds):
        ds.panel_cache, ds.stencil_cache = panel_cache, stencil_cache
    # each loss over its reference, all times field_loss_ref so the field term keeps its usual scale
    scales = [1.0] + [train_cfg.field_loss_ref / train_cfg.loss_ref[name] for name in losses]
    lambdas = [1.0] + [train_cfg.loss_lambda[name] for name in losses]
    reference = [a * b for a, b in zip(lambdas, scales)]
    if not losses or train_cfg.loss_weighting == "fixed":
        weighting = FixedWeighting(reference)
    else:
        window = train_cfg.cov_window or len(train_loader)
        warmup = 2 * window if train_cfg.cov_warmup is None else train_cfg.cov_warmup
        weighting = CoVWeighting(reference, scales, window, warmup)

    model = GCNSurrogate(model_cfg).to(device)
    print(f"[train] {count_parameters(model):,} trainable parameters on {device}, {data_cfg.graph} graph")
    if data_cfg.reg_k is not None:
        print(f"[train] smoothness regularization: lambda={lam}, mode={mode!r}, reg_k={data_cfg.reg_k}")
    if losses:
        print(f"[train] additional losses: {', '.join(losses)}, weighting: {weighting.summary()}")
    floor = cfd_residuals(val_loader, losses, device)
    for name, value in floor.items():
        print(f"[train] {name} loss of the CFD itself (val): {value:.3e} -- the discretisation error, "
              f"below which a lower loss no longer means a better model")

    def terms(res: dict, digits: int = 3) -> str:
        "The loss terms that are switched on, for the log lines"
        shown = ["data"] + (["reg"] if data_cfg.reg_k is not None else []) + list(losses)
        return " ".join(f"{name}={res[name]:.{digits}e}" for name in shown)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = train_cfg.lr,
        betas = train_cfg.betas,
        weight_decay = train_cfg.weight_decay,
    )

    first_epoch = 1
    segments = [(1, train_cfg.epochs, train_cfg.lr)] # cosine decays, one more each time the run is extended
    best_val = float("inf")
    best_epoch = -1
    epochs_since_improvement = 0
    wall_time = 0.0 # of the earlier parts of a resumed run
    history = []

    if last is not None:
        model.load_state_dict(last["model_state"])
        optimizer.load_state_dict(last["optimizer_state"])
        weighting.load_state_dict(last["weighting_state"])
        first_epoch = last["epoch"] + 1
        segments = last["lr_segments"]
        best_val, best_epoch = last["best_val"], last["best_epoch"]
        epochs_since_improvement = last["epochs_since_improvement"]
        wall_time = last["wall_time_s"]
        # a planned decay is always finished as it was, the added epochs get a decay of their own
        extended = train_cfg.epochs > segments[-1][1]
        if extended:
            segments = segments + [(segments[-1][1] + 1, train_cfg.epochs, train_cfg.resume_lr)]
        # otherwise a run that stopped early would stop again after one epoch
        if extended or epochs_since_improvement >= train_cfg.early_stopping_patience:
            epochs_since_improvement = 0
        with history_path.open(newline = "") as fh:
            # an epoch logged after the last checkpoint is run again
            history = [row for row in csv.DictReader(fh) if int(row["epoch"]) < first_epoch]
        set_rng_state(last["rng"])
        print(f"[train] resuming at epoch {first_epoch} of {train_cfg.epochs}, "
              f"lr={lr_at(first_epoch, train_cfg, segments):.2e}, best_val={best_val:.6e}@{best_epoch}")

    # Every setting written out before training starts
    (out / "config.json").write_text(
        json.dumps(
            {
                **run_cfg,
                "weighting": weighting.summary(),
                "cfd_residuals": floor,
                "lr_segments": segments,
                "n_parameters": count_parameters(model),
            },
            indent = 2,
        )
    )

    t0 = time.time()

    parts = ["loss", "data", "reg", *losses]
    fieldnames = (
        ["epoch", "lr"]
        + [f"{split}_{part}" for split in loaders for part in parts]
        + ["w_field"] + [f"w_{name}" for name in losses]
    )
    # stands in for the test results when the test split is not run every epoch
    nan_row = {part: float("nan") for part in parts}

    with history_path.open("w", newline = "") as fh:
        writer = csv.DictWriter(fh, fieldnames = fieldnames)
        writer.writeheader()
        writer.writerows(history)

        for epoch in range(first_epoch, train_cfg.epochs + 1):
            lr_now = lr_at(epoch, train_cfg, segments)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            tr = run_epoch(model, train_loader, device, lam, mode, losses, weighting, optimizer)
            va = run_epoch(model, val_loader, device, lam, mode, losses, weighting)
            te = (
                run_epoch(model, test_loader, device, lam, mode, losses, weighting)
                if train_cfg.log_test_each_epoch
                else nan_row
            )

            row = {"epoch": epoch, "lr": lr_now}
            for name in ["w_field"] + [f"w_{name}" for name in losses]:
                row[name] = tr.pop(name)
            for split, res in (("train", tr), ("val", va), ("test", te)):
                for part, value in res.items():
                    row[f"{split}_{part}"] = value
            writer.writerow(row)
            # flushed every epoch, therefore a crash still leaves a usable history
            fh.flush()

            # Selection and checkpointing based on validation loss only
            val_loss = va["loss"]
            if val_loss < best_val - train_cfg.early_stopping_min_delta:
                best_val, best_epoch = val_loss, epoch
                epochs_since_improvement = 0
                # config travels with the weights
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "model_config": asdict(model_cfg),
                        "val_loss": val_loss,
                        "reg_lambda": lam,
                        "reg_mode": mode,
                    },
                    ckpt_path,
                )
            else:
                epochs_since_improvement += 1

            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "weighting_state": weighting.state_dict(),
                    "lr_segments": segments,
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "epochs_since_improvement": epochs_since_improvement,
                    "wall_time_s": wall_time + time.time() - t0,
                    "rng": rng_state(),
                    "config": run_cfg,
                },
                last_path,
            )

            if epoch == 1 or epoch % 10 == 0 or epoch == train_cfg.epochs:
                w_text = "w=(" + ", ".join(f"{row[k]:.3g}" for k in row if k.startswith("w_")) + ") " if losses else ""
                print(
                    f"[{epoch:>4}/{train_cfg.epochs}] lr={lr_now:.2e} "
                    f"train={tr['loss']:.6e} val={va['loss']:.6e} "
                    f"(val {terms(va)}) {w_text}"
                    f"best_val={best_val:.6e}@{best_epoch}"
                )

            if epochs_since_improvement >= train_cfg.early_stopping_patience:
                print(
                    f"[train] early stopping at epoch {epoch}: no validation improvement "
                    f"for {train_cfg.early_stopping_patience} epochs"
                )
                break

    # the best checkpoint is reloaded for a single, final evaluation
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location = device)["model_state"])
    model.eval()

    results = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "wall_time_s": wall_time + time.time() - t0,
        "n_parameters": count_parameters(model),
        "reg": {"lambda": lam, "mode": mode, "k": data_cfg.reg_k},
        "losses": list(losses),
        "weighting": weighting.summary(),
        "cfd_residuals": floor,
        "n_cases": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "loss": {
            split: run_epoch(model, loader, device, lam, mode, losses, weighting)
            for split, loader in loaders.items()
        },
        "relative_errors": {
            split: relative_errors(model, loader, scalers, train_cfg.relative_error, device)
            for split, loader in loaders.items()
        },
    }
    (out / "results.json").write_text(json.dumps(results, indent = 2))

    print(f"\n[train] best epoch {best_epoch} (val loss {best_val:.6e})")
    t = results["loss"]["test"]
    print(f"[train] final test (evaluated once): loss={t['loss']:.6e} {terms(t, digits = 6)}")
    for split in loaders:
        print(f"[train] relative errors ({split}):")
        for name, r in results["relative_errors"][split].items():
            print(
                f"    {name:<20} L1={r['L1']:.4f}  L2={r['L2']:.4f}  "
                f"excluded={r['excluded_fraction']:.3%}  ({r['handling']})"
            )
    store.close()
    return results

def same_scalers(a: ScalerBundle, b: ScalerBundle) -> bool:
    return all(
        np.allclose(getattr(getattr(a, part), end), getattr(getattr(b, part), end), rtol = 1e-6)
        for part in ("node", "target", "scalar") for end in ("data_min", "data_max")
    )

def _jsonable(obj):
    "Tuples become lists, recursively (JSON has no tuple type)"
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj

def configs() -> tuple[DataConfig, GCNSurrogateConfig, TrainConfig]:
    "The settings above as config objects"
    data_cfg = DataConfig(
        h5_path = H5_PATH,
        target_columns = TARGETS,
        # the momentum loss needs the CFD's turbulent viscosity in every batch
        extra_columns = ("turbulent_viscosity",) if "momentum" in LOSSES else (),
        # *CROP unpacks the four values into four separate arguments
        crop = CropBox(*CROP) if CROP else None,
        graph = GRAPH,
        knn_k = KNN_K,
        reg_k = REG_K,
        cache_dir = CACHE_DIR,
        target_normalisation = TARGET_NORMALISATION,
        rho = RHO,
        split_seed = SEED,
    )
    model_cfg = GCNSurrogateConfig(
        hidden = HIDDEN,
        n_shared_blocks = SHARED_BLOCKS,
        n_gcn_blocks = GCN_BLOCKS,
        n_scalar_features = len(data_cfg.scalar_columns),
        n_node_features = len(data_cfg.node_columns),
        n_outputs = len(data_cfg.target_columns),
        conv = CONV,
        heads = HEADS,
        share_weights = SHARE_WEIGHTS,
    )
    train_cfg = TrainConfig(
        # a patience this large never triggers, so a smoke test runs all its epochs
        early_stopping_patience = 10**9 if SMOKE else PATIENCE,
    )
    return data_cfg, model_cfg, train_cfg

def main() -> dict:
    return train(*configs())


if __name__ == "__main__":
    main()
