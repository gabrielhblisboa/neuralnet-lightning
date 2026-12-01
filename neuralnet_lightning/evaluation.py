"""Selects each fold's best initialisation, scores the region with it and saves the scores."""

import glob
import json
import logging
import os
import shutil
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import polars as pl
import torch

from neuralnet_lightning.paths import RunPaths

logger = logging.getLogger(__name__)

#: Rows per forward pass at inference.
INFERENCE_BATCH = 8192

#: The best (fold, init) of a run, under the run directory.
BEST_MODEL_CKPT, BEST_MODEL_JSON = "best_model.ckpt", "best_model.json"

#: Rows timed for the batched throughput, and calls timed for the single-event latency.
COST_ROWS = 50_000
COST_CALLS = 200


def best_inits(paths: RunPaths, mode: str) -> Dict[int, Dict[str, Any]]:
    """
    Sidecar of each fold's best initialisation by `best_score` (`mode` "max" or "min"), keyed by
    fold. Inits without a score rank last.
    """
    worst = float("-inf") if mode == "max" else float("inf")
    pick = max if mode == "max" else min

    candidates: Dict[int, list] = {}
    for path in sorted(glob.glob(os.path.join(paths.checkpoints, "fold_*_init_*.json"))):
        with open(path) as handle:
            info = json.load(handle)
        candidates.setdefault(int(info["fold"]), []).append(info)
    return {
        fold: pick(infos, key=lambda info: worst if info.get("best_score") is None else info["best_score"])
        for fold, infos in sorted(candidates.items())
    }


def select_best_model(paths: RunPaths, infos: Dict[int, Dict[str, Any]], mode: str) -> Optional[Dict[str, Any]]:
    """
    The best (fold, init) of the region by the monitored validation score (`mode` "max" or
    "min"), the criterion of early stopping and checkpointing. `infos` holds each fold's best
    init, so its best entry is the best over every fold and init. Copies its checkpoint to
    `<run>/best_model.ckpt` and writes `<run>/best_model.json`; returns that record.
    """
    scored = [info for info in infos.values() if info.get("best_score") is not None]
    if not scored:
        logger.warning("⚠️ No (fold, init) has a validation score; no best model selected.")
        return None
    best = (max if mode == "max" else min)(scored, key=lambda info: info["best_score"])

    source = paths.resolve(best["checkpoint"])
    target = os.path.join(paths.root, BEST_MODEL_CKPT)
    shutil.copyfile(source, target)
    record = {key: value for key, value in best.items() if key != "cost"}
    record.update({"checkpoint": paths.rel(target), "source_checkpoint": best["checkpoint"],
                   "candidates": {f"fold_{info['fold']}_init_{info['init']}": info["best_score"]
                                  for info in sorted(scored, key=lambda info: info["fold"])}})
    with open(os.path.join(paths.root, BEST_MODEL_JSON), "w") as handle:
        json.dump(record, handle, indent=2)
    logger.info(f"🏆 Best model: fold {best['fold']}, init {best['init']} "
                f"({best['monitor']}={best['best_score']:.6f}) -> {target}")
    return record


def load_best_model(model_cls: type, paths: RunPaths) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    """
    (model in eval mode on the CPU, fitted preprocessor, best_model.json record) of one run, for
    inference on new data: `model.predict_scores(torch.as_tensor(preprocessor.transform(df)))`.
    """
    import joblib

    record_path = os.path.join(paths.root, BEST_MODEL_JSON)
    if not os.path.exists(record_path):
        raise FileNotFoundError(f"❌ '{record_path}' not found. Run `evaluate` for this region first.")
    with open(record_path) as handle:
        record = json.load(handle)
    model = model_cls.load_from_checkpoint(paths.resolve(record["checkpoint"]), map_location="cpu",
                                           **record.get("fold_kwargs", {}))
    return model.eval(), joblib.load(paths.preprocessor), record


def predict(model: torch.nn.Module, X: np.ndarray, batch_size: int = INFERENCE_BATCH) -> np.ndarray:
    """`model.predict_scores` over X in batches, as a flat float array."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            chunk = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32)
            outputs.append(model.predict_scores(chunk).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)


def measure_cost(model: torch.nn.Module, X: np.ndarray) -> Dict[str, float]:
    """
    Computational cost of `model` on this machine's CPU: trainable parameters, batched
    throughput (microseconds per event, INFERENCE_BATCH rows per call) and single-event latency
    (median milliseconds of one forward pass on one event).
    """
    model = model.to("cpu").eval()
    rows = X[:COST_ROWS]
    with torch.no_grad():
        predict(model, rows[:INFERENCE_BATCH])  # warm-up
        start = time.perf_counter()
        predict(model, rows)
        per_event_us = (time.perf_counter() - start) / max(len(rows), 1) * 1e6

        one = torch.as_tensor(rows[:1], dtype=torch.float32)
        for _ in range(20):
            model.predict_scores(one)
        latencies = []
        for _ in range(COST_CALLS):
            start = time.perf_counter()
            model.predict_scores(one)
            latencies.append((time.perf_counter() - start) * 1e3)

    return {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "inference_us_per_event": float(per_event_us),
        "latency_ms": float(np.median(latencies)),
        "cpu_threads": int(torch.get_num_threads()),
    }


def score_folds(
    model_cls: type,
    X: np.ndarray,
    y: np.ndarray,
    infos: Dict[int, Dict[str, Any]],
    paths: RunPaths,
    extra_columns: Optional[Dict[str, np.ndarray]] = None
) -> Dict[int, np.ndarray]:
    """
    Scores every row of the region with each fold's checkpoint and writes
    `scores/fold_N.parquet` (y_true, y_score, in_sample and `extra_columns`) and the fold's
    computational cost to `scores/fold_N_cost.json`, also stored as `infos[fold]["cost"]`.
    Returns fold -> scores.
    """
    os.makedirs(paths.scores, exist_ok=True)
    scores: Dict[int, np.ndarray] = {}
    for fold, info in sorted(infos.items()):
        checkpoint = paths.resolve(info["checkpoint"])
        if not os.path.exists(checkpoint):
            logger.warning(f"⚠️ Fold {fold}: checkpoint '{checkpoint}' is missing; skipping.")
            continue
        logger.info(f"🧠 Fold {fold}: init {info['init']} ({info['monitor']}={info['best_score']})")

        # fold_kwargs (e.g. pos_weight) are not stored in the checkpoint.
        model = model_cls.load_from_checkpoint(checkpoint, map_location="cpu", **info.get("fold_kwargs", {}))
        y_score = predict(model, X)
        scores[fold] = y_score

        in_sample = np.ones(len(y), dtype=bool)
        in_sample[np.load(paths.resolve(info["val_indices"]))] = False
        pl.DataFrame({"y_true": y, "y_score": y_score, "in_sample": in_sample, **(extra_columns or {})}) \
            .write_parquet(paths.scores_file(fold))
        logger.info(f"💾 Fold {fold}: {int((~in_sample).sum())} of {len(y)} rows out of sample; "
                    f"scores saved to {paths.scores_file(fold)}")

        info["cost"] = measure_cost(model, X)
        with open(cost_file(paths, fold), "w") as handle:
            json.dump(info["cost"], handle, indent=2)
        logger.info(f"⏱️ Fold {fold}: {info['cost']['n_params']} parameters, "
                    f"{info['cost']['inference_us_per_event']:.3f} µs/event batched, "
                    f"{info['cost']['latency_ms']:.3f} ms single-event latency")
    return scores


def cost_file(paths: RunPaths, fold: int) -> str:
    """Where a fold's computational cost is stored, next to its scores."""
    return os.path.join(paths.scores, f"fold_{fold}_cost.json")


def validation_masks(infos: Dict[int, Dict[str, Any]], paths: RunPaths, n_rows: int) -> Dict[int, np.ndarray]:
    """Fold -> boolean mask of the rows that fold was validated on (not trained on)."""
    masks = {}
    for fold, info in infos.items():
        mask = np.zeros(n_rows, dtype=bool)
        mask[np.load(paths.resolve(info["val_indices"]))] = True
        masks[fold] = mask
    return masks


def load_scores(infos: Dict[int, Dict[str, Any]], paths: RunPaths) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """(y_true, fold -> y_score) read from an earlier evaluation's score files."""
    y_true: Optional[np.ndarray] = None
    scores: Dict[int, np.ndarray] = {}
    for fold in sorted(infos):
        path = paths.scores_file(fold)
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ --reuse-scores was given but '{path}' does not exist.")
        frame = pl.read_parquet(path, columns=["y_true", "y_score"])
        y_true = frame["y_true"].to_numpy()
        scores[fold] = frame["y_score"].to_numpy()
        if os.path.exists(cost_file(paths, fold)):
            with open(cost_file(paths, fold)) as handle:
                infos[fold]["cost"] = json.load(handle)
        logger.info(f"📂 Reusing cached scores for fold {fold}: {path}")
    return y_true, scores
