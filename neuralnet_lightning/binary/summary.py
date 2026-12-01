"""Per-region evaluation output of the binary task: `metrics/folds_long.csv` and plots."""

import logging
import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from neuralnet_lightning.binary import plots
from neuralnet_lightning.binary.metrics import compute_metrics, compute_operating_points
from neuralnet_lightning.binning import Region
from neuralnet_lightning.paths import RunPaths

logger = logging.getLogger(__name__)


def summarize(
    name: str,
    region: Optional[Region],
    y_true: np.ndarray,
    fold_scores: Dict[int, np.ndarray],
    infos: Dict[int, Dict[str, Any]],
    operating_points: Dict[str, float],
    paths: RunPaths,
    make_plots: bool = True,
    masks: Optional[Dict[int, np.ndarray]] = None,
    best_fold: Optional[int] = None
) -> pd.DataFrame:
    """
    Writes and returns the long table of one region: one row per (fold, operating point) with
    PD, FA, SP and the threshold at that point, plus the fold's threshold-free figures of merit,
    its validation SP and, when measured, its computational cost. `masks` restricts each fold to a subset
    of the rows (its validation rows, for an out-of-sample evaluation); None uses every row.
    `best_fold` also renders that fold's figures into `plots/best_model/`.
    """
    if masks is not None:
        y_true, fold_scores = _restrict(y_true, fold_scores, masks)

    rows = []
    for fold in sorted(fold_scores):
        fold_true = y_true[fold] if isinstance(y_true, dict) else y_true
        metrics = compute_metrics(fold_true, fold_scores[fold])
        cost = {key: value for key, value in infos.get(fold, {}).get("cost", {}).items() if key in COST_COLUMNS}
        selection = {"val_sp": infos.get(fold, {}).get("best_score")}
        for point in compute_operating_points(fold_true, fold_scores[fold], operating_points):
            rows.append({"name": name,
                         "et_bin": region.et_bin if region else None,
                         "eta_bin": region.eta_bin if region else None,
                         "fold": fold, **point, **metrics, **selection, **cost})
            logger.info(f"   fold {fold} {point['operating_point']:<7} PD={point['pd']:.4f} "
                        f"(target {point['target_pd']:.2f}) -> FA={point['fa']:.4f}, "
                        f"SP={point['sp']:.4f}, threshold={point['threshold']:.4f}")

    long_df = pd.DataFrame(rows)
    os.makedirs(paths.metrics, exist_ok=True)
    long_df.to_csv(paths.folds_long, index=False)
    logger.info(f"📝 Saved long-format fold table ({len(long_df)} rows) to: {paths.folds_long}")

    if make_plots:
        _render(name, region, y_true, fold_scores, infos, operating_points, paths, best_fold)
    return long_df


#: Computational-cost columns copied from `infos[fold]["cost"]` into the long table.
COST_COLUMNS = ("n_params", "inference_us_per_event", "latency_ms")


def _restrict(
    y_true: np.ndarray,
    fold_scores: Dict[int, np.ndarray],
    masks: Dict[int, np.ndarray]
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Each fold's labels and scores over its own masked rows."""
    labels = {fold: y_true[masks[fold]] for fold in fold_scores}
    scores = {fold: fold_scores[fold][masks[fold]] for fold in fold_scores}
    return labels, scores


def _render_fold(
    fold: int,
    y_true: np.ndarray,
    y_score: np.ndarray,
    info: Dict[str, Any],
    operating_points: Dict[str, float],
    paths: RunPaths,
    directory: str,
    suffix: str,
    title: str
) -> None:
    """ROC, PR, confusion matrix, output distribution and loss curve of one fold's model."""
    points = compute_operating_points(y_true, y_score, operating_points)
    # Confusion matrix at the tightest operating point.
    cut = min(points, key=lambda point: point["target_pd"])["threshold"]

    plots.plot_roc_curve(y_true, y_score, os.path.join(directory, f"roc_curve{suffix}.pdf"), points)
    plots.plot_pr_curve(y_true, y_score, os.path.join(directory, f"pr_curve{suffix}.pdf"))
    plots.plot_confusion_matrix(y_true, (y_score >= cut).astype(int),
                                os.path.join(directory, f"confusion_matrix{suffix}.pdf"))
    plots.plot_output_distribution(
        y_true, y_score, os.path.join(directory, f"output_distribution{suffix}.pdf"),
        title=f"Network output — {title}",
        thresholds={point["operating_point"]: point["threshold"] for point in points})

    history_path = paths.resolve(info["history"])
    if os.path.isfile(history_path):
        history = pd.read_csv(history_path)
        plots.plot_loss(history["train_loss"].dropna().tolist(), history["val_loss"].dropna().tolist(),
                        os.path.join(directory, f"loss_curve{suffix}.pdf"))


def _render(
    name: str,
    region: Optional[Region],
    y_true: Union[np.ndarray, Dict[int, np.ndarray]],
    fold_scores: Dict[int, np.ndarray],
    infos: Dict[int, Dict[str, Any]],
    operating_points: Dict[str, float],
    paths: RunPaths,
    best_fold: Optional[int] = None
) -> None:
    """
    The per-fold figures, the fold-overlay ROC of this region and, with `best_fold`, the best
    model's figures in `plots/best_model/` (y_true may differ per fold).
    """
    logger.info(f"🖼️ Rendering plots into {paths.plots}...")
    where = region.label if region else "full phase space"
    for fold in sorted(fold_scores):
        fold_true = y_true[fold] if isinstance(y_true, dict) else y_true
        _render_fold(fold, fold_true, fold_scores[fold], infos[fold], operating_points, paths,
                     paths.plots, f"_fold_{fold}", f"{name} ({where}), fold {fold}")

    if best_fold is not None and best_fold in fold_scores:
        fold_true = y_true[best_fold] if isinstance(y_true, dict) else y_true
        info = infos[best_fold]
        logger.info(f"🏆 Rendering the best model's figures (fold {best_fold}, init {info['init']}) "
                    f"into {paths.best_model_plots}")
        _render_fold(best_fold, fold_true, fold_scores[best_fold], info, operating_points, paths,
                     paths.best_model_plots, "", f"{name} ({where}), best model (fold {best_fold}, init {info['init']})")

    if len(fold_scores) > 1:
        plots.plot_roc_folds(y_true, fold_scores, os.path.join(paths.plots, "roc_folds.pdf"),
                             title=f"ROC Curve — {name} ({where})")

    # Out of sample, the folds' validation rows partition the region.
    if isinstance(y_true, dict) and len(fold_scores) > 1:
        folds = sorted(fold_scores)
        plots.plot_output_distribution(
            np.concatenate([y_true[fold] for fold in folds]), np.concatenate([fold_scores[fold] for fold in folds]),
            os.path.join(paths.plots, "output_distribution_all_folds.pdf"),
            title=f"Network output — {name} ({where}), all folds out of sample")
