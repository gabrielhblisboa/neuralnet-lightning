"""
FastCalo inputs: the 100 norm1 rings followed by six shower shapes z-scored with statistics
learned in `fit` (PreprocessFastCalo), or the rings alone (PreprocessFastCaloRings).
"""

import logging
from typing import Any, Dict, List

import numpy as np
import polars as pl

from neuralnet_lightning.data.schema import ET, N_RINGS, ring_name
from neuralnet_lightning.preprocess.base import BasePreprocessor

logger = logging.getLogger(__name__)

#: Source columns of the FastCalo (L2) cluster the shower shapes are built from.
L2_COLUMNS: List[str] = [
    "trig_L2_calo_e237",
    "trig_L2_calo_e277",
    "trig_L2_calo_emaxs1",
    "trig_L2_calo_e2tsts1",
    "trig_L2_calo_ehad1",
    "trig_L2_calo_fracs1",
    "trig_L2_calo_weta2",
    "trig_L2_calo_wstot",
]

#: Shower shapes, in feature order.
SHOWER_SHAPES: List[str] = ["reta", "eratio", "rhad1", "fracs1", "weta2", "wstot"]

#: Values the L2 shower-shape columns use for "not computed".
SENTINELS: List[float] = [-999.0, -9999.0]

#: Standardised shower shapes are clipped to this many standard deviations.
CLIP_SIGMA = 10.0


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """num / den, null where den is zero."""
    return pl.when(den != 0).then(num / den).otherwise(None)


def shower_shape_exprs() -> List[pl.Expr]:
    """
    The shower shapes from the L2 columns; null where a source column carries a sentinel
    (-999 or -9999) or a ratio is undefined.
    """
    col = {name: pl.col(name).cast(pl.Float64) for name in L2_COLUMNS}
    # Exact match: ehad1 can be legitimately below -999.
    valid = {name: pl.when(~expr.is_in(SENTINELS)).then(expr).otherwise(None) for name, expr in col.items()}
    emaxs1, e2tsts1 = valid["trig_L2_calo_emaxs1"], valid["trig_L2_calo_e2tsts1"]
    return [
        _ratio(valid["trig_L2_calo_e237"], valid["trig_L2_calo_e277"]).alias("reta"),
        _ratio(emaxs1 - e2tsts1, emaxs1 + e2tsts1).alias("eratio"),
        _ratio(valid["trig_L2_calo_ehad1"], pl.col(ET).cast(pl.Float64)).alias("rhad1"),
        valid["trig_L2_calo_fracs1"].alias("fracs1"),
        valid["trig_L2_calo_weta2"].alias("weta2"),
        valid["trig_L2_calo_wstot"].alias("wstot"),
    ]


class PreprocessFastCalo(BasePreprocessor):
    """(N, 100 + 6): norm1 rings, then the z-scored shower shapes (missing values at the mean)."""

    ring_columns: List[str] = [ring_name(i) for i in range(N_RINGS)]

    def __init__(self) -> None:
        self.mean_: np.ndarray = np.zeros(len(SHOWER_SHAPES))
        self.std_: np.ndarray = np.ones(len(SHOWER_SHAPES))

    def required_columns(self) -> List[str]:
        """The rings, Et (for rhad1) and the L2 shower-shape columns."""
        return [*self.ring_columns, ET, *L2_COLUMNS]

    def shower_shapes(self, df: pl.DataFrame) -> np.ndarray:
        """Unstandardised (N, 6) shower shapes; NaN where undefined."""
        frame = df.select(shower_shape_exprs()).fill_nan(None)
        return frame.to_numpy().astype(np.float64)

    def fit(self, df: pl.DataFrame) -> "PreprocessFastCalo":
        """Mean and standard deviation of each shower shape, ignoring undefined values."""
        shapes = self.shower_shapes(df)
        self.mean_ = np.nan_to_num(np.nanmean(shapes, axis=0), nan=0.0)
        std = np.nan_to_num(np.nanstd(shapes, axis=0), nan=1.0)
        self.std_ = np.where(std > 0, std, 1.0)
        missing = np.isnan(shapes).sum(axis=0)
        logger.info("📐 Shower shapes (mean, std, undefined): " + ", ".join(
            f"{name}=({m:.4g}, {s:.4g}, {n})" for name, m, s, n in zip(SHOWER_SHAPES, self.mean_, self.std_, missing)))
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        """norm1 rings and standardised shower shapes, side by side."""
        rings = self.normalize(self.extract(df, self.ring_columns))
        shapes = (self.shower_shapes(df) - self.mean_) / self.std_
        shapes = np.clip(np.nan_to_num(shapes, nan=0.0), -CLIP_SIGMA, CLIP_SIGMA).astype(np.float32)
        return np.ascontiguousarray(np.concatenate([rings, shapes], axis=1))

    def model_kwargs(self, X: np.ndarray) -> Dict[str, Any]:
        """How the columns split between rings and shower shapes."""
        return {"n_rings": len(self.ring_columns), "n_shapes": int(X.shape[1]) - len(self.ring_columns)}


class PreprocessFastCaloRings(PreprocessFastCalo):
    """(N, 100): the norm1 rings alone, for the rings-only baseline."""

    def required_columns(self) -> List[str]:
        """The rings only."""
        return list(self.ring_columns)

    def fit(self, df: pl.DataFrame) -> "PreprocessFastCaloRings":
        """Nothing to learn: norm1 is per event."""
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        """norm1 rings."""
        return np.ascontiguousarray(self.normalize(self.extract(df, self.ring_columns)))
