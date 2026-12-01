"""The FastCalo comparison: background filter, preprocessor, the four models and the compare table."""

import dataclasses
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
import yaml

from neuralnet_lightning.__main__ import main
from neuralnet_lightning.config import ConfigError, from_dict
from neuralnet_lightning.data.loader import load_dataframe
from neuralnet_lightning.evaluation import load_best_model
from neuralnet_lightning.paths import RunPaths
from neuralnet_lightning.data.schema import LABEL, N_RINGS, DatasetSchema
from neuralnet_lightning.layers.kan import KANLinear
from neuralnet_lightning.models.registry import get_model
from neuralnet_lightning.preprocess.fastcalo import SHOWER_SHAPES, PreprocessFastCalo, PreprocessFastCaloRings

from conftest import make_events

FASTCALO_MODELS = ["FastCaloMLP", "FastCaloCNN1D", "FastCaloKAN", "FastCaloFTT"]

#: The training selection columns: signal must pass all, background must fail all.
SIGNAL_CUTS = ["mc_isTruthElectronFromZ", "el_lhmedium"]
BACKGROUND_VETOES = ["mc_isTruthElectronAny", "el_lhvloose"]


def fastcalo_frame(n: int, signal: bool, seed: int, provenance: list) -> pl.DataFrame:
    """The mu200 layout: listed rings, target, bkg_provenance (null on signal) and the L2 shower shapes."""
    rng = np.random.default_rng(seed + 50)
    et, eta, rings = make_events(n, signal, seed)
    e277 = rng.uniform(10e3, 40e3, n)
    shapes = {
        "trig_L2_calo_e237": e277 * (0.95 if signal else 0.7),
        "trig_L2_calo_e277": e277,
        "trig_L2_calo_emaxs1": rng.uniform(1e3, 5e3, n),
        "trig_L2_calo_e2tsts1": rng.uniform(1e2, 1e3, n),
        "trig_L2_calo_ehad1": rng.normal(0 if signal else 5e3, 1e3, n),
        "trig_L2_calo_fracs1": rng.uniform(0.1, 0.6, n),
        "trig_L2_calo_weta2": rng.uniform(0.008, 0.02, n),
        "trig_L2_calo_wstot": rng.uniform(1, 8, n),
    }
    shapes["trig_L2_calo_wstot"][0] = -9999.0  # sentinel
    # Every 10th event falls outside the training selection: a signal event failing LHMedium,
    # or a background event passing LHVLoose.
    outside = np.arange(n) % 10 == 9
    selection = {
        "mc_isTruthElectronFromZ": np.full(n, signal),
        "el_lhmedium": signal & ~outside,
        "mc_isTruthElectronAny": np.full(n, signal),
        "el_lhvloose": signal | outside,
    }
    return pl.DataFrame({
        **selection,
        "id": np.arange(n, dtype=np.uint64) + (0 if signal else 10_000),
        "target": np.full(n, int(signal), dtype=np.uint8),
        "bkg_provenance": pl.Series(provenance, dtype=pl.String),
        "trig_L2_calo_et": et,
        "trig_L2_calo_eta": eta,
        "trig_L2_calo_rings": pl.Series(rings.tolist(), dtype=pl.List(pl.Float32)),
        **{name: values.astype(np.float32) for name, values in shapes.items()},
    })


@pytest.fixture
def fastcalo_schema(tmp_path) -> DatasetSchema:
    """
    300 signal events, 300 JZ0-JZ3 background events and 100 JZ5 events to filter out, with the
    training selection set (it keeps 270 + 270).
    """
    folder = tmp_path / "mu200"
    folder.mkdir()
    slices = [f"JZ{i % 4}" for i in range(300)]
    fastcalo_frame(300, True, 1, [None] * 300).write_parquet(folder / "data_0098.parquet")
    fastcalo_frame(300, False, 2, slices).write_parquet(folder / "data_0010.parquet")
    fastcalo_frame(100, False, 3, ["JZ5"] * 100).write_parquet(folder / "data_0060.parquet")
    return DatasetSchema(data_path=str(folder), rings_col="trig_L2_calo_rings", et_col="trig_L2_calo_et",
                         eta_col="trig_L2_calo_eta", label_col="target", background_col="bkg_provenance",
                         background_values=["JZ0", "JZ1", "JZ2", "JZ3"], signal_cuts=SIGNAL_CUTS,
                         background_vetoes=BACKGROUND_VETOES)


def test_selection_keeps_selected_signal_and_slices(fastcalo_schema):
    df = load_dataframe(fastcalo_schema, ["ring_0", "bkg_provenance", "el_lhmedium", "el_lhvloose"])
    assert df.height == 540
    assert df[LABEL].sum() == 270
    assert df.filter(pl.col(LABEL) == 1)["el_lhmedium"].all()
    background = df.filter(pl.col(LABEL) == 0)
    assert not background["el_lhvloose"].any()
    assert set(background["bkg_provenance"]) == {"JZ0", "JZ1", "JZ2", "JZ3"}


def test_selection_without_cuts(fastcalo_schema):
    schema = dataclasses.replace(fastcalo_schema, signal_cuts=None, background_vetoes=None)
    df = load_dataframe(schema, ["ring_0"])
    assert df.height == 600 and df[LABEL].sum() == 300


def test_missing_selection_column_is_an_error(fastcalo_schema):
    schema = dataclasses.replace(fastcalo_schema, signal_cuts=["el_lhmediumm"])
    with pytest.raises(KeyError, match="el_lhmediumm"):
        load_dataframe(schema, ["ring_0"])


def test_background_filter_config():
    base = {"name": "x", "model": "FastCaloMLP"}
    dataset = {"data_path": "d", "rings_col": "r", "et_col": "e", "eta_col": "h", "background_col": "b"}
    config = from_dict({**base, "dataset": {**dataset, "background_values": ["JZ0", "JZ1"]}})
    assert config.dataset.background_values == ["JZ0", "JZ1"]
    with pytest.raises(ConfigError, match="given together"):
        from_dict({**base, "dataset": dataset})
    with pytest.raises(ConfigError, match="background_values"):
        from_dict({**base, "dataset": {**dataset, "background_values": "JZ0"}})


def test_preprocessor(fastcalo_schema):
    preprocessor = PreprocessFastCalo()
    df = load_dataframe(fastcalo_schema, preprocessor.required_columns())
    X = preprocessor.fit_transform(df)

    assert X.shape == (540, N_RINGS + len(SHOWER_SHAPES)) and X.dtype == np.float32
    assert np.isfinite(X).all()
    np.testing.assert_allclose(np.abs(X[:, :N_RINGS]).sum(axis=1), 1.0, rtol=1e-5)  # norm1 rings
    shapes = X[:, N_RINGS:]
    np.testing.assert_allclose(shapes.mean(axis=0), 0.0, atol=0.05)
    assert preprocessor.model_kwargs(X) == {"n_rings": N_RINGS, "n_shapes": len(SHOWER_SHAPES)}

    # The wstot sentinel becomes the mean (0 once standardised), not a -9999 outlier.
    raw = preprocessor.shower_shapes(df)
    assert np.isnan(raw[:, SHOWER_SHAPES.index("wstot")]).sum() == 2


@pytest.mark.parametrize("name,n_shapes", [(name, 6) for name in FASTCALO_MODELS] + [("FastCaloMLPRings", 0)])
def test_models_forward_and_backward(name, n_shapes):
    model = get_model(name)(n_rings=N_RINGS, n_shapes=n_shapes)
    x = torch.randn(8, N_RINGS + n_shapes)
    logits = model(x)
    assert logits.shape == (8, 1)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_rings_only_preprocessor(fastcalo_schema):
    preprocessor = PreprocessFastCaloRings()
    assert preprocessor.required_columns() == [f"ring_{i}" for i in range(N_RINGS)]
    df = load_dataframe(fastcalo_schema, preprocessor.required_columns())
    X = preprocessor.fit_transform(df)
    assert X.shape == (540, N_RINGS)
    assert preprocessor.model_kwargs(X) == {"n_rings": N_RINGS, "n_shapes": 0}


def test_kan_bases_partition_unity():
    """Inside the grid, the B-spline bases of every input sum to one."""
    layer = KANLinear(3, 2, grid_size=5, spline_order=3)
    x = torch.rand(64, 3) * 1.98 - 0.99
    np.testing.assert_allclose(layer.b_splines(x).sum(dim=-1).numpy(), 1.0, atol=1e-5)


def test_train_evaluate_compare(tmp_path, fastcalo_schema):
    results = tmp_path / "results"
    names = []
    for model in ("FastCaloMLP", "FastCaloKAN"):
        name = model.lower()
        names.append(name)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({
            "name": name,
            "model": model,
            "results_root": str(results),
            "dataset": {"data_path": fastcalo_schema.data_path, "rings_col": "trig_L2_calo_rings",
                        "et_col": "trig_L2_calo_et", "eta_col": "trig_L2_calo_eta", "label_col": "target",
                        "background_col": "bkg_provenance", "background_values": ["JZ0", "JZ1", "JZ2", "JZ3"],
                        "signal_cuts": SIGNAL_CUTS, "background_vetoes": BACKGROUND_VETOES},
            "training": {"max_epochs": 5, "batch_size": 64, "learning_rate": 0.01, "patience": 5,
                         "n_splits": 2, "n_inits": 2, "accelerator": "cpu", "devices": 1},
            "evaluation": {"out_of_sample": True},
        }))
        assert main(["train", "--config", str(path)]) == 0
        assert main(["evaluate", "--config", str(path)]) == 0

        run = results / name / "all"
        for plot in ("output_distribution_fold_1.pdf", "output_distribution_fold_2.pdf",
                     "output_distribution_all_folds.pdf"):
            assert (run / "plots" / plot).exists()
        for plot in ("roc_curve.pdf", "output_distribution.pdf", "loss_curve.pdf", "confusion_matrix.pdf"):
            assert (run / "plots" / "best_model" / plot).exists()

        # The best model is the (fold, init) with the highest validation SP over all four.
        sidecars = [json.loads(p.read_text()) for p in (run / "checkpoints").glob("fold_*_init_*.json")]
        assert len(sidecars) == 4
        best = json.loads((run / "best_model.json").read_text())
        assert best["best_score"] == max(s["best_score"] for s in sidecars)
        assert len(best["candidates"]) == 2  # one (the best init) per fold
        model, preprocessor, record = load_best_model(get_model(model), RunPaths(str(run)))
        df = load_dataframe(fastcalo_schema, preprocessor.required_columns())
        scores = model.predict_scores(torch.as_tensor(preprocessor.transform(df))).detach().numpy()
        assert scores.shape == (540,) and record["fold"] == best["fold"]
        long_df = pd.read_csv(run / "metrics" / "folds_long.csv")
        # Out of sample: each fold is scored on its own half of the 540 selected events only.
        assert ((long_df["n_signal"] + long_df["n_background"]) == 270).all()
        assert long_df["auc_roc"].min() > 0.9
        cost = json.loads((run / "scores" / "fold_1_cost.json").read_text())
        assert cost["n_params"] > 0 and cost["latency_ms"] > 0

        # The cost survives --reuse-scores.
        assert main(["evaluate", "--config", str(path), "--no-plots", "--reuse-scores"]) == 0
        assert pd.read_csv(run / "metrics" / "folds_long.csv")["n_params"].notna().all()

    assert main(["compare", "--names", ",".join(names), "--results-root", str(results)]) == 0
    table = pd.read_csv(results / "comparison" / "comparison_medium.csv")
    assert list(table["name"]) == names
    assert {"val_sp_mean", "sp_mean", "sp_std", "auc_roc_mean", "n_params", "latency_ms_mean"} <= set(table.columns)
    assert (table["n_folds"] == 2).all()
    assert (results / "comparison" / "comparison_medium.tex").exists()
    assert (results / "comparison" / "roc_best_models_all.pdf").exists()
