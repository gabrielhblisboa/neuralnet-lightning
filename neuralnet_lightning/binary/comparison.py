"""
Model comparison table: one row per (region, experiment) with the figures of merit at one
operating point and the computational cost, each as mean ± std over the folds.

    python -m neuralnet_lightning compare --names fastcalo_mlp,fastcalo_cnn1d,fastcalo_kan,fastcalo_ftt

Reads every `<results_root>/<name>/<region>/metrics/folds_long.csv` the names select and writes
`comparison_<operating point>.{csv,tex,html}`, plus `roc_best_models_<region>.pdf`: the ROC
curves of each experiment's best model in that region, overlaid, on the events that model did
not train on.
"""

import glob
import json
import logging
import os
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import polars as pl

from neuralnet_lightning import binning

logger = logging.getLogger(__name__)

#: (column, plain header, LaTeX header, scale) of each figure of merit, in table order.
FIGURES: List[Tuple[str, str, str, float]] = [
    ("val_sp", "SP val.[%]", r"$SP_{val}$[\%]", 100.0),
    ("sp", "SP[%]", r"$SP$[\%]", 100.0),
    ("pd", "PD[%]", r"$P_D$[\%]", 100.0),
    ("fa", "FA[%]", r"$F_A$[\%]", 100.0),
    ("auc_roc", "AUC[%]", r"AUC[\%]", 100.0),
]

#: (column, plain header, LaTeX header, decimals) of the computational cost.
COSTS: List[Tuple[str, str, str, int]] = [
    ("inference_us_per_event", "µs/event", r"$\mu$s/evento", 3),
    ("latency_ms", "latency[ms]", r"latência[ms]", 3),
]


def collect(results_root: str, names: Sequence[str]) -> pd.DataFrame:
    """Every selected region's long table, concatenated (empty frame if none)."""
    frames = []
    for name in names:
        for path in sorted(glob.glob(os.path.join(results_root, name, "*", "metrics", "folds_long.csv"))):
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarise(long_df: pd.DataFrame, operating_point: str, names: Sequence[str]) -> pd.DataFrame:
    """
    Mean and std over folds of each figure of merit and cost, per (region, experiment); rows
    sorted by region, then in `names` order.
    """
    subset = long_df[long_df["operating_point"] == operating_point]
    columns = [column for column, *_ in FIGURES + COSTS if column in subset.columns]
    grouped = subset.groupby(["et_bin", "eta_bin", "name"], dropna=False)
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary["n_folds"] = grouped["fold"].nunique()
    if "n_params" in subset.columns:
        summary["n_params"] = grouped["n_params"].first()
    std_columns = [column for column in summary.columns if column.endswith("_std")]
    summary[std_columns] = summary[std_columns].fillna(0.0)
    order = {name: i for i, name in enumerate(names)}
    summary = summary.reset_index()
    return summary.sort_values(["eta_bin", "et_bin", "name"], key=lambda col: col.map(order) if col.name == "name" else col) \
        .reset_index(drop=True)


def _region_label(et_bin: float, eta_bin: float, latex: bool) -> str:
    if pd.isna(et_bin) or pd.isna(eta_bin):
        return "all"
    return f"{binning.eta_range_str(int(eta_bin), latex)}, {binning.et_range_str(int(et_bin), latex)}"


def _cell(mean: float, std: float, decimals: int, latex: bool) -> str:
    if pd.isna(mean):
        return "--"
    return f"{mean:.{decimals}f}{r' $\pm$ ' if latex else ' ± '}{std:.{decimals}f}"


def render(summary: pd.DataFrame, decimals: int, latex: bool) -> pd.DataFrame:
    """Formatted table: one row per (region, experiment), one column per figure and cost."""
    rows = []
    for _, row in summary.iterrows():
        name = str(row["name"]).replace("_", r"\_") if latex else row["name"]
        cells = {"Region": _region_label(row["et_bin"], row["eta_bin"], latex), "Experiment": name}
        for column, plain, tex, scale in FIGURES:
            if f"{column}_mean" in row:
                cells[tex if latex else plain] = _cell(row[f"{column}_mean"] * scale, row[f"{column}_std"] * scale,
                                                       decimals, latex)
        if "n_params" in row:
            cells[r"\#params" if latex else "params"] = f"{int(row['n_params']):,}".replace(",", r"\," if latex else " ")
        for column, plain, tex, cost_decimals in COSTS:
            if f"{column}_mean" in row:
                cells[tex if latex else plain] = _cell(row[f"{column}_mean"], row[f"{column}_std"], cost_decimals, latex)
        rows.append(cells)
    return pd.DataFrame(rows).set_index(["Region", "Experiment"])


def build_comparison(
    results_root: str,
    names: Sequence[str],
    operating_point: str = "medium",
    output_dir: Optional[str] = None,
    decimals: int = 2
) -> List[str]:
    """Writes the comparison table of `names` at `operating_point`; returns the written paths."""
    long_df = collect(results_root, names)
    if long_df.empty:
        logger.error(f"❌ No evaluated region found for {list(names)} under '{results_root}'.")
        return []
    if operating_point not in set(long_df["operating_point"]):
        logger.error(f"❌ Operating point '{operating_point}' not found; available: "
                     f"{sorted(long_df['operating_point'].unique())}.")
        return []

    summary = summarise(long_df, operating_point, names)
    output_dir = output_dir or os.path.join(results_root, "comparison")
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.join(output_dir, f"comparison_{operating_point}")

    summary.to_csv(f"{stem}.csv", index=False)
    plain = render(summary, decimals, latex=False)
    with open(f"{stem}.html", "w") as handle:
        handle.write(plain.to_html())

    tex = render(summary, decimals, latex=True)
    folds = sorted({int(value) for value in summary["n_folds"]})
    fold_text = f"{folds[0]} folds" if len(folds) == 1 else "validação cruzada"
    caption = (f"Figuras de mérito no ponto de operação \\textit{{{operating_point}}} e custo computacional "
               f"(média $\\pm$ desvio padrão entre {fold_text}).")
    tabular = tex.style.to_latex(hrules=True, multirow_align="naive", clines="skip-last;data",
                                 column_format="ll" + "c" * len(tex.columns))
    with open(f"{stem}.tex", "w") as handle:
        handle.write("\n".join([
            "% Generated by neuralnet_lightning/binary/comparison.py - do not edit by hand.",
            "% Requires: \\usepackage{booktabs}, \\usepackage{multirow}, \\usepackage{graphicx}",
            "\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}",
            f"\\label{{tab:comparison_{operating_point}}}", "\\resizebox{\\textwidth}{!}{%",
            tabular.rstrip(), "}", "\\end{table}", "",
        ]))

    written = [f"{stem}.csv", f"{stem}.html", f"{stem}.tex"]
    written += plot_best_rocs(results_root, names, output_dir)
    for path in written:
        logger.info(f"📄 Saved comparison to: {path}")
    logger.info("\n" + plain.to_string())
    return written


def plot_best_rocs(results_root: str, names: Sequence[str], output_dir: str) -> List[str]:
    """
    One figure per region: the ROC of each experiment's best model (best_model.json), over the
    rows that model did not train on. Returns the written paths.
    """
    from neuralnet_lightning.binary.plots import plot_roc_models

    regions = sorted({os.path.basename(os.path.dirname(path)) for name in names
                      for path in glob.glob(os.path.join(results_root, name, "*", "best_model.json"))})
    written = []
    for region in regions:
        curves = {}
        for name in names:
            run = os.path.join(results_root, name, region)
            record_path = os.path.join(run, "best_model.json")
            if not os.path.exists(record_path):
                continue
            with open(record_path) as handle:
                record = json.load(handle)
            scores_path = os.path.join(run, "scores", f"fold_{record['fold']}.parquet")
            if not os.path.exists(scores_path):
                continue
            scores = pl.read_parquet(scores_path).filter(~pl.col("in_sample"))
            curves[name] = (scores["y_true"].to_numpy(), scores["y_score"].to_numpy())
        if curves:
            path = os.path.join(output_dir, f"roc_best_models_{region}.pdf")
            plot_roc_models(curves, path, title=f"ROC — best model of each experiment ({region})")
            written.append(path)
    return written
