"""Summary metrics for the Section 4 behavioral experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def has_model_results(df: pd.DataFrame) -> bool:
    return {"R", "U_gap", "pred_label"}.issubset(df.columns) and df["R"].notna().any()


def load_results(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    numeric_columns = [
        "logit_T",
        "logit_F",
        "logit_U",
        "R",
        "R_claim",
        "R_axis",
        "U_gap",
        "expected_R_sign",
        "claim_axis_sign",
        "is_correct",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    ensure_axis_columns(df)
    return df


def ensure_axis_columns(df: pd.DataFrame) -> None:
    if "R_claim" not in df.columns and "R" in df.columns:
        df["R_claim"] = df["R"]
    if "R" not in df.columns and "R_claim" in df.columns:
        df["R"] = df["R_claim"]
    if "claim_axis_sign" not in df.columns:
        df["claim_axis_sign"] = 1
    df["claim_axis_sign"] = pd.to_numeric(df["claim_axis_sign"], errors="coerce").fillna(1)
    if "R_claim" in df.columns:
        df["R_claim"] = pd.to_numeric(df["R_claim"], errors="coerce")
    if "R" in df.columns:
        df["R"] = pd.to_numeric(df["R"], errors="coerce")
    if "R_axis" not in df.columns:
        df["R_axis"] = df["claim_axis_sign"] * df.get("R", np.nan)
    else:
        df["R_axis"] = pd.to_numeric(df["R_axis"], errors="coerce")
        missing = df["R_axis"].isna() & df.get("R", pd.Series(np.nan, index=df.index)).notna()
        df.loc[missing, "R_axis"] = df.loc[missing, "claim_axis_sign"] * df.loc[missing, "R"]


def write_summary_outputs(df: pd.DataFrame, output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not has_model_results(df):
        summary = {"has_model_results": False, "message": "No logits found; generated samples only."}
        (output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    summary: dict[str, Any] = {
        "has_model_results": True,
        "exp1_phase_flip": summarize_exp1(df, output_dir),
        "exp2_counterbalanced_overlap": summarize_exp2_counterbalanced(df, output_dir),
        "exp3_clean_selection": summarize_exp3(df, output_dir),
    }
    (output_dir / "summary_metrics.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary


def summarize_exp1(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    exp = df[df["experiment"] == "exp1_phase_flip"].copy()
    if exp.empty:
        return {}
    exp["R_sign"] = np.sign(exp["R"])
    exp["sign_correct"] = exp["R_sign"] == exp["expected_R_sign"]
    means = exp.groupby(["condition", "phase_relation"], dropna=False).agg(
        mean_R=("R", "mean"),
        median_R=("R", "median"),
        mean_U_gap=("U_gap", "mean"),
        accuracy=("is_correct", "mean"),
        n=("sample_id", "count"),
    )
    means.to_csv(output_dir / "exp1_condition_means.csv")

    same = exp[exp["phase_relation"] == "same"]["R"].mean()
    opposite = exp[exp["phase_relation"] == "opposite"]["R"].mean()
    corr = safe_corr(exp["R"], exp["phase_cos"])
    return {
        "phase_sign_acc": float(exp["sign_correct"].mean()),
        "mean_R_same_polarity": nullable_float(same),
        "mean_R_opposite_polarity": nullable_float(opposite),
        "phase_effect": nullable_float(same - opposite),
        "corr_R_phase_cos": nullable_float(corr),
        "n": int(len(exp)),
    }


def summarize_exp2_counterbalanced(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    exp = df[df["experiment"] == "exp2_counterbalanced_overlap"].copy()
    if exp.empty:
        return {}

    condition_means = group_rates(exp, ["overlap_type", "phase_combo", "phase_relation"])
    condition_means.to_csv(output_dir / "exp2_counterbalanced_condition_means.csv", index=False)

    rows = []
    for overlap_type, group in exp.groupby("overlap_type"):
        reg = linear_regression(group, "R", ["phase_cos"])
        rows.append(
            {
                "overlap_type": overlap_type,
                "overlap_count": int(group["overlap_count"].max()),
                "beta0": reg.get("beta0"),
                "beta_phase_cos": reg.get("beta_phase_cos"),
                "r2": reg.get("r2"),
                "mean_R": group["R"].mean(),
                "mean_U_gap": group["U_gap"].mean(),
                "T_rate": (group["pred_label"] == "T").mean(),
                "F_rate": (group["pred_label"] == "F").mean(),
                "U_rate": (group["pred_label"] == "U").mean(),
                "n": len(group),
            }
        )
    slopes = pd.DataFrame(rows)
    slopes.to_csv(output_dir / "exp2_counterbalanced_phase_slopes.csv", index=False)

    slope_map = dict(zip(slopes["overlap_type"], slopes["beta_phase_cos"]))
    svo = slope_map.get("SVO", np.nan)
    partial = [slope_map.get(name, np.nan) for name in ["SV", "VO", "S-only", "none"]]
    max_partial = np.nanmax(partial) if np.isfinite(np.asarray(partial, dtype=float)).any() else np.nan
    atomicity = 1 - max_partial / svo if np.isfinite(svo) and abs(svo) > 1e-12 else np.nan
    none = slopes[slopes["overlap_type"] == "none"]

    return {
        "beta_phase_cos_by_overlap": {str(k): nullable_float(v) for k, v in slope_map.items()},
        "atomicity_from_beta_phase_cos": nullable_float(atomicity),
        "none_overlap_beta_phase_cos": nullable_float(none["beta_phase_cos"].iloc[0] if not none.empty else np.nan),
        "none_overlap_F_rate": nullable_float(none["F_rate"].iloc[0] if not none.empty else np.nan),
        "n": int(len(exp)),
    }


def summarize_exp3(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    exp = df[df["experiment"] == "exp3_clean_selection"].copy()
    if exp.empty:
        return {}
    exp["R_sign"] = np.sign(exp["R"])
    exp["sign_correct"] = exp["R_sign"] == exp["expected_R_sign"]
    means = exp.groupby(["match_idx", "match_polarity", "sanity_type"], dropna=False).agg(
        mean_R=("R", "mean"),
        mean_U_gap=("U_gap", "mean"),
        sign_acc=("sign_correct", "mean"),
        label_acc=("is_correct", "mean"),
        n=("sample_id", "count"),
    )
    means.to_csv(output_dir / "exp3_position_means.csv")

    position_bias: dict[str, float | None] = {}
    for polarity, group in exp.groupby("match_polarity"):
        overall = group["R"].mean()
        by_idx = group.groupby("match_idx")["R"].mean()
        position_bias[str(polarity)] = nullable_float((by_idx - overall).abs().max())

    summary = {
        "match_following_acc": float(exp["sign_correct"].mean()),
        "position_bias": position_bias,
        "label_acc": nullable_float(exp["is_correct"].mean()),
        "n": int(len(exp)),
    }
    minimal_pairs = summarize_exp3_minimal_pairs(exp, output_dir)
    if minimal_pairs:
        summary["minimal_pairs"] = minimal_pairs
    return summary


def summarize_exp3_minimal_pairs(exp: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Summarize exact target and distractor polarity flips in the minimal-pair rows."""

    required = {"exp3_distractor_config", "match_polarity", "R", "pred_label"}
    if not required.issubset(exp.columns):
        return {}
    core = exp[exp["exp3_distractor_config"].notna()].copy()
    if core.empty:
        return {}

    target_keys = ["base_event_id", "match_idx", "exp3_distractor_config"]
    positive = core[core["match_polarity"] == "positive"][
        target_keys + ["R", "pred_label"]
    ].rename(columns={"R": "R_positive", "pred_label": "pred_positive"})
    negative = core[core["match_polarity"] == "negative"][
        target_keys + ["R", "pred_label"]
    ].rename(columns={"R": "R_negative", "pred_label": "pred_negative"})
    target_pairs = positive.merge(negative, on=target_keys, how="inner", validate="one_to_one")
    target_pairs["pair_type"] = "target_flip"
    target_pairs["delta_R"] = target_pairs["R_positive"] - target_pairs["R_negative"]
    target_pairs["abs_delta_R"] = target_pairs["delta_R"].abs()
    target_pairs["pair_success"] = target_pairs["delta_R"] > 0

    distractor_keys = ["base_event_id", "match_idx", "match_polarity"]
    anchor = core[core["exp3_distractor_config"] == "anchor"][
        distractor_keys + ["R", "pred_label"]
    ].rename(columns={"R": "R_anchor", "pred_label": "pred_anchor"})
    flips = core[core["exp3_distractor_config"] != "anchor"][
        distractor_keys
        + [
            "exp3_distractor_config",
            "exp3_flipped_distractor_idx",
            "R",
            "pred_label",
        ]
    ].rename(columns={"R": "R_flipped", "pred_label": "pred_flipped"})
    distractor_pairs = flips.merge(anchor, on=distractor_keys, how="inner", validate="many_to_one")
    distractor_pairs["pair_type"] = "distractor_flip"
    distractor_pairs["delta_R"] = distractor_pairs["R_flipped"] - distractor_pairs["R_anchor"]
    distractor_pairs["abs_delta_R"] = distractor_pairs["delta_R"].abs()
    distractor_pairs["pair_success"] = (
        distractor_pairs["pred_flipped"] == distractor_pairs["pred_anchor"]
    )

    pair_rows: list[dict[str, Any]] = []
    for _, row in target_pairs.iterrows():
        pair_rows.append({
            "pair_type": "target_flip",
            "base_event_id": row["base_event_id"],
            "match_idx": row["match_idx"],
            "match_polarity": "",
            "distractor_config": row["exp3_distractor_config"],
            "flipped_distractor_idx": "",
            "R_reference": row["R_negative"],
            "R_intervention": row["R_positive"],
            "delta_R": row["delta_R"],
            "abs_delta_R": row["abs_delta_R"],
            "pred_reference": row["pred_negative"],
            "pred_intervention": row["pred_positive"],
            "pair_success": row["pair_success"],
        })
    for _, row in distractor_pairs.iterrows():
        pair_rows.append({
            "pair_type": "distractor_flip",
            "base_event_id": row["base_event_id"],
            "match_idx": row["match_idx"],
            "match_polarity": row["match_polarity"],
            "distractor_config": row["exp3_distractor_config"],
            "flipped_distractor_idx": row["exp3_flipped_distractor_idx"],
            "R_reference": row["R_anchor"],
            "R_intervention": row["R_flipped"],
            "delta_R": row["delta_R"],
            "abs_delta_R": row["abs_delta_R"],
            "pred_reference": row["pred_anchor"],
            "pred_intervention": row["pred_flipped"],
            "pair_success": row["pair_success"],
        })
    pd.DataFrame(pair_rows).to_csv(output_dir / "exp3_intervention_pairs.csv", index=False)

    target_abs = target_pairs["abs_delta_R"]
    distractor_abs = distractor_pairs["abs_delta_R"]
    target_mean = nullable_float(target_abs.mean())
    distractor_mean = nullable_float(distractor_abs.mean())
    ratio = None
    if target_mean is not None and distractor_mean not in (None, 0.0):
        ratio = target_mean / distractor_mean

    by_position: dict[str, dict[str, float | int | None]] = {}
    for match_idx in sorted(core["match_idx"].dropna().unique()):
        target_at_idx = target_pairs[target_pairs["match_idx"] == match_idx]
        distractor_at_idx = distractor_pairs[distractor_pairs["match_idx"] == match_idx]
        by_position[str(int(match_idx))] = {
            "target_mean_abs_delta_R": nullable_float(target_at_idx["abs_delta_R"].mean()),
            "distractor_mean_abs_delta_R": nullable_float(distractor_at_idx["abs_delta_R"].mean()),
            "n_target_pairs": int(len(target_at_idx)),
            "n_distractor_pairs": int(len(distractor_at_idx)),
        }

    return {
        "target_flip": {
            "n_pairs": int(len(target_pairs)),
            "mean_delta_R_positive_minus_negative": nullable_float(target_pairs["delta_R"].mean()),
            "mean_abs_delta_R": target_mean,
            "median_abs_delta_R": nullable_float(target_abs.median()),
            "directional_rate": nullable_float(target_pairs["pair_success"].mean()),
        },
        "distractor_flip": {
            "n_pairs": int(len(distractor_pairs)),
            "mean_delta_R": nullable_float(distractor_pairs["delta_R"].mean()),
            "mean_abs_delta_R": distractor_mean,
            "median_abs_delta_R": nullable_float(distractor_abs.median()),
            "prediction_invariance_rate": nullable_float(distractor_pairs["pair_success"].mean()),
        },
        "target_to_distractor_mean_abs_effect_ratio": nullable_float(ratio),
        "by_position": by_position,
    }


def group_rates(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(keys, dropna=False)
        .agg(
            n=("sample_id", "count"),
            accuracy=("is_correct", "mean"),
            mean_R=("R", "mean"),
            median_R=("R", "median"),
            mean_U_gap=("U_gap", "mean"),
            T_rate=("pred_label", lambda s: (s == "T").mean()),
            F_rate=("pred_label", lambda s: (s == "F").mean()),
            U_rate=("pred_label", lambda s: (s == "U").mean()),
            U_gap_positive_rate=("U_gap", lambda s: (s > 0).mean()),
        )
        .reset_index()
    )


def linear_regression(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict[str, Any]:
    cols = [y_col] + x_cols
    data = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < len(x_cols) + 1:
        return {}
    x = np.column_stack([np.ones(len(data)), *[data[col].to_numpy(dtype=float) for col in x_cols]])
    y = data[y_col].to_numpy(dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    ss_total = float(((y - y.mean()) ** 2).sum())
    ss_resid = float(((y - pred) ** 2).sum())
    out = {"beta0": nullable_float(beta[0]), "rank": int(rank), "n": int(len(data))}
    for col, value in zip(x_cols, beta[1:]):
        out[f"beta_{col}"] = nullable_float(value)
    out["r2"] = nullable_float(1 - ss_resid / ss_total if ss_total > 1e-12 else np.nan)
    return out


def safe_corr(x_series: pd.Series, y_series: pd.Series) -> float:
    data = pd.DataFrame({"x": x_series, "y": y_series}).dropna()
    if len(data) < 2 or data["x"].nunique() < 2 or data["y"].nunique() < 2:
        return np.nan
    return float(data["x"].corr(data["y"]))


def nullable_float(value: Any) -> float | None:
    try:
        if value is None or not np.isfinite(value):
            return None
        return float(value)
    except TypeError:
        return None


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return nullable_float(value)
    return value
