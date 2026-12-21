"""Drift (PSI + KS) and single-feature leakage checks."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

log = logging.getLogger("acdc-drift")


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI < 0.10 insignificant; 0.10-0.25 moderate; >= 0.25 significant."""
    breakpoints = np.linspace(min(expected.min(), actual.min()), max(expected.max(), actual.max()), bins + 1)
    exp_counts = np.histogram(expected, bins=breakpoints)[0] + 1  # Laplace smooth
    act_counts = np.histogram(actual, bins=breakpoints)[0] + 1
    exp_pct = exp_counts / exp_counts.sum()
    act_pct = act_counts / act_counts.sum()
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_drift(df_train: pd.DataFrame, df_new: pd.DataFrame, feature_cols: list[str],
                 threshold: float = 0.20) -> dict:
    """Per-feature PSI / KS plus an overall drift_detected flag."""
    report: dict = {"features": {}, "drift_detected": False}
    psi_values, ks_flags = [], []
    for col in feature_cols:
        if col not in df_train.columns or col not in df_new.columns:
            continue
        a = pd.to_numeric(df_train[col], errors="coerce").dropna().to_numpy(float)
        b = pd.to_numeric(df_new[col], errors="coerce").dropna().to_numpy(float)
        if not len(a) or not len(b):
            continue
        psi = compute_psi(a, b)
        ks_stat, ks_p = stats.ks_2samp(a, b)
        report["features"][col] = {"psi": round(psi, 4), "ks_stat": round(float(ks_stat), 4),
                                   "ks_p_value": round(float(ks_p), 4)}
        psi_values.append(psi)
        ks_flags.append(bool(ks_p < 0.05))
    avg_psi = float(np.mean(psi_values)) if psi_values else 0.0
    pct_sig = sum(ks_flags) / len(ks_flags) * 100 if ks_flags else 0.0
    report["avg_psi"] = round(avg_psi, 4)
    report["pct_ks_significant"] = round(pct_sig, 2)
    report["drift_detected"] = bool(avg_psi >= threshold or pct_sig >= 50.0)
    log.info("drift: avg PSI=%.4f KS significant=%.1f%% drift=%s", avg_psi, pct_sig, report["drift_detected"])
    return report


def check_feature_leakage_auc(df: pd.DataFrame, feature_cols: list[str], target_col: str,
                              threshold: float = 0.90) -> list[str]:
    """Columns that alone separate a binary target with AUC > threshold (either direction).
    Non-numeric columns are encoded by their per-category target rate."""
    flagged = []
    for col in feature_cols:
        d = df[[col, target_col]].dropna()
        if d[target_col].nunique() != 2 or d[col].nunique() < 2:
            continue
        y = pd.factorize(d[target_col], sort=True)[0]
        x = d[col] if pd.api.types.is_numeric_dtype(d[col]) else \
            pd.Series(y, index=d.index).groupby(d[col]).transform("mean")
        auc = roc_auc_score(y, x.astype(float))
        if max(auc, 1 - auc) > threshold:
            flagged.append(col)
    return flagged
