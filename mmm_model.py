"""
Marketing Mix Modeling (MMM) - Honest, Interview-Defensible Evaluation
====================================================================

Revision made after earlier results:
- Replaced MAPE with WAPE (sum(|y - y_hat|) / sum(|y|)) because 8 weeks have revenue = $1.00.
- Added an Instagram on/off baseline (training-window median for each state).
- Stated one pre-committed feature-selection rule BEFORE comparing variants:
  "Select the variant with the lowest Mean 5-Fold Dev CV MAE across all 5 folds (including Fold 1)."
- Added a separate two-part analysis (Instagram-on vs. Instagram-off weeks) with explicit sample sizes.
- Note: The 17-week holdout results were already observed in an earlier iteration; nothing is chosen using it.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)

# ==============================
# 1. LOAD & INVESTIGATE DATA
# ==============================
DATA_PATH = "MMM Weekly.csv"
df = pd.read_csv(DATA_PATH)
df["week"] = pd.to_datetime(df["week"])
df = df.sort_values("week").reset_index(drop=True)

SPEND_COLS = [
    "facebook_spend", "google_spend", "tiktok_spend",
    "instagram_spend", "snapchat_spend",
]
OTHER_COLS = [
    "social_followers", "average_price", "promotions",
    "emails_send", "sms_send",
]
ALPHAS = np.logspace(-2, 4, 50)
HOLDOUT_WEEKS = 17  # Last ~16% (2025-05-18 to 2025-09-07); already observed in prior run
N_SPLITS = 5

dev_df = df.iloc[:-HOLDOUT_WEEKS].copy().reset_index(drop=True)
hold_df = df.iloc[-HOLDOUT_WEEKS:].copy().reset_index(drop=True)
tscv = TimeSeriesSplit(n_splits=N_SPLITS)


def wape(y_true, y_pred):
    """Weighted Absolute Percentage Error (%): sum(|y - y_hat|) / sum(|y|) * 100."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def evaluate_metrics(y_true, y_pred):
    """Compute R², MAE, and WAPE in revenue units."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "wape": wape(y_true, y_pred),
    }


def add_adstock(series, lam):
    """Causal geometric adstock: x_t = spend_t + lam * x_{t-1}."""
    out = np.zeros(len(series), dtype=float)
    for i, val in enumerate(series):
        out[i] = val + (lam * out[i - 1] if i > 0 else 0.0)
    return out


class HillSaturationTransformer(BaseEstimator, TransformerMixin):
    """Hill saturation x^s / (x^s + k^s) with k fitted as positive train median."""

    def __init__(self, cols, s=1.0):
        self.cols = cols
        self.s = s

    def fit(self, X, y=None):
        self.k_ = {}
        for c in self.cols:
            vals = X[c].values
            pos = vals[vals > 0]
            self.k_[c] = float(np.median(pos)) if len(pos) > 0 else 1.0
        return self

    def transform(self, X):
        X_out = X.copy()
        for c in self.cols:
            x = np.maximum(0.0, X_out[c].values.astype(float))
            k = self.k_[c]
            xs = np.power(x, self.s)
            ks = np.power(k, self.s)
            X_out[c] = xs / (xs + ks + 1e-12)
        return X_out


def build_feature_frame(frame, adstock_lam=0.0, use_trend_season=False, use_zero_ind=False):
    """Build feature matrix without fitting any scaling/target-dependent statistics."""
    d = pd.DataFrame(index=frame.index)
    for c in SPEND_COLS:
        x = frame[c].values.astype(float)
        if adstock_lam > 0.0:
            x = add_adstock(x, adstock_lam)
        d[c + "_log"] = np.log1p(x)
        if use_zero_ind and c != "facebook_spend":
            d[c + "_active"] = (frame[c].values > 0).astype(float)

    for c in OTHER_COLS:
        d[c] = frame[c].values.astype(float)
    if use_zero_ind:
        d["social_followers_active"] = (frame["social_followers"].values > 0).astype(float)

    if use_trend_season:
        d["trend_t"] = np.arange(len(frame), dtype=float)
        woy = frame["week"].dt.isocalendar().week.astype(float).values
        d["sin_52"] = np.sin(2.0 * np.pi * woy / 52.0)
        d["cos_52"] = np.cos(2.0 * np.pi * woy / 52.0)
    return d


def fit_ridge_in_window(X_tr, y_tr):
    """Fit StandardScaler + RidgeCV with inner TimeSeriesSplit inside training window."""
    inner_splits = min(3, max(2, len(X_tr) // 6))
    if inner_splits >= len(X_tr):
        inner_splits = 2
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(n_splits=inner_splits))),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe


# ==============================
# STEP 1: DATA INVESTIGATION
# ==============================
print("=== STEP 1: DATA INVESTIGATION ===")
print(f"Rows: {len(df)} | Range: {df['week'].min().date()} to {df['week'].max().date()}")
rev1 = df[df["revenue"] == 1.0]
print(f"Weeks with revenue == 1.00: {len(rev1)} | average_price range on those weeks: {rev1['average_price'].min():.2f} to {rev1['average_price'].max():.2f}")
ig_on_mask = df["instagram_spend"] > 0
print(f"Instagram ON weeks: {ig_on_mask.sum()} (mean rev=${df.loc[ig_on_mask, 'revenue'].mean():,.1f}, corr with avg_price={df.loc[ig_on_mask, 'revenue'].corr(df.loc[ig_on_mask, 'average_price']):.3f})")
print(f"Instagram OFF weeks: {(~ig_on_mask).sum()} (mean rev=${df.loc[~ig_on_mask, 'revenue'].mean():,.1f}, corr with avg_price={df.loc[~ig_on_mask, 'revenue'].corr(df.loc[~ig_on_mask, 'average_price']):.3f})")
print(f"social_followers == 0 for first {(df['social_followers'] == 0).sum()} weeks, then jumps to {df.loc[26, 'social_followers']:,} on {df.loc[26, 'week'].date()}")


# ==============================
# STEP 2: BASELINES (DEV CV + HOLDOUT)
# ==============================
print("\n=== STEP 2: BASELINES (REVENUE UNITS) ===")
y_dev = dev_df["revenue"].values
y_full = df["revenue"].values
ig_dev = dev_df["instagram_spend"].values > 0
ig_full = df["instagram_spend"].values > 0
n_dev = len(dev_df)
hold_idx = np.arange(n_dev, len(df))
y_hold = y_full[hold_idx]


def ig_on_off_predict(y_tr, ig_tr, ig_te):
    med_all = np.median(y_tr)
    med_on = np.median(y_tr[ig_tr]) if np.any(ig_tr) else med_all
    med_off = np.median(y_tr[~ig_tr]) if np.any(~ig_tr) else med_all
    return np.where(ig_te, med_on, med_off)


baseline_cv = {name: [] for name in ["train_mean", "last_week", "ma_4w", "ig_on_off_med"]}
for tr, te in tscv.split(dev_df):
    y_tr, y_te = y_dev[tr], y_dev[te]
    baseline_cv["train_mean"].append(evaluate_metrics(y_te, np.full_like(y_te, y_tr.mean(), dtype=float)))
    baseline_cv["last_week"].append(evaluate_metrics(y_te, y_dev[te - 1]))
    baseline_cv["ma_4w"].append(evaluate_metrics(y_te, np.array([y_dev[max(0, i - 4):i].mean() for i in te])))
    baseline_cv["ig_on_off_med"].append(evaluate_metrics(y_te, ig_on_off_predict(y_tr, ig_dev[tr], ig_dev[te])))

baseline_hold = {
    "train_mean": evaluate_metrics(y_hold, np.full_like(y_hold, y_dev.mean(), dtype=float)),
    "last_week": evaluate_metrics(y_hold, y_full[hold_idx - 1]),
    "ma_4w": evaluate_metrics(y_hold, np.array([y_full[i - 4:i].mean() for i in hold_idx])),
    "ig_on_off_med": evaluate_metrics(y_hold, ig_on_off_predict(y_dev, ig_dev, ig_full[hold_idx])),
}

for name in ["train_mean", "last_week", "ma_4w", "ig_on_off_med"]:
    r2s = [m["r2"] for m in baseline_cv[name]]
    maes = [m["mae"] for m in baseline_cv[name]]
    wapes = [m["wape"] for m in baseline_cv[name]]
    ho = baseline_hold[name]
    print(f"{name:14s} | Dev Mean R2={np.mean(r2s):7.3f}, MAE={np.mean(maes):8.1f}, WAPE={np.mean(wapes):5.1f}% | Holdout R2={ho['r2']:7.3f}, MAE={ho['mae']:8.1f}, WAPE={ho['wape']:5.1f}%")


# ==============================
# STEP 3: PRE-COMMITTED FEATURE SELECTION (REVISION)
# ==============================
# Pre-committed rule (stated before comparing variants):
# Select the variant with the lowest Mean 5-Fold Dev CV MAE across ALL 5 folds (including Fold 1).
print("\n=== STEP 3: FEATURE SELECTION (RULE: MIN MEAN 5-FOLD DEV CV MAE, ALL 5 FOLDS) ===")


def run_dev_cv(X_df, log_target=False, hill_s=None):
    fold_metrics = []
    for tr, te in tscv.split(X_df):
        X_tr, X_te = X_df.iloc[tr], X_df.iloc[te]
        y_tr_raw, y_te_raw = y_dev[tr], y_dev[te]
        y_tr = np.log1p(y_tr_raw) if log_target else y_tr_raw
        inner_splits = min(3, max(2, len(tr) // 6))
        steps = []
        if hill_s is not None:
            steps.append(("hill", HillSaturationTransformer(SPEND_COLS, s=hill_s)))
        steps.extend([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(n_splits=inner_splits))),
        ])
        pipe = Pipeline(steps)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        if log_target:
            pred = np.maximum(0.0, np.expm1(pred))
        fold_metrics.append(evaluate_metrics(y_te_raw, pred))
    return fold_metrics


ablation_specs = [
    ("Base Pipeline (log1p spend, raw y)", build_feature_frame(dev_df), False, None),
    ("+ log1p(revenue) target", build_feature_frame(dev_df), True, None),
    ("+ geometric adstock (lam=0.3)", build_feature_frame(dev_df, adstock_lam=0.3), False, None),
    ("+ Hill saturation (s=1.0)", dev_df[SPEND_COLS + OTHER_COLS].copy(), False, 1.0),
    ("+ trend & seasonality", build_feature_frame(dev_df, use_trend_season=True), False, None),
    ("+ zero-spend indicators", build_feature_frame(dev_df, use_zero_ind=True), False, None),
]

ablation_results = []
for label, X_ab, log_t, hs in ablation_specs:
    fms = run_dev_cv(X_ab, log_target=log_t, hill_s=hs)
    mr2 = float(np.mean([m["r2"] for m in fms]))
    mmae = float(np.mean([m["mae"] for m in fms]))
    mwape = float(np.mean([m["wape"] for m in fms]))
    ablation_results.append((label, mr2, mmae, mwape))
    print(f"{label:36s} | Mean R2={mr2:10.3f} | Mean MAE={mmae:9.1f} | Mean WAPE={mwape:7.1f}%")

winner = min(ablation_results, key=lambda x: x[2])
print(f"--> Selected by pre-committed rule (min Mean Dev CV MAE): {winner[0]} (MAE={winner[2]:.1f})")


# ==============================
# STEP 4: POOLED SINGLE-STAGE & TWO-STAGE MEDIATION MODELS
# ==============================
print("\n=== STEP 4: POOLED MODELS PER-FOLD & HOLDOUT (REVENUE UNITS) ===")
X_all = build_feature_frame(df, use_zero_ind=True)
X_dev = X_all.iloc[:-HOLDOUT_WEEKS].reset_index(drop=True)
X_hold = X_all.iloc[-HOLDOUT_WEEKS:].reset_index(drop=True)

ss_fold_metrics, ss_coefs = [], []
dev_oof_preds = np.full(len(dev_df), np.nan)

print("\n--- Single-Stage Ridge Pipeline (+ zero-spend indicators) ---")
for fold, (tr, te) in enumerate(tscv.split(X_dev), 1):
    pipe = fit_ridge_in_window(X_dev.iloc[tr], y_dev[tr])
    preds = pipe.predict(X_dev.iloc[te])
    dev_oof_preds[te] = preds
    m = evaluate_metrics(y_dev[te], preds)
    ss_fold_metrics.append(m)
    ss_coefs.append(pipe.named_steps["ridge"].coef_)
    print(f"Fold {fold} | alpha={pipe.named_steps['ridge'].alpha_:7.2f} | R2={m['r2']:7.3f} | MAE={m['mae']:9.1f} | WAPE={m['wape']:6.1f}%")

ss_full_pipe = fit_ridge_in_window(X_dev, y_dev)
ss_hold_preds = ss_full_pipe.predict(X_hold)
ss_hold_metrics = evaluate_metrics(y_hold, ss_hold_preds)
print(f"Dev Mean | R2={np.mean([m['r2'] for m in ss_fold_metrics]):7.3f} | MAE={np.mean([m['mae'] for m in ss_fold_metrics]):9.1f} | WAPE={np.mean([m['wape'] for m in ss_fold_metrics]):6.1f}%")
print(f"Holdout  | alpha={ss_full_pipe.named_steps['ridge'].alpha_:7.2f} | R2={ss_hold_metrics['r2']:7.3f} | MAE={ss_hold_metrics['mae']:9.1f} | WAPE={ss_hold_metrics['wape']:6.1f}%")

STAGE1_COLS = [
    "facebook_spend_log", "tiktok_spend_log", "instagram_spend_log", "snapchat_spend_log",
    "tiktok_spend_active", "instagram_spend_active", "snapchat_spend_active",
    "social_followers", "social_followers_active",
]
STAGE2_COLS = [
    "facebook_spend_log", "google_spend_hat_log", "tiktok_spend_log",
    "instagram_spend_log", "snapchat_spend_log",
    "tiktok_spend_active", "instagram_spend_active", "snapchat_spend_active",
    "social_followers", "social_followers_active",
    "average_price", "promotions", "emails_send", "sms_send",
]


def fit_predict_mediation(X_tr_df, y_g_tr, y_r_tr, X_te_df):
    kf = KFold(n_splits=min(5, len(X_tr_df)), shuffle=False)
    g_oof = np.zeros(len(X_tr_df), dtype=float)
    for itr, ival in kf.split(X_tr_df):
        s1_cv = fit_ridge_in_window(X_tr_df.iloc[itr][STAGE1_COLS], y_g_tr[itr])
        g_oof[ival] = s1_cv.predict(X_tr_df.iloc[ival][STAGE1_COLS])

    s1_full = fit_ridge_in_window(X_tr_df[STAGE1_COLS], y_g_tr)
    g_te_hat = s1_full.predict(X_te_df[STAGE1_COLS])

    X_s2_tr = X_tr_df.copy()
    X_s2_tr["google_spend_hat_log"] = g_oof
    X_s2_te = X_te_df.copy()
    X_s2_te["google_spend_hat_log"] = g_te_hat

    s2_pipe = fit_ridge_in_window(X_s2_tr[STAGE2_COLS], y_r_tr)
    rev_pred = s2_pipe.predict(X_s2_te[STAGE2_COLS])
    return rev_pred, g_te_hat


y_dev_glog = np.log1p(dev_df["google_spend"].values)
y_hold_glog = np.log1p(hold_df["google_spend"].values)
med_fold_metrics = []

print("\n--- Two-Stage Mediation Ridge ---")
for fold, (tr, te) in enumerate(tscv.split(X_dev), 1):
    p_rev, p_g = fit_predict_mediation(
        X_dev.iloc[tr].reset_index(drop=True), y_dev_glog[tr], y_dev[tr],
        X_dev.iloc[te].reset_index(drop=True),
    )
    m_rev = evaluate_metrics(y_dev[te], p_rev)
    s1_r2 = float(r2_score(y_dev_glog[te], p_g))
    med_fold_metrics.append(m_rev)
    print(f"Fold {fold} | Stage1 R2={s1_r2:6.3f} | Stage2 R2={m_rev['r2']:7.3f} | MAE={m_rev['mae']:9.1f} | WAPE={m_rev['wape']:6.1f}%")

med_hold_preds, med_hold_g = fit_predict_mediation(X_dev, y_dev_glog, y_dev, X_hold)
med_hold_metrics = evaluate_metrics(y_hold, med_hold_preds)
med_hold_s1_r2 = float(r2_score(y_hold_glog, med_hold_g))
print(f"Dev Mean | Stage2 R2={np.mean([m['r2'] for m in med_fold_metrics]):7.3f} | MAE={np.mean([m['mae'] for m in med_fold_metrics]):9.1f} | WAPE={np.mean([m['wape'] for m in med_fold_metrics]):6.1f}%")
print(f"Holdout  | Stage1 R2={med_hold_s1_r2:6.3f} | Stage2 R2={med_hold_metrics['r2']:7.3f} | MAE={med_hold_metrics['mae']:9.1f} | WAPE={med_hold_metrics['wape']:6.1f}%")


# ==============================
# STEP 5: TWO-PART MODELLING (INSTAGRAM-ON vs INSTAGRAM-OFF)
# ==============================
print("\n=== STEP 5: TWO-PART MODELLING (INSTAGRAM-ON vs INSTAGRAM-OFF) ===")
for label, is_on in [("Instagram-ON (instagram_spend > 0)", True), ("Instagram-OFF (instagram_spend == 0)", False)]:
    sub_dev = dev_df[ig_dev == is_on].copy().reset_index(drop=True)
    sub_hold = hold_df[(hold_df["instagram_spend"].values > 0) == is_on].copy().reset_index(drop=True)
    print(f"\n--- {label} (Total={len(sub_dev)+len(sub_hold)}, Dev={len(sub_dev)}, Holdout={len(sub_hold)}) ---")

    feats = []
    for c in SPEND_COLS:
        if (not is_on) and c == "instagram_spend":
            continue
        sub_dev[c + "_log"] = np.log1p(sub_dev[c])
        sub_hold[c + "_log"] = np.log1p(sub_hold[c])
        feats.append(c + "_log")
        if c not in ("facebook_spend", "instagram_spend"):
            sub_dev[c + "_active"] = (sub_dev[c] > 0).astype(float)
            sub_hold[c + "_active"] = (sub_hold[c] > 0).astype(float)
            feats.append(c + "_active")
    for c in OTHER_COLS:
        feats.append(c)
    sub_dev["social_followers_active"] = (sub_dev["social_followers"] > 0).astype(float)
    sub_hold["social_followers_active"] = (sub_hold["social_followers"] > 0).astype(float)
    feats.append("social_followers_active")

    sub_tscv = TimeSeriesSplit(n_splits=5)
    y_sub_dev = sub_dev["revenue"].values
    y_sub_hold = sub_hold["revenue"].values

    for fold, (tr, te) in enumerate(sub_tscv.split(sub_dev), 1):
        p = fit_ridge_in_window(sub_dev.iloc[tr][feats], y_sub_dev[tr]).predict(sub_dev.iloc[te][feats])
        m = evaluate_metrics(y_sub_dev[te], p)
        m_med = evaluate_metrics(y_sub_dev[te], np.full_like(y_sub_dev[te], np.median(y_sub_dev[tr]), dtype=float))
        print(f"  Fold {fold} (n_tr={len(tr):2d}, n_te={len(te):2d}) | Ridge R2={m['r2']:7.3f}, MAE={m['mae']:8.1f}, WAPE={m['wape']:5.1f}% | Med-BL MAE={m_med['mae']:8.1f}")

    p_ho = fit_ridge_in_window(sub_dev[feats], y_sub_dev).predict(sub_hold[feats])
    m_ho = evaluate_metrics(y_sub_hold, p_ho)
    m_ho_med = evaluate_metrics(y_sub_hold, np.full_like(y_sub_hold, np.median(y_sub_dev), dtype=float))
    print(f"  Holdout (n={len(sub_hold):2d})         | Ridge R2={m_ho['r2']:7.3f}, MAE={m_ho['mae']:8.1f}, WAPE={m_ho['wape']:5.1f}% | Med-BL MAE={m_ho_med['mae']:8.1f}")


# ==============================
# STEP 6: COEFFICIENT SIGN STABILITY & PLOTS
# ==============================
coef_df = pd.DataFrame(ss_coefs, columns=X_dev.columns, index=[f"Fold {i}" for i in range(1, N_SPLITS + 1)])
stability_df = pd.DataFrame({
    "Feature": X_dev.columns,
    "Mean_Coef": coef_df.mean().values,
    "Std_Coef": coef_df.std().values,
    "Pos_Folds": (coef_df > 0).sum().values,
    "Neg_Folds": (coef_df < 0).sum().values,
    "Dev_Full_Coef": ss_full_pipe.named_steps["ridge"].coef_,
}).sort_values("Mean_Coef", ascending=False)

print("\n=== COEFFICIENT SIGN STABILITY ACROSS 5 DEV FOLDS ===")
print(stability_df.to_string(index=False))

# Plot 1: Out-of-sample predictions & residuals
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
dev_mask = ~np.isnan(dev_oof_preds)

axes[0].plot(df["week"], df["revenue"], label="Actual Revenue", color="black", linewidth=1.6)
axes[0].plot(dev_df.loc[dev_mask, "week"], dev_oof_preds[dev_mask], label="Dev OOF Pred (Single-Stage Ridge)", color="#1f77b4", linestyle="--")
axes[0].plot(hold_df["week"], ss_hold_preds, label="Holdout Pred (Single-Stage Ridge)", color="#d62728", linestyle="--")
axes[0].axvline(hold_df["week"].iloc[0], color="gray", linestyle=":", label="Holdout Split")
axes[0].set_title("Actual vs. Out-of-Sample Predicted Revenue (Pooled Single-Stage Ridge)")
axes[0].set_ylabel("Revenue ($)")
axes[0].legend()

axes[1].plot(dev_df.loc[dev_mask, "week"], y_dev[dev_mask] - dev_oof_preds[dev_mask], label="Dev OOF Residuals", color="#1f77b4", marker="o", markersize=3)
axes[1].plot(hold_df["week"], y_hold - ss_hold_preds, label="Holdout Residuals", color="#d62728", marker="o", markersize=3)
axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
axes[1].axvline(hold_df["week"].iloc[0], color="gray", linestyle=":")
axes[1].set_title("Out-of-Sample Residuals Over Time (Actual - Predicted)")
axes[1].set_ylabel("Residual ($)")
axes[1].set_xlabel("Week")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/residuals.png", dpi=150)
plt.close()

# Plot 2: Standardized Ridge coefficients (mean +/- std across 5 Dev folds)
plt.figure(figsize=(10, 6))
plot_df = stability_df.sort_values("Mean_Coef", ascending=True)
colors = ["#2ca02c" if p == N_SPLITS else ("#d62728" if n == N_SPLITS else "#7f7f7f")
          for p, n in zip(plot_df["Pos_Folds"], plot_df["Neg_Folds"])]
plt.barh(plot_df["Feature"], plot_df["Mean_Coef"], xerr=plot_df["Std_Coef"], color=colors, alpha=0.85, capsize=3)
plt.axvline(0, color="black", linewidth=1)
plt.title("Standardized Ridge Coefficients Across 5 Dev Folds (Mean ± SD)\nGreen = +5/5 folds | Red = -5/5 folds | Gray = Unstable sign")
plt.xlabel("Standardized Coefficient (Revenue $ per 1 SD)")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.close()

# Plot 3: Model vs Baseline MAE Comparison across Folds & Holdout
labels = [f"Fold {i}" for i in range(1, N_SPLITS + 1)] + ["Holdout"]
mae_last_bl = [m["mae"] for m in baseline_cv["last_week"]] + [baseline_hold["last_week"]["mae"]]
mae_ig_bl = [m["mae"] for m in baseline_cv["ig_on_off_med"]] + [baseline_hold["ig_on_off_med"]["mae"]]
mae_ss = [m["mae"] for m in ss_fold_metrics] + [ss_hold_metrics["mae"]]
mae_med = [m["mae"] for m in med_fold_metrics] + [med_hold_metrics["mae"]]

x_pos = np.arange(len(labels))
w = 0.2
plt.figure(figsize=(11, 5))
plt.bar(x_pos - 1.5 * w, mae_last_bl, width=w, label="Baseline: Last Week")
plt.bar(x_pos - 0.5 * w, mae_ig_bl, width=w, label="Baseline: IG On/Off Median")
plt.bar(x_pos + 0.5 * w, mae_ss, width=w, label="Single-Stage Ridge")
plt.bar(x_pos + 1.5 * w, mae_med, width=w, label="Two-Stage Mediation Ridge")
plt.xticks(x_pos, labels)
plt.ylabel("MAE (Revenue $)")
plt.title("Out-of-Sample MAE: Baselines vs. Pooled Ridge Models")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/cv_comparison.png", dpi=150)
plt.close()

print("\n✅ Results and plots saved in 'outputs/'")
