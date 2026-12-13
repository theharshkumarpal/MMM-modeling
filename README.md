# Marketing Mix Modeling (MMM) — Weekly Dataset Analysis

## Overview
This repository models 2 years of weekly marketing and revenue data (`MMM Weekly.csv`, 104 weeks from `2023-09-17` to `2025-09-07`) using a leakage-free time-series evaluation.

Rather than optimizing for in-sample fit, the pipeline is structured to be **honest and interview-defensible**:
- Strict chronological split: first **87 weeks** for 5-fold `TimeSeriesSplit` development CV, and the final **17 weeks** (`2025-05-18` to `2025-09-07`) held out untouched for final evaluation.
- All preprocessing (`StandardScaler`) and hyperparameter tuning (`RidgeCV` with inner `TimeSeriesSplit`) are inside `sklearn.pipeline.Pipeline` within each training window.
- Every model is compared against simple time-ordered baselines (`train_mean`, `last_week`, `ma_4w`) in **revenue units ($)**.

Implemented in both:
- **`mmm_model.py`** — reproducible end-to-end Python script
- **`mmm_model.ipynb`** — interactive notebook with the exact same pipeline and outputs

---

## Environment Setup & How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/theharshkumarpal/MMM-modeling.git
   cd MMM-modeling
   ```
2. **Create a virtual environment & install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Run the script or notebook**
   ```bash
   python3 mmm_model.py
   # or
   jupyter notebook mmm_model.ipynb
   ```

---

## Data Diagnostics (Why Naive MMM Fails Here)
- **Bimodal revenue distribution:** `min = $1.00` (8 weeks floored at `$1`), `median = $972.07`, `mean = $49,053.95`, `max = $398,453.53`.
  - When `instagram_spend > 0` (41 weeks), mean revenue is **`$123,314`** (median `$83,124`).
  - When `instagram_spend == 0` (63 weeks), mean revenue is **`$726`** (max `$1,771`).
- **Sparse channels:** `google_spend` (56.7% zeros), `tiktok_spend` (65.4% zeros), `instagram_spend` (60.6% zeros), `snapchat_spend` (60.6% zeros), `promotions` (78.8% zeros).
- **`social_followers` step-change:** `0` for the entire first 26 weeks (`2023-09-17` to `2024-03-10`), then jumps abruptly to `51,091` and grows linearly to `143,477`.
- **Why Fold 1 fails in `TimeSeriesSplit`:** Fold 1 trains on only 17 weeks (`2023-09-17` to `2024-01-14`, `mean = $71k`, `social_followers == 0` everywhere) and predicts on `2024-01-14` to `2024-04-21` where revenue drops sharply and `social_followers` jumps to `51k+`.

---

## One-at-a-Time Ablations (Dev CV Only, Holdout Untouched)

| Variant | Dev Mean R² | Folds 2–5 R² | Dev Mean MAE ($) | Decision |
|---|---|---|---|---|
| Base Pipeline (`log1p` spend, raw `y`) | -2.810 | `[0.303, 0.230, 0.344, 0.372]` | 61,406 | Baseline model |
| `+ log1p(revenue)` target | -16,069.572 | `[0.202, 0.242, -0.186, 0.091]` | 479,438 | Rejected (exponential blow-up in Fold 1) |
| `+ geometric adstock (λ=0.3)` | -1.640 | `[-0.017, 0.084, -0.073, 0.150]` | 62,693 | Rejected (hurts Folds 2–5 & MAE) |
| `+ Hill saturation (s=1.0)` | -2.673 | `[0.321, 0.241, 0.372, 0.390]` | 60,560 | Slight help; similar to `log1p` |
| `+ trend & seasonality` | -2.759 | `[-0.014, 0.205, -0.019, 0.166]` | 68,455 | Rejected (hurts Folds 2–5 & MAE) |
| **`+ zero-spend indicators`** | **-2.591** | **`[0.446, 0.244, 0.381, 0.408]`** | **59,232** | **Kept** (best Folds 2–5 R² & MAE) |

---

## Model vs. Baselines (Revenue Units)

### Development CV (5-Fold `TimeSeriesSplit` on Weeks 1–87)
| Model / Baseline | Fold 1 R² | Fold 2 R² | Fold 3 R² | Fold 4 R² | Fold 5 R² | Mean MAE ($) |
|---|---|---|---|---|---|---|
| Baseline: `train_mean` | -4.712 | -0.020 | -0.166 | -0.817 | -0.116 | 74,640 |
| Baseline: `last_week` | -8.221 | -1.264 | -1.184 | 0.473 | -0.337 | 48,137 |
| Baseline: `ma_4w` | -8.107 | -0.274 | -0.529 | 0.323 | -0.846 | 58,842 |
| Single-Stage Ridge (`+ zero_ind`) | -14.434 | 0.446 | 0.244 | 0.381 | 0.408 | 59,232 |
| Two-Stage Mediation Ridge | -3.147 | 0.214 | 0.356 | 0.405 | 0.392 | 55,168 |

### Final Holdout (Last 17 Weeks: `2025-05-18` to `2025-09-07`)
| Model / Baseline | Holdout R² | Holdout MAE ($) | Holdout MAPE (%) |
|---|---|---|---|
| Baseline: `last_week` | **-0.024** | **34,679** | 270,355% |
| Baseline: `train_mean` | -0.095 | 50,072 | 308,386% |
| Baseline: `ma_4w` | -0.198 | 38,371 | **212,374%** |
| Single-Stage Ridge (`+ zero_ind`) | -0.510 | 64,470 | 313,055% |
| Two-Stage Mediation Ridge | -0.738 | 70,696 | 373,073% |

> **Honest takeaway:** **Neither Ridge model beats the simple `last_week` or `train_mean` baselines on the 17-week final holdout.** While both models beat `train_mean` on Dev Folds 2–5 (`R² ≈ 0.21–0.45`), they over-predict during Summer 2025 when `social_followers` extrapolates above its training maximum (`143k` vs `120k`) and `instagram_spend > 0` weeks yield lower revenue (`$71k` vs `$136k` in training). Note that MAPE is extreme (`>200,000%`) across all models because 8 weeks have `revenue = $1.00`.

---

## Two-Stage Causal Mediation Analysis

```mermaid
flowchart LR
    SD["Social & Display (FB, TikTok, IG, Snap, Followers)"] -->|"Stage (a)"| G["Google Spend"]
    SD -->|"Direct Path"| R["Revenue"]
    G -->|"Stage (b)"| R
    D["Direct Drivers (Price, Promotions, Email, SMS)"] --> R
```

- **Implementation:** Stage (a) predicts `log1p(google_spend)` from social/display channels and generates **out-of-fold** predictions (`google_spend_hat_log`) inside each training window. Stage (b) predicts `revenue` from `google_spend_hat_log` plus the direct drivers.
- **Causal assumptions required:** (1) Sequential ignorability (no unmeasured confounders of Social/Display → Google, Social/Display → Revenue, or Google → Revenue); (2) Correct temporal ordering within the week; (3) No reverse causality (e.g., revenue targets driving ad budgets).
- **What the data actually shows:** Stage (a) achieves **negative R² in every fold and on the holdout** (`[-4.586, -1.269, -0.043, -0.175, -0.087]`, Holdout `-0.184`), and raw correlations between social channels and `google_spend` are between `-0.095` and `+0.145`. **This dataset does not support the hypothesis that social spend drives Google spend or that Google spend mediates revenue.**

---

## Coefficient Sign Stability (Across 5 Dev Folds)
- **Consistently Positive (`+5/5` folds):** `instagram_spend_log`, `instagram_spend_active`, `sms_send`, `snapchat_spend_active`
- **Consistently Negative (`-5/5` folds):** `average_price`, `tiktok_spend_log`, `tiktok_spend_active`
- **Unstable (sign flips across folds):** `facebook_spend_log` (`+1/-4`), `google_spend_log` (`+1/-4`), `promotions` (`+1/-4`), `emails_send` (`+2/-3`), `social_followers` (`+2/-2/0:1`)

---

## Diagnostic Plots
- **Out-of-Sample Predictions & Residuals**
  ![Residuals](./outputs/residuals.png)
- **Standardized Ridge Coefficients & Sign Stability**
  ![Feature Importance](./outputs/feature_importance.png)
- **Baseline vs. Model MAE Comparison**
  ![CV Comparison](./outputs/cv_comparison.png)

---

## Limitations & What This Data Cannot Prove
1. **No causal proof:** Observational weekly spend without randomization, experiments, or instruments cannot rule out budget-setting confounders (e.g., launching Instagram campaigns during planned high-demand weeks).
2. **Small sample & regime shifts:** With `n = 104` weeks, 8 `$1` weeks, and a sudden `0 → 51,091` jump in `social_followers` at week 26, early folds and out-of-range extrapolations are unstable.
3. **Holdout underperformance:** No tested linear model outperforms `last_week` persistence on the 17-week Summer 2025 holdout.

---

## Author
- Harsh Kumar Pal
