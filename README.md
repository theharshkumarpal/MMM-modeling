# Marketing Mix Modeling (MMM) — Weekly Dataset Analysis

**Bottom line:** **No pooled Ridge model beats the "last week" baseline on MAE, in 5-fold cross-validation (`$59,232` vs `$48,137`) or on the 17-week holdout (`$64,470` vs `$34,679`).** An even simpler **Instagram on/off median** baseline achieves `MAE = $35,186` in CV and `$32,311` on the holdout.

> **Evaluation disclosure:** The 17-week holdout (`2025-05-18` to `2025-09-07`) results were already seen in an earlier iteration of this project. Nothing in this revision was chosen using the holdout, and it should be treated as a post-hoc check rather than a blind test set.

---

## Overview & Setup
This repository evaluates 104 weekly observations (`2023-09-17` to `2025-09-07`) in `MMM Weekly.csv` using a leakage-free `sklearn.pipeline.Pipeline` (`StandardScaler` + inner-CV `RidgeCV`) on the first 87 weeks (5-fold `TimeSeriesSplit`) and the final 17 weeks as a holdout. Both `mmm_model.py` and `mmm_model.ipynb` implement the exact same logic.

```bash
git clone https://github.com/theharshkumarpal/MMM-modeling.git
cd MMM-modeling
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 mmm_model.py
```

---

## 1. Data Investigation (Evidence Before Modeling)
- **Two extreme revenue regimes tied to `instagram_spend > 0`:**
  - **Instagram ON (`n = 41` weeks):** `mean = $123,314`, `median = $83,124`, `max = $398,454`. Alternates with off-weeks in 1–11 week bursts throughout the 2 years (not a single launch window).
  - **Instagram OFF (`n = 63` weeks):** `mean = $726`, `median = $744`, `max = $1,771`.
- **8 weeks with `revenue == $1.00`:**
  - All 8 occur at the highest prices in the dataset (`average_price` between `$109.77` and `$113.38`), even on 6 weeks where `instagram_spend` is `$2,263–$2,892`.
  - Within both regimes, `revenue` is strongly negatively correlated with `average_price` (`r = -0.892` when Instagram is ON; `r = -0.906` when OFF).
  - *Hypothesis:* The `$1.00` values are a hard lower-bound clamp (e.g., `max(1.0, revenue)`) in a synthetic data generator or ETL pipeline whenever high price pushes simulated revenue below `$1`, rather than random missing-value placeholders.
- **`social_followers` step-change:** Exactly `0` for the first 26 weeks (`2023-09-17` to `2024-03-10`), then jumps by `+51,091` on `2024-03-17` and grows by `mean = +1,200/week` (`min = +246`, `max = +2,189`).
- **Synthetic-like marginals:** `average_price` (`mean = 99.96, std = 6.50, skew = 0.10`) and `emails_send` (`mean = 120,691, std = 25,158, skew = 0.15`) look approximately Gaussian.
- **What must be confirmed about the data's source:** Whether `MMM Weekly.csv` is synthetic/simulated or real business data—specifically: (1) why `revenue` clamps at `$1.00` when `average_price >= ~110`, (2) why `instagram_spend > 0` coincides with a ~170x revenue jump, and (3) why `social_followers` starts at `51,091` in week 26. No rows were deleted.

---

## 2. Baselines vs. Pooled Ridge Models (Revenue Units)

### Development CV (5-Fold `TimeSeriesSplit`, Weeks 1–87)
| Model / Baseline | Fold 1 R² | Fold 2 R² | Fold 3 R² | Fold 4 R² | Fold 5 R² | Mean MAE ($) | Mean WAPE |
|---|---|---|---|---|---|---|---|
| Baseline: `train_mean` | -4.712 | -0.020 | -0.166 | -0.817 | -0.116 | 74,640 | 306.4% |
| Baseline: `last_week` | -8.221 | -1.264 | -1.184 | 0.473 | -0.337 | 48,137 | 198.3% |
| Baseline: `ma_4w` | -8.107 | -0.274 | -0.529 | 0.323 | -0.846 | 58,842 | 255.7% |
| **Baseline: `ig_on_off_med`** | **0.887** | **0.302** | **0.348** | **-0.249** | **0.543** | **35,186** | **72.3%** |
| Single-Stage Ridge (`+ zero_ind`) | -14.434 | 0.446 | 0.244 | 0.381 | 0.408 | 59,232 | 319.8% |
| Two-Stage Mediation Ridge | -3.147 | 0.214 | 0.356 | 0.405 | 0.392 | 55,168 | 247.8% |

### 17-Week Holdout (`2025-05-18` to `2025-09-07`)
| Model / Baseline | Holdout R² | Holdout MAE ($) | Holdout WAPE |
|---|---|---|---|
| **Baseline: `ig_on_off_med`** | **0.275** | **32,311** | **94.6%** |
| Baseline: `last_week` | -0.024 | 34,679 | 101.6% |
| Baseline: `ma_4w` | -0.198 | 38,371 | 112.4% |
| Baseline: `train_mean` | -0.095 | 50,072 | 146.6% |
| Single-Stage Ridge (`+ zero_ind`) | -0.510 | 64,470 | 188.8% |
| Two-Stage Mediation Ridge | -0.738 | 70,696 | 207.0% |

*Hypotheses for why pooled Ridge fails:*
- **Fold 1 (`R² = -14.434`):** *Hypothesis:* With only 17 training rows, `social_followers == 0` everywhere in training, and Q4 spikes (`$398k`) in training vs. low spring revenue (`$9k` mean) in test, Ridge under-regularizes (`alpha = 1.21`) and extrapolates wildly when `social_followers` jumps to `51k+`.
- **Holdout (`R² = -0.510`):** *Hypothesis:* A single linear model must bridge a 170x regime gap (`$726` vs `$123k`), causing large errors on off-weeks, while `social_followers` extrapolates above its training maximum (`143k` vs `120k`) during a lower-revenue summer (`$71k` mean on IG-on weeks vs `$136k` in training).

---

## 3. Feature Selection (Revision Made After Earlier Results)
**Pre-committed rule (stated before comparing variants):** Select the single variant with the lowest **Mean 5-Fold Dev CV MAE** across all 5 folds (including Fold 1).

| Variant | Dev Mean R² | Dev Mean MAE ($) | Dev Mean WAPE |
|---|---|---|---|
| Base Pipeline (`log1p` spend, raw `y`) | -2.810 | 61,406 | 331.3% |
| `+ log1p(revenue)` target | -16,069.572 | 479,438 | 5,108.4% |
| `+ geometric adstock (λ=0.3)` | -1.640 | 62,693 | 281.7% |
| `+ Hill saturation (s=1.0)` | -2.673 | 60,560 | 326.8% |
| `+ trend & seasonality` | -2.759 | 68,455 | 337.6% |
| **`+ zero-spend indicators` (Selected)** | **-2.591** | **59,232** | **319.8%** |

---

## 4. Two-Part Modelling (Instagram-ON vs. Instagram-OFF)
Modeling the two regimes separately (still without tuning on the holdout):
- **Instagram-ON (`n = 41` total: `33` Dev, `8` Holdout):**
  - Dev CV (`n_tr = 8, 13, 18, 23, 28`, `n_te = 5`): Ridge R² = `[-0.262, 0.778, 0.900, -0.120, 0.788]`, MAE = `$18,230–$97,759`, WAPE = `19.6%–52.6%` (beats subgroup median baseline on every fold).
  - Holdout (`n = 8`): `R² = 0.619`, `MAE = $29,926`, `WAPE = 41.9%` (vs. median baseline `MAE = $68,153`).
  - **Sample size caveat:** `n = 41` (`8–28` training rows in CV for 14 features) is **too small** to reliably estimate individual channel coefficients.
- **Instagram-OFF (`n = 63` total: `54` Dev, `9` Holdout):**
  - Dev CV (`n_tr = 9–45`, `n_te = 9`): Ridge R² = `[0.781, 0.860, 0.541, 0.716, 0.952]`, MAE = `$90–$222`, WAPE = `13.5%–39.4%`.
  - Holdout (`n = 9`): `R² = 0.648`, `MAE = $112`, `WAPE = 10.6%` (vs. median baseline `MAE = $452`).

---

## 5. Two-Stage Causal Mediation Analysis

```mermaid
flowchart LR
    SD["Social & Display (FB, TikTok, IG, Snap, Followers)"] -->|"Stage (a)"| G["Google Spend"]
    SD -->|"Direct Path"| R["Revenue"]
    G -->|"Stage (b)"| R
    D["Direct Drivers (Price, Promotions, Email, SMS)"] --> R
```

- Stage (a) predicts `log1p(google_spend)` from social/display channels using out-of-fold predictions; Stage (b) predicts `revenue` from `google_spend_hat_log` + direct drivers.
- **Result:** Stage (a) achieves **negative R² in every fold (`[-4.586, -1.269, -0.043, -0.175, -0.087]`) and on the holdout (`-0.184`)**. This dataset does not support the hypothesis that social spend drives Google spend or that Google mediates revenue.
- **Causal limitations:** Observational weekly data without randomization or instruments cannot rule out unmeasured confounding (e.g., launching Instagram campaigns during planned high-demand weeks) or reverse causality.

---

## 6. Coefficient Sign Stability (Pooled Single-Stage Ridge, 5 Dev Folds)
- **Consistently Positive (`+5/5`):** `instagram_spend_log`, `instagram_spend_active`, `sms_send`, `snapchat_spend_active`
- **Consistently Negative (`-5/5`):** `average_price`, `tiktok_spend_log`, `tiktok_spend_active`
- **Unstable (sign flips):** `facebook_spend_log` (`+1/-4`), `google_spend_log` (`+1/-4`), `promotions` (`+1/-4`), `emails_send` (`+2/-3`), `social_followers` (`+2/-2/0:1`)

![Residuals](./outputs/residuals.png)
![Feature Importance](./outputs/feature_importance.png)
![CV Comparison](./outputs/cv_comparison.png)

---

## Author
- Harsh Kumar Pal
