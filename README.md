# Spotify User Churn Predictor
A machine learning project that predicts which Spotify users are likely to cancel 
their subscription, and estimates the business ROI of a retention campaign.
Built as part of a Business Analytics portfolio project.

---

## Project Overview
Customer churn is one of the most costly problems for subscription businesses. 
This project builds a Random Forest classifier to identify at-risk Spotify users 
before they cancel, enabling targeted retention campaigns that are cheaper than 
the revenue lost from churned customers.

---

## Dataset
- **Source:** Kaggle — Spotify Customer Churn Dataset
- **Size:** 8,000 rows, 24 features after encoding
- **Target variable:** `is_churned` (0 = active, 1 = churned)
- **Class distribution:** 74% active / 26% churned (imbalanced — addressed with SMOTE)

---

## Methodology
| Step | Decision | Rationale |
|---|---|---|
| Encoding | One Hot Encoding for 4 categorical columns | No natural ranking in gender, country, subscription type, device |
| Class imbalance | SMOTE applied to training data only | Test data must remain real for valid evaluation |
| Feature selection | Top 4 features by Gini importance | Removed noise, tripled recall vs full feature set |
| Decision threshold | Lowered from 50% → 30% | Maximised recall without meaningful precision loss |
| Primary metric | Recall over accuracy | Missing a churner costs revenue; false alarms cost $3 |

---

## Results
**Final Model: Random Forest, 4 Features, 30% Threshold**

| Metric | Value |
|---|---|
| Accuracy | 38.5% |
| Precision | 25.4% |
| Recall | 74.8% |

Confusion Matrix: TN=473 | FP=1,325 | FN=152 | TP=450

> Accuracy is intentionally low — the model is optimised to catch churners (recall),
> not to be correct on every prediction. A model predicting "stays" for every user
> would score 74.7% accuracy while catching 0% of churners.

---

## Top Churn Signals
Two complementary analyses were conducted to identify churn drivers:

**Model Feature Importance (Gini impurity)**
1. `listening_time` — most relied upon by the model to classify churners
2. `skip_rate` — second strongest model signal
3. `songs_played_per_day` — declining daily usage predicts churn
4. `age` — 4th strongest model signal; clear importance gap after this feature

**Raw Correlation with Churn**
- `skip_rate` showed the strongest direct correlation with churn in the raw data
- `listening_time` was the weakest among the top 4 on raw correlation but led on model importance
- Both analyses point to the same conclusion — disengaging users are the highest churn risk

---

## Business Recommendations

**Retention Campaign ROI (Base Case: 25% retention rate)**
- 1,775 users flagged per campaign cycle
- Campaign cost: $5,325 (at $3 per offer)
- Monthly revenue saved: $1,120 (112 customers retained × $10/month)
- Break-even: Month 5

| Retention Rate | Customers Saved | Break-even Month |
|---|---|---|
| 15% (pessimistic) | 68 | Month 8 |
| 25% (base case) | 112 | Month 5 |
| 40% (optimistic) | 180 | Month 3 |

**Key findings:**
- `skip_rate` is the strongest raw signal — users skipping frequently are actively 
  disengaging and should be the first trigger for re-engagement campaigns
- **26-35 year olds churn at the highest rate** — analysis suggests this is price-driven 
  rather than product dissatisfaction, as Spotify already delivers strong personalisation 
  for this group. Note: this is a non-linear pattern — correlation analysis alone would 
  miss it
- A **Workplace Group Plan** (modelled on the family plan) would reduce per-person cost, 
  target the highest-churning segment with a structural solution, and create switching 
  costs through colleague co-enrolment
- The campaign is ROI-positive under every realistic retention rate assumption — 
  break-even within 8 months in the worst case

---

## Limitations
- Dataset sourced from Kaggle — real Spotify data would include hundreds of richer behavioural signals
- Retention rate estimated from industry benchmarks (15–40%), not Spotify-specific data
- SMOTE balancing means training data is partially synthetic
- Precision ceiling of ~25% suggests the model needs richer features to reduce false positives
- Single train/test split used — cross-validation would strengthen reliability of results
- Correlation analysis captures linear relationships only — non-linear patterns such as 
  the 26-35 age group churn peak require segmented analysis to detect

---

## Tech Stack
- Python, Jupyter Notebook
- pandas, scikit-learn, imbalanced-learn (SMOTE)
- matplotlib

---

## How to Run
1. Clone this repository
2. Install dependencies: `pip install pandas scikit-learn imbalanced-learn matplotlib`
3. Open `spotify_churn_predictor.ipynb` in Jupyter Notebook
4. Run all cells in order
