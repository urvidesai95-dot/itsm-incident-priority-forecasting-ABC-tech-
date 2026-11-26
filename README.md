# ABC Tech ITSM: Predicting High Priority Incidents and Forecasting Ticket Volume

**DataMites Project PM-PR-0012 | Category: ITSM – Machine Learning**

A machine learning project evaluating how ABC Tech can improve ITIL incident management by flagging high-priority tickets early and forecasting daily and weekly service desk volume.

---

## Business Problem
ABC Tech handles roughly 22,000 to 25,000 IT tickets annually with a mature ITIL process, yet customer satisfaction with incident management remains low. Based on available data, this project addresses two core objectives:
1. **High-Priority Incident Prediction (P1 & P2):** Rank incoming tickets at creation so the service desk can intervene before critical issues escalate.
2. **Incident Volume Forecasting:** Predict daily and weekly ticket arrivals to support proactive staffing and capacity planning.

*(Note: Two additional brief objectives—department auto-tagging and change/asset failure prediction—were assessed and ruled out due to missing assignment group fields and insufficient change history.)*

---

## Key Results at a Glance
* **Dataset Scope:** 46,606 total records, with **97.5% (~44,943 tickets)** concentrated between September/October 2013 and March 2014.
* **Priority Prediction (Temporal Hold-Out: Feb–Mar 2014):**
  * **Ensemble (One-Hot + Native Categorical `HistGradientBoostingClassifier`):** Achieved **0.935 ROC-AUC** and **0.340 PR-AUC** (vs. `0.012` random baseline).
  * **Operational Impact:** Reviewing the top **2% of scored tickets (~32 tickets/week)** catches **58% (91 of 158)** of serious incidents, with roughly **1 in 3 flags (34%)** being genuine P1/P2 tickets.
* **Volume Forecasting (28-Day Hold-Out):**
  * **Holt-Winters Exponential Smoothing** outperformed SARIMA and Seasonal Naive baselines, achieving a **12.2% WAPE** (~26.2 tickets/day MAE) and predicting the **4-week total within 2.9%**.

---

## Repository Structure
```text
├── abc_tech_itsm_v2.ipynb   # Main analysis, cleaning, modeling, and forecasting notebook
├── itsm_incidents.csv       # Raw dataset exported from MySQL (not tracked in repo)
└── README.md                # Project documentation
```

---

## Methodology & Findings

### 1. Data Cleaning & Exploratory Analysis
* **Timeframe Filtering:** Sparse pre-September 2013 records (legacy tickets closed during the main window) were excluded from modeling.
* **Leakage Prevention:** `Impact` and `Urgency` (which deterministically define `Priority` in the ITIL matrix) as well as post-triage fields (`No_of_Reassignments`, `Handle_Time_hrs`, `Closure_Code`, `KB_number`) were excluded from model features.
* **Corrupted Fields:** Recomputed `handle_hrs` directly from `Open_Time` and `Resolved_Time`/`Close_Time` due to decimal-comma export corruption in the raw `Handle_Time_hrs` column.
* **Risk Concentration:** `networkcomponents` (22.2%) and `computer` (12.0%) produce P1/P2 incidents at roughly 20–35x the rate of `application` tickets (0.62%).

### 2. Model 1: High-Priority Ticket Prediction
* **Features Used (Available at Ticket Creation):** `CI_Cat`, `CI_Subcat`, `Category`, `WBS`, `hour`, and `dow` (day of week).
* **Validation Strategy:** Evaluated via 5-fold Stratified Cross-Validation and a strict temporal split (trained prior to Feb 1, 2014; tested on Feb–Mar 2014).
* **Feature Importance & Negative Results:** Permutation importance showed `WBS` carries the strongest predictive signal. Historical rolling rate and volume features per CI/WBS were tested without leakage and dropped because they degraded future test PR-AUC.

#### Model Performance Comparison (Feb–Mar 2014 Test Set)

| Model | CV PR-AUC | CV ROC-AUC | Future Test PR-AUC | Future Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.391 | 0.937 | 0.281 | 0.902 |
| Random Forest | 0.415 | 0.947 | 0.309 | 0.931 |
| Gradient Boosting (One-Hot) | 0.425 | 0.944 | 0.329 | 0.933 |
| Gradient Boosting (Native Cat) | 0.422 | 0.935 | 0.361 | 0.901 |
| **Ensemble (Both Boosters)** | **0.433** | **0.949** | **0.340** | **0.935** |

#### Service Desk Workload Trade-Offs (Test Period)

| Alert Threshold | Reviews / Week | Serious Tickets Caught | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: |
| Top 0.5% | 8 | 33 of 158 | 21% | 50% |
| Top 1.0% | 16 | 64 of 158 | 41% | 48% |
| **Top 2.0% (Recommended)** | **32** | **91 of 158** | **58%** | **34%** |
| Top 3.0% | 48 | 94 of 158 | 59% | 24% |
| Top 5.0% | 80 | 119 of 158 | 75% | 18% |

### 3. Model 2: Incident Volume Forecasting
* **Time Series Setup:** Aggregated 182 daily ticket counts (`2013-10-01` to `2014-03-31`) to capture strong weekday/weekend seasonality, holding out the final 28 days for evaluation.
* **28-Day Hold-Out Comparison:**
  * **Holt-Winters (Additive, Damped Trend, 7-day Seasonality):** `26.24` MAE | `0.122` WAPE | `2.9%` 4-week total error
  * **Seasonal Naive:** `28.25` MAE | `0.131` WAPE | `6.0%` 4-week total error
  * **SARIMA `(1,0,1)(1,1,1,7)`:** `35.66` MAE | `0.165` WAPE | `15.2%` 4-week total error

---

## Getting Started

### Prerequisites
* Python 3.10+ (tested on Python 3.13)
* Core libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`

### Installation & Usage
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd abc-tech-itsm-ml
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn statsmodels jupyter
   ```
3. Update the `DATA` file path in cell 2 of the notebook to point to your local copy of `itsm_incidents.csv`:
   ```python
   DATA = "path/to/itsm_incidents.csv"
   ```
4. Launch Jupyter and run all cells:
   ```bash
   jupyter notebook
   ```

---

## Limitations & Recommendations
* **Use as a Triage Aid:** Because P1/P2 tickets represent only ~1.55% of volume, the classifier should highlight high-risk tickets for rapid human review rather than trigger automated escalations.
* **Target Preventive Maintenance:** Focus infrastructure reliability efforts on `computer` and `networkcomponents` CIs.
* **Data Collection Improvements:** Capturing free-text ticket descriptions, assignment groups, and a full 12+ months of continuous ticket history will enable NLP features, department routing, and annual seasonality modeling.

