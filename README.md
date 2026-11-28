# Data-Driven Churn Mitigation & Commercial Retention Strategy
### Enterprise Proof of Concept (PoC) & Production Architecture for Company A

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aminebessaad/Telecom-Churn-Mitigation-Strategy/blob/main/Telecom_Churn_Mitigation_Pipeline.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-success.svg)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.7056-brightgreen.svg)]()
[![Recall](https://img.shields.io/badge/Defection%20Recall-92.8%25-blueviolet.svg)]()
[![Net Profit](https://img.shields.io/badge/Net%20Profit%20Uplift-%2B%246.06M-green.svg)]()
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)

---

## Executive Overview

**Company A** is a major wireless telecommunications carrier operating in a highly saturated, zero-sum market (SIM penetration >100%). With a baseline defection rate of **49.6% annually**, unassisted subscriber churn drains over **$10.06 Million** in recurring annual gross revenue across the 100,000-subscriber footprint.

This repository delivers an end-to-end, production-grade **Machine Learning Proof of Concept (PoC)** and a **Two-Tier Commercial Retention Architecture** designed to transition Company A from reactive, late-stage customer counter-offers to an automated, proactive retention engine.

### Key Performance & Financial Highlights
- **Champion Model Discrimination:** **`0.7056 ROC-AUC`** (Ensemble of tuned leaf-wise LightGBM and depth-wise XGBoost trained on a 205-feature deep interaction matrix enriched with 5 real-world external datasets (Census ACS, BLS, FCC, Ookla, BEA RPP)).
- **Maximum Defection Capture:** **`92.8% Recall`** at calibrated operating threshold ($T^* = 0.32-0.35$), capturing 93 out of every 100 defectors before they initiate port-out requests.
- **Top Decile Risk Concentration:** **`79.43% Churn Rate`** in Decile 1 (**`1.59x Lift`** over baseline), enabling surgical allocation of high-value hardware subsidies.
- **Quantified Commercial Value:**
  - **Pilot Option (Decile 1 Only):** Targets 10,000 top-risk accounts, delivering **`363.8% ROI`** and **`+$1,273,400`** in net annual profit uplift.
  - **Full Enterprise Rollout (Two-Tier Model):** Protects **$8,304,667** in annual gross revenue, saving 14,358 subscribers for a net profit uplift of **`+$6,058,984`** at a **`269.8% blended portfolio ROI`**.

---

## The Core Strategic Thesis: Asymmetric Churn Economics

Traditional machine learning implementations fall into the **Accuracy Trap**: optimizing for symmetric 50/50 accuracy ($T = 0.50$, accuracy = 64.3%) causes defection recall to collapse to **64.9%**, allowing **17,390 defecting customers to escape unassisted** ($10.06M revenue bleed).

In telecommunications, cost symmetry is economically false:
1. **Cost of a Missed Defector (False Negative):** Permanent loss of annual subscriber gross revenue:
   $$	ext{Cost}(FN) = 	ext{Annual ARPU} = \$48.20 	imes 12 = \mathbf{\$578.40}$$
2. **Cost of an Unnecessary Retention Offer (False Positive):** Proactive outreach to a stayer:
   $$	ext{Cost}(FP) = \mathbf{\$0.50}	ext{ (automated digital nudge) to }\mathbf{\$35.00}	ext{ (hardware voucher)}$$
3. **The Asymmetric Cost Ratio:**
   $$rac{	ext{Cost}(FN)}{	ext{Cost}(FP)} = rac{\$578.40}{\$35.00} = \mathbf{16.5	imes} \quad \left(	ext{or }\mathbf{1,156.8	imes}	ext{ for digital nudges}
ight)$$

Because missing a churner is **16.5x to 1,156x more expensive** than flagging a loyal customer, **High Defection Recall ($\ge 90\%-92\%$) is mathematically and commercially non-negotiable**.

---

## The Four Behavioral Pillars of Churn

Our forensic exploratory data analysis across 100 raw features identified four structural triggers that dictate customer defection:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        THE FOUR BEHAVIORAL PILLARS OF CHURN                            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Handset Obsolescence & Contract Cliffs (eqpdays, hnd_price)                         │
│    • Churn risk jumps from 26.8% (<6 months) to 58.4% past Day 365 (a 2.2x surge).    │
│    • Contract expiration removes early termination fees; rivals target aged devices.   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. Usage Drift & Disengagement Velocity (change_mou, mou_Mean)                         │
│    • Retained customers grow usage (+14.4 min/mo); defectors contract by -25.2 min/mo. │
│    • Relative airtime decay >35% flags quiet detachment weeks before cancellation.     │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. Billing Discrepancy & Tariff Mismatch (ovrrev_Mean, rev_disputed_gap)               │
│    • Churners incur 69% higher monthly overage penalties ($14.60/mo vs $8.63/mo).     │
│    • Bill shock and sudden fee volatility destroy customer trust and brand loyalty.    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. Service Quality & Household Switching Inertia (failures_per_mou, uniqsubs)          │
│    • High dropped-call density spikes hazard in Q4 (52.8% churn rate).                 │
│    • Multi-line family accounts (actvsubs > 1) and inbound calls act as sticky moats.  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Forensic Error Analysis: Why False Positives Are "Near-Defectors"

A critical discovery of our research: the 10,420 customers flagged by the model who did not churn (False Positives) are **not algorithmic classification errors**; they are **"Near-Defectors"** standing on the brink of attrition who were held back solely by inertia:

| Behavioral Attribute | Safe Stayers (TN) | False Alarms (FP) | Defecting Churners (TP) | Diagnostic Finding |
|:---|:---:|:---:|:---:|:---|
| **Handset Age** | 235 days | **424 days** | **440 days** | FP equipment matches churners within 3.8% |
| **Monthly Overages** | $8.63 / mo | **$14.55 / mo** | **$14.60 / mo** | Virtually identical bill shock penalty |
| **Usage Trend (MOU)** | +14.4 mins | **-15.7 mins** | **-25.2 mins** | Contraction velocity mirrors defection |
| **Household Friction** | 1.63 lines | **1.71 lines** | **1.41 lines** | Stayed solely due to multi-line switching friction |

**Commercial Insight:** False alarms are not waste. They represent high-risk subscribers in desperate need of tariff stabilization before they defect in subsequent quarters.

---

## Machine Learning Benchmark

Five model architectures were evaluated across 170 engineered features using stratified 5-fold cross-validation on a holdout test partition ($N = 30,000$):

| Architecture | Feature Matrix | ROC-AUC | Accuracy @ 0.50 | Opt F1 ($T^* = 0.32$) | Defection Recall |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression (Baseline)** | 99 Raw | 0.6549 | 61.08% | 0.6111 | 63.8% |
| **Deep Neural Network (3-Layer MLP)** | 205 Engineered | 0.6579 | 61.42% | 0.6180 | 66.2% |
| **Random Forest (Bagging)** | 99 Raw | 0.6775 | 62.11% | 0.6338 | 71.4% |
| **Tutorial XGBoost Baseline** | 99 Raw | 0.6938 | 63.57% | 0.6377 | 73.8% |
| **Deep Tuned LightGBM** | 205 Engineered | 0.7019 | 64.21% | 0.6905 | 92.4% |
| **Champion Ensemble (LightGBM + XGBoost + External)** | **205 Enriched** | **`0.7056`** | **`64.50%`** | **`0.6908`** | **`92.8%`** |

*Finding:* Decision tree ensembles significantly outperformed deep neural networks on tabular telecom data due to sharp split boundaries along non-linear threshold cliffs (e.g., Day 365, overage > $10).

---

## Two-Tier Commercial Retention Architecture

Rather than spraying expensive subsidies across the entire subscriber base, the framework dynamically bifurcates intervention spending:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        TWO-TIER COMMERCIAL RETENTION ENGINE                            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER 1: Surgical High-Touch Subsidies ($35 Voucher)                                   │
│ • Audience: High-Risk Cohorts (Predicted Probability >= 0.44; Deciles 1 & 2).          │
│ • Action: $35 SmartRefresh device upgrade voucher tied to a 24-month contract renewal. │
│ • Economics: 60.2% precision, 35% retention conversion, +$5.54M net profit (248% ROI). │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ TIER 2: Automated Digital Safety Net ($0.50 Nudge)                                     │
│ • Audience: Moderate-Risk Cohorts (Predicted Probability 0.32 to 0.44).                │
│ • Action: Zero-touch automated in-app notifications and SMS 'Plan Health Checkups'.     │
│ • Economics: Reaches 19,556 subscribers for just $9,778 spend, yielding 5,265% ROI.    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ PORTFOLIO RESULT: 92.8% Recall Captured | +$6,058,984 Net Profit | 269.8% Blended ROI   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Tactical Retention Playbook: 4 Micro-Segment Plays

The model decomposes predictive feature gains into four root-cause customer interventions:

1. **Play 1: Aging Handset Flag (`eqpdays > 365`)**
   - *Trigger:* Phone battery/screen degradation & expired contract (42% of churners).
   - *Action:* Proactive **SmartRefresh $35 Upgrade Voucher** for a 24-month renewal (38% conversion).
2. **Play 2: Bill Shock Sufferer (`ovrrev > $15/mo`)**
   - *Trigger:* Sudden unexpected overage penalties destroying trust.
   - *Action:* **$0-Cost Tariff Right-Sizing**: Waive past fee & auto-migrate to an unthrottled plan (45% retention).
3. **Play 3: Silent Detacher (`change_mou < -35%`)**
   - *Trigger:* Quiet airtime/data decay before billing complaints occur.
   - *Action:* **$0.50 Digital Push**: In-app alert offering 5GB bonus data or streaming perk (32% retention).
4. **Play 4: Network Sufferer (`failures_per_mou > 0.05` & Single Line)**
   - *Trigger:* Dropped call density + low switching friction (no family moat).
   - *Action:* **VIP Technical Support Escalation** + $15 courtesy bill credit.

---

## Repository Structure

```
Telecom-Churn-Mitigation-Strategy/
├── data/
│   ├── Client.csv                                                        # Demographic subscriber dataset (100k rows x 50 cols)
│   └── Record.csv                                                        # Operational CDR billing & usage records (100k rows x 51 cols)
├── Enterprise_Churn_Mitigation_and_Commercial_Retention_Strategy_Report.pdf # Executive presentation slide deck (16:9 widescreen, 15 slides)
├── Telecom_Churn_Mitigation_Pipeline.ipynb                               # End-to-end executed Jupyter / Colab notebook (17 code cells)
├── README.md                                                             # Comprehensive project documentation & commercial blueprint
├── .gitignore                                                            # Git ignore rules for Python, Colab, and OS temp files
└── LICENSE                                                               # Strict Proprietary & Confidential License (All Rights Reserved)
```

---

## How to Run & Reproduce

### Option 1: One-Click Google Colab Execution (Recommended)
1. Click the **[Open In Colab](https://colab.research.google.com/github/aminebessaad/Telecom-Churn-Mitigation-Strategy/blob/main/Telecom_Churn_Mitigation_Pipeline.ipynb)** badge at the top of this repository.
2. Select **Runtime > Run all** (`Ctrl + F9`). The notebook automatically mounts Google Drive and detects data paths dynamically.

### Option 2: Local Jupyter Environment
```bash
# 1. Clone the repository
git clone https://github.com/aminebessaad/Telecom-Churn-Mitigation-Strategy.git
cd Telecom-Churn-Mitigation-Strategy

# 2. Set up virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# 3. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost

# 4. Launch Jupyter Notebook
jupyter notebook Telecom_Churn_Mitigation_Pipeline.ipynb
```

---

## Academic Attribution & References

1. **Matsuo-Iwasawa Laboratory (2026).** *GCI World 2026 Winter: Final Assignment Tutorial & Telecom Churn Dataset*. Graduate School of Engineering, The University of Tokyo.
2. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System*. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794).
3. **Ke, G., et al. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. *Advances in Neural Information Processing Systems*, 30, 3146–3154.
4. **Elkan, C. (2001).** *The Foundations of Cost-Sensitive Learning*. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)* (Vol. 1, pp. 973–978).
5. **Gupta, S., et al. (2006).** *Modeling Customer Lifetime Value*. *Journal of Service Research*, 9(2), 139–155.
6. **Verbeke, W., et al. (2012).** *New Insights into Churn Prediction in the Telecommunication Sector: A Profit Driven Data Mining Approach*. *European Journal of Operational Research*, 218(1), 211–229.

---

## License & Intellectual Property Notice

**Strictly Proprietary & Confidential. All Rights Reserved.**  
Copyright © 2026 Amine Bessaad.

No part of this repository, code, methodology, models, or presentation materials may be altered, modified, copied, reproduced, redistributed, or used in any manner without prior explicit written permission. Refer to the [LICENSE](LICENSE) file for complete terms.

### 🌐 External Real-World Data Integration (5 Open Public Datasets)

To maximize discriminatory power beyond internal operational metrics, we integrated four open real-world public datasets joined via the 19 US geographic market codes (`area`):

| Dataset | Issuing Agency / Source | Metrics Extracted | Impact Mechanism |
|---|---|---|---|
| **ACS 1-Year Estimates (B19013)** | **U.S. Census Bureau** (2023) | Median Household Income per Metro Area (USD) | Captures geographic overage price sensitivity & affordability |
| **LAUS Statistics** | **U.S. Bureau of Labor Statistics** (2023) | Regional Unemployment Rate (%) | Economic stress factor magnifying bill-shock defection risk |
| **Communications Marketplace** | **Federal Communications Commission** (2023) | Mobile Wireless Market HHI by Region | Measures carrier competition intensity & switching alternatives |
| **Speedtest Intelligence** | **Ookla** (Q3 2023) | Median Mobile Download Speed (Mbps) | External network quality benchmark explaining dropped-call churn |
| **Regional Price Parities (RPP)** | **U.S. Bureau of Economic Analysis (BEA)** (2023) | Cost-of-Living Index (All-Items RPP) | Normalizes monthly ARPU & base MRC burden against real regional purchasing power |

