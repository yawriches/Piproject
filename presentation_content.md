Predictive Sales Analytics for Pharmaceutical Intelligence

Machine Learning Approach to Forecasting Pharmaceutical Sales

Data Source: Daily Pharmaceutical Sales (2014 – 2019) • 8 ATC Drug Categories • 2,106 Daily Records

---

Presentation Outline

1. Problem Statement — Why this matters
2. Research Questions — What we set out to answer
3. Research Objectives — Main & specific goals
4. Dataset & Methodology — Data overview & pipeline
5. Exploratory Data Analysis — Trends, distributions, patterns

6. Predictive Modeling — Models & formulas used
7. Model Evaluation — Metrics & comparison
8. Business Insights — Product, seasonal & risk analysis
9. Recommendations — Actionable next steps
10. Conclusion — Summary & future work

---

01. Problem Statement

Pharmaceutical companies face significant challenges in accurately forecasting drug sales, 
leading to costly inventory imbalances, missed revenue opportunities, and supply chain inefficiencies. 
Without data-driven forecasting, decisions rely on intuition, resulting in overstocking 
(increased holding costs) or stockouts (lost sales and patient impact).

Key Challenges

- Demand volatility: Drug sales exhibit complex seasonal, weekly, and trend patterns that are difficult to predict manually.
- Multi-product complexity: Managing forecasts across 8 distinct ATC drug categories each with unique behavior.
- Historical pattern shifts: Year-over-year trends show declining volumes across all categories (10%–28% drops), requiring adaptive models.
- Data granularity: Daily sales data contains noise, zero-sales days, and high variance — demanding robust preprocessing.

---

02. Research Questions

Main Research Question

"How can machine learning and time series methods be applied to accurately forecast daily pharmaceutical 
sales across multiple drug categories, and what actionable business insights can be derived from the predictive models?"

Specific Research Questions

SRQ 1: What seasonal and temporal patterns exist in pharmaceutical sales data, and how do they vary across drug categories?  
SRQ 2: Which forecasting model (Baseline, SARIMA, Exponential Smoothing, Random Forest, XGBoost, LightGBM, or Ensemble) yields the best predictive accuracy for daily pharmaceutical sales?  
SRQ 3: What are the key features (lag values, rolling statistics, day-of-week, seasonality indices) that drive pharmaceutical sales predictions?  
SRQ 4: How do individual drug categories perform in terms of growth, market share, and volatility — and what strategic recommendations can be derived?  
SRQ 5: What is the effect of temporal features (month, quarter, weekend) on forecasting accuracy across different model types?

---

03. Research Objectives

Main Objective

To develop a robust, data-driven forecasting system for pharmaceutical sales that leverages 
machine learning and time series analysis to improve inventory management, reduce costs, and provide 
actionable business intelligence for strategic decision-making.

Key Success Criteria

| <20% | Target MAPE |
|------|-------------|
| Daily | Forecast Frequency |
| 8 | Drug Categories |
| 52 | Predictive Features |

Specific Objectives

Technical Objectives
- SO1: Develop and compare 11 different forecasting models including baseline, time series, machine learning, and ensemble approaches
- SO2: Engineer 52 predictive features including temporal, lag, rolling statistics, and seasonality indices
- SO3: Achieve forecast accuracy below 20% MAPE on aggregated daily sales
- SO4: Create an automated preprocessing pipeline that handles data quality issues and format transformation

Business Objectives
- SO5: Identify seasonal demand patterns to optimize inventory planning and reduce stockouts
- SO6: Analyze product portfolio performance using BCG matrix for strategic positioning
- SO7: Provide actionable recommendations for supply chain optimization and product management
- SO8: Create a decision support system for daily operational planning and strategic business insights

Research Contribution Objectives
- SO9: Demonstrate the effectiveness of hybrid modeling approaches (time series + ML) for pharmaceutical sales forecasting
- SO10: Develop a reproducible methodology that can be generalized to other pharmaceutical product categories

---

04. Dataset & Methodology

Dataset Overview

| 2,106 | Daily Records |
|-------|---------------|
| 8 | Drug Categories (ATC) |
| 5.5 Years | Jan 2014 – Oct 2019 |
| 16,848 | Total Observations (melted) |
| 106,576 | Total Units Sold |
| 52 | Engineered Features |

ATC Drug Categories in Dataset

| Code | Category | Total Units | Daily Avg | CV |
|------|----------|-------------|-----------|----|
| N02BE | Anilides (e.g., Paracetamol) | 44,995 | 22.3 | 0.27 |
| N05B | Anxiolytics (Benzodiazepines) | 17,591 | 8.7 | 0.61 |
| R03 | Anti-asthmatics (Inhalants) | 11,115 | 5.5 | 1.12 |
| M01AB | Anti-inflammatory (Acetic acid) | 10,198 | 5.1 | 0.55 |
| M01AE | Anti-inflammatory (Propionic acid) | 7,885 | 3.9 | 0.55 |
| N02BA | Salicylic acid (e.g., Aspirin) | 7,689 | 3.8 | 0.60 |
| R06 | Antihistamines | 5,937 | 2.9 | 0.83 |
| N05C | Hypnotics & Sedatives | 1,166 | 0.6 | 1.88 |

CV = Coefficient of Variation (Std / Mean). Higher CV indicates greater sales volatility.

Methodology & Pipeline

Raw CSV Data → CSV Adapter & Validation → Preprocessing & Cleaning → Feature Engineering → EDA & Visualization → Model Training → Evaluation & Comparison → Business Insights

Data Preprocessing
- Wide-to-long format transformation (8 drug columns melted)
- Outlier detection using IQR method (3×IQR bounds)
- Missing value imputation (median per drug category)
- Date feature extraction (year, quarter, month, day-of-week, weekend)
- Cyclical encoding for periodic features (sin/cos transformations)

Feature Engineering
- Lag features: 7, 14, 30, 90-day lags per drug
- Rolling statistics: 7/30/90-day mean, std, min, max
- Seasonality indices (monthly & quarterly)
- Year-over-year growth rates
- Market concentration (HHI index)
- Label encoding for categorical variables

Train/Test Split: 80% / 20% (chronological, no data leakage)

---

05. Exploratory Data Analysis

Overall Sales Trend

Key Finding: Total units sold = 106,576 over 2,015 days (avg 53/day). 
Sales show strong weekly cyclicity with notable peaks in winter months and troughs in summer. 
The 30-day moving average reveals a gradual downward trend from mid-2017 onward.

Time Series Decomposition

Additive decomposition reveals: (1) A declining trend component from ~2017, 
(2) Clear 30-day seasonal cycle, and (3) Substantial residual noise requiring robust modeling approaches.

Distribution Analysis

Units:
Right-skewed (skew=1.60), mean=6.61, median=4.00. 
Many zero/low sales days, particularly for N05C.

Implication:
The heavy right-skew and kurtosis (1.57) suggest non-normal distribution, 
favouring tree-based models over linear assumptions.

Product Performance Analysis

N02BE (Paracetamol/Anilides) dominates with 42% market share (44,995 total units).
N05C (Hypnotics) has the lowest volume but highest volatility (CV=1.88), making it hardest to forecast.

Correlation Analysis

Notable correlations: Month and quarter show expected correlation (r=0.96). 
Weekend indicator weakly negatively correlated with units. Seasonality index captures monthly demand variation.
Weak linear relationships overall suggest non-linear models may be more appropriate.

Seasonal Patterns

Monthly Seasonality Index

| Jan | 1.123 |
| Feb | 1.073 |
| Mar | 1.044 |
| Apr | 0.998 |
| May | 0.954 |
| Jun | 0.922 |
| Jul | 0.874 |
| Aug | 0.888 |
| Sep | 0.998 |
| Oct | 1.082 |
| Nov | 1.050 |
| Dec | 1.067 |

Peak: January (index 1.123)  
Trough: July (index 0.874)  
Winter months consistently outperform summer by ~25%.

Product Trends & Regional Heatmap

N02BE shows the strongest seasonal swings. All categories show declining trends post-2017. 
The heatmap confirms consistent winter peaks and summer troughs across the entire study period.

Product Portfolio Matrix (BCG)

BCG Classification (2018→2019)

| Stars | M01AB (Growth: -15.1%, Share: 10.1%) |
| Question Marks | N02BA, N05C, R06 |
| Cash Cows | N02BE, N05B, R03 |
| Dogs | M01AE |

Note: All categories show YoY decline (2018→2019), likely due to the truncated 2019 data (Jan–Oct only). 
BCG positions are relative within the portfolio.

---

06. Predictive Modeling

Models Implemented

| Category | Model | Description |
|----------|-------|-------------|
| Baseline | Naive Forecast | Last observed value carried forward: ŷt = yt-1 |
| Baseline | Seasonal Naive | Same value from previous cycle: ŷt = yt-s (s=7 days) |
| Baseline | Moving Average | Mean of last k observations: ŷt = (1/k) Σ yt-i, k=30 |
| Time Series | SARIMA | Seasonal ARIMA with auto-tuned (p,d,q)(P,D,Q,s) parameters |
| Time Series | Holt-Winters | Exponential Smoothing with trend + seasonality components |
| ML | Ridge Regression | L2-regularized linear regression (scaled features) |
| ML | Random Forest | Ensemble of 200 decision trees, max_depth=20 |
| ML | XGBoost | Gradient boosting, 500 trees, lr=0.05, max_depth=6 |
| ML | LightGBM | Histogram-based gradient boosting, 500 trees |
| Ensemble | Weighted Average | Inverse-error weighted combination of ML models |
| Ensemble | Stacking | Ridge meta-learner on base model predictions |

Key Formulas & Calculations

Mean Absolute Percentage Error (MAPE)
MAPE = (100/n) Σ |yi - ŷi| / |yi|  
Best result: 19.74% (Exp. Smoothing)

Root Mean Squared Error (RMSE)
RMSE = √[(1/n) Σ (yi - ŷi)²]  
Best result: 15.13 (Exp. Smoothing)

Mean Absolute Error (MAE)
MAE = (1/n) Σ |yi - ŷi|  
Best result: 11.56 (Exp. Smoothing)

R-Squared (Coefficient of Determination)
R² = 1 - [Σ(yi - ŷi)² / Σ(yi - ȳ)²]  
Best result (ML): 0.2005 (Ridge Regression)

Symmetric MAPE (sMAPE)
sMAPE = (200/n) Σ |yi - ŷi| / (|yi| + |ŷi|)  
Best result: 22.99% (Exp. Smoothing)

Coefficient of Variation (CV)
CV = σ / μ  
Range: 0.27 (N02BE) to 1.88 (N05C)

Additional Formulas

Holt-Winters Exponential Smoothing
Level: ℓt = α(yt - st-m) + (1-α)(ℓt-1 + bt-1)  
Trend: bt = β(ℓt - ℓt-1) + (1-β)bt-1  
Season: st = γ(yt - ℓt) + (1-γ)st-m  
Forecast: ŷt+h = ℓt + hbt + st-m+h

SARIMA(p,d,q)(P,D,Q,s)
Φ(Bs)φ(B)(1-B)d(1-Bs)D yt = Θ(Bs)θ(B)εt  
where B is the backshift operator, s=7 (weekly seasonality)

Seasonality Index
SImonth = μmonth / μoverall  
Jan: 1.123 (peak), Jul: 0.874 (trough)

Year-over-Year Growth
YoY = (Salescurrent - Salesprevious) / Salesprevious × 100%  
Range: -10.3% (R06) to -27.9% (R03)

Forecast Bias
Bias = (1/n) Σ (ŷi - yi)  
Exp. Smoothing: -3.53 (slight under-forecast)

---

07. Model Evaluation & Results

Model Comparison (All 11 Models)

| Rank | Model | MAPE (%) | RMSE | MAE | sMAPE (%) | R² | Direction Acc. | Bias |
|------|-------|----------|------|-----|-----------|----|----------------|------|
| 1 | Exp. Smoothing | 19.74 | 15.13 | 11.56 | 23.00 | -0.082 | 52.4% | -3.53 |
| 2 | SARIMA | 19.88 | 15.73 | 12.12 | 24.20 | -0.169 | 52.6% | -6.27 |
| 3 | Moving Avg (30) | 20.05 | 15.82 | 12.18 | 24.31 | -0.182 | 49.6% | -6.20 |
| 4 | Naive | 20.57 | 16.24 | 12.61 | 25.22 | -0.247 | 49.6% | -7.22 |
| 5 | Seasonal Naive | 26.62 | 18.66 | 14.82 | 29.14 | -0.646 | 47.9% | -1.85 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | Ridge | 50.28 | 4.17 | 2.76 | 75.32 | 0.201 | 42.6% | 0.05 |
| 7 | LightGBM | 53.18 | 4.28 | 2.85 | 76.64 | 0.156 | 50.4% | 0.20 |
| 8 | Ensemble (Weighted) | 54.46 | 4.21 | 2.92 | 76.99 | 0.183 | 47.9% | 0.59 |
| 9 | Random Forest | 63.45 | 4.44 | 3.22 | 80.25 | 0.093 | 47.8% | 1.08 |
| 10 | XGBoost | 69.54 | 4.54 | 3.38 | 83.75 | 0.052 | 50.2% | 1.20 |
| 11 | Ensemble (Stacked) | 83.13 | 5.06 | 3.86 | 87.01 | -0.182 | 48.1% | 1.91 |

Time series models evaluated on aggregated daily totals (404 test days). 
ML models evaluated per drug-record (3,226 test records) — higher MAPE due to many near-zero individual observations.
ML models achieve much lower absolute errors (RMSE ~4 vs ~15).

Model Comparison Visualization

Time Series Models excel at aggregated forecasting (total daily sales). 
Exp. Smoothing achieves MAPE = 19.74%, capturing trend and seasonality components effectively.

ML Models have lower absolute errors (RMSE ~4) and positive R² but higher MAPE 
due to per-record evaluation with many near-zero sales. Ridge achieves best ML R² = 0.20.

Time Series Forecast vs Actual

Both SARIMA and Exponential Smoothing closely track the actual daily totals during the test period.
The models capture the overall level and weekly patterns but struggle with sharp short-term spikes.

SARIMA Forecast with Confidence Intervals

The 95% confidence interval (shaded band) widens over the forecast horizon, reflecting increasing uncertainty. 
Most actual values fall within the predicted interval, validating the model's calibration.

Feature Importance (ML Models)

Answering SRQ 3: Across all tree-based models, lag features (especially 7-day and 14-day lags) 
and rolling statistics (30-day mean) are the most predictive features. 
Drug category encoding is also highly important, confirming that each drug has distinct demand patterns. 
Calendar features (month, quarter) contribute moderately.

Residual Analysis (Best ML Model)

Distribution:
Residuals are roughly centered around zero (mean = 0.05) 
but right-skewed, indicating the model underestimates large sales events.

Q-Q Plot:
Deviations from normality at tails suggest heavy-tailed error distribution. 
ACF shows minimal autocorrelation in residuals — good sign for model adequacy.

---

08. Business Intelligence & Insights

Executive Dashboard

(Dashboard visualization showing comprehensive business metrics and KPIs)

Year-over-Year Growth Analysis

All Categories Declining (2018 → 2019)

| Drug | Category | YoY Change | Status | Volatility (CV) |
|------|----------|------------|--------|-----------------|
| R06 | Antihistamines | -10.3% | Moderate Decline | 0.83 |
| M01AB | Anti-inflammatory | -15.1% | Declining | 0.55 |
| N05C | Hypnotics | -16.6% | Declining | 1.88 |
| N02BA | Salicylic acid | -21.7% | Sharp Decline | 0.60 |
| M01AE | Propionic acid | -22.0% | Sharp Decline | 0.55 |
| N05B | Anxiolytics | -26.0% | Sharp Decline | 0.61 |
| N02BE | Anilides | -27.5% | Sharp Decline | 0.27 |
| R03 | Anti-asthmatics | -27.9% | Sharp Decline | 1.12 |

Risk Flag: Universal decline warrants investigation. 
Note that 2019 data is truncated (Jan–Oct), which may partially explain lower annual totals. 
However, the consistent pattern across all 8 categories suggests potential market-wide factors at play.

Seasonal Planning Implications

Demand Calendar

| Period | Index | Action |
|--------|-------|--------|
| Jan (Peak) | 1.123 | Maximum stock levels |
| Oct–Dec | 1.05–1.08 | Pre-build inventory |
| Feb–Apr | 1.00–1.07 | Steady supply |
| Sep | 0.998 | Transition period |
| May–Jun | 0.92–0.95 | Reduce orders |
| Jul–Aug (Trough) | 0.87–0.89 | Minimum stock |

Key Findings
- 25% seasonal swing: Peak-to-trough ratio of 1.123/0.874 = 1.28
- Winter premium: Oct–Feb consistently above average (index >1.0)
- Summer valley: Jun–Aug consistently below average (index <0.93)
- Planning lead time: Inventory build should begin by September for Q4/Q1 peak season

Answering SRQ 1: Clear seasonal patterns exist with ~25% 
peak-to-trough variation. Winter months dominate sales across all drug categories, 
likely driven by cold/flu season increasing demand for analgesics and respiratory drugs.

Segment-Level Forecast Accuracy

Answering SRQ 5: Forecast accuracy varies significantly across drug categories. 
R06 (Antihistamines) is easiest to forecast (MAPE 42.5%), while R03 (Anti-asthmatics) is hardest (MAPE 63.4%).
Products with higher volatility (CV) are systematically harder to predict, confirming the relationship between 
demand variability and forecast difficulty.

---

09. Recommendations

Actionable Recommendations

1: Sustain Investment in N02BE (Paracetamol)
Medium Priority • Sales & Marketing  
Finding: N02BE holds 42% market share with the lowest volatility (CV=0.27).  
Action: Maintain current strategy and protect market position. Reliable demand makes this ideal for inventory optimization pilots.

2: Pre-Position Inventory for Peak Season
High Priority • Supply Chain  
Finding: January demand is 12.3% above annual average; July is 12.6% below.  
Action: Begin inventory build-up by September. Increase Q4 orders by 15–20% above baseline to avoid stockouts during peak.  
Timeline: Implement 2 months before January.

3: Review N05C (Hypnotics) Strategy
Medium Priority • Product Management  
Finding: Lowest sales volume (1,166 units total) with extremely high volatility (CV=1.88).  
Action: Evaluate profitability. Consider repositioning, reformulating, or discontinuation. The high CV makes forecasting unreliable.

4: Investigate Market-Wide Decline
High Priority • Strategic Planning  
Finding: All 8 drug categories show 10–28% YoY decline.  
Action: Conduct root cause analysis — market competition, regulatory changes, or shifting prescriber patterns? Deploy targeted market research.

---

10. Conclusion & Future Work

Conclusion

Key Findings Summary

- SRQ 1 (Patterns): Strong seasonal patterns identified — 25% peak-to-trough variation with January peak and July trough across all drug categories.
- SRQ 2 (Best Model): Holt-Winters Exponential Smoothing achieved the best aggregate forecast (MAPE = 19.74%), outperforming both simpler baselines and complex ML models.
- SRQ 3 (Key Features): Lag features (7/14-day) and rolling statistics (30-day mean) are the strongest predictors. Drug category encoding is critical for per-product forecasting.
- SRQ 4 (Portfolio): N02BE dominates (42% share, lowest volatility). All products declining YoY. N05C flagged for strategic review.
- SRQ 5 (Temporal Effects): Monthly seasonality indices directly improve time series models. Low-volatility products are significantly easier to forecast.

Achievements

| 11 | Models Evaluated |
|----|------------------|
| 19.74% | Best MAPE |
| 23 | Visualizations |
| 52 | Features Engineered |

Future Work

- Incorporate external data (weather, holidays, promotions, competitor pricing)
- Explore deep learning (LSTM, Transformer models) for sequence forecasting
- Build real-time dashboard for live forecast monitoring
- Extend to regional/pharmacy-level granularity
- Implement automated model retraining pipeline

---

Thank You

Questions & Discussion

Predictive Sales Analytics for Pharmaceutical Intelligence  
11 Models • 8 Drug Categories • 5.5 Years of Data • 23 Visualizations

All code, data, and reports available in the project repository.
