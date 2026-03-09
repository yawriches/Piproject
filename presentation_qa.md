# Presentation Q&A Reference

## Q1: How did you preprocess the datasets?

**Answer Structure:**
- Data format transformation
- Quality improvements
- Feature extraction
- Train/test split

**Detailed Answer:**

"Our preprocessing pipeline followed a systematic 4-step approach to ensure data quality and prepare it for modeling:"

### 1. Data Format Transformation
- **Wide-to-Long Format**: The original CSV had 8 drug category columns (M01AB, M01AE, N02BA, N02BE, N05B, N05C, R03, R06). We melted this into a long format with `drug` and `units` columns, expanding from 2,106 to 16,848 records.
- **Date Parsing**: Converted the `datum` column to datetime format, extracting temporal features.

### 2. Data Quality Improvements
- **Outlier Detection**: Used IQR method with 3×IQR bounds to identify extreme values. Outliers were capped rather than removed to preserve data integrity.
- **Missing Value Handling**: Applied median imputation per drug category to maintain distribution characteristics.
- **Data Validation**: Implemented schema validation to ensure data types and value ranges met expectations.

### 3. Feature Engineering
- **Temporal Features**: Extracted year, quarter, month, day-of-week, and weekend indicator.
- **Cyclical Encoding**: Applied sin/cos transformations to periodic features (month, day-of-week) to preserve temporal continuity.
- **Label Encoding**: Converted categorical variables (drug names) to numerical format.

### 4. Train/Test Split
- **Chronological Split**: 80% training (2014-2018), 20% testing (2019) to prevent data leakage.
- **No Shuffling**: Preserved temporal order for proper time series evaluation.

**Key Result**: After preprocessing, we had 52 engineered features ready for modeling, with clean, validated data suitable for both time series and machine learning approaches.

---

## Q2: How did you perform the EDA process?

**Answer Structure:**
- Systematic approach
- Visual analysis types
- Key discoveries
- Business implications

**Detailed Answer:**

"Our EDA process was comprehensive and systematic, covering 10 distinct analysis types to uncover patterns, anomalies, and business insights:"

### 1. Temporal Analysis
- **Sales Trend Analysis**: Plotted overall daily sales with 30-day moving average to identify long-term trends
- **Time Series Decomposition**: Used additive decomposition to separate trend, seasonal, and residual components
- **Seasonal Pattern Analysis**: Calculated monthly seasonality indices to quantify demand variation

### 2. Distribution Analysis
- **Statistical Summaries**: Computed mean, median, std, skewness, kurtosis for units, price, promotion, revenue
- **Histogram & KDE**: Visualized distributions to understand data shape and identify skewness
- **Box Plots**: Identified outliers and distribution spread across variables

### 3. Categorical Analysis
- **Product Performance**: Ranked drugs by total units sold and calculated market share
- **Regional Analysis**: Analyzed sales distribution across regions (though single region in this dataset)
- **BCG Matrix**: Classified products into Stars, Cash Cows, Question Marks, and Dogs based on growth and share

### 4. Correlation & Relationships
- **Correlation Heatmap**: Examined linear relationships between numerical features
- **Scatter Analysis**: Explored price vs units and promotion vs sales relationships
- **Feature Importance**: Later used model-based importance to validate EDA findings

### 5. Key EDA Discoveries
- **Strong Seasonality**: 25% peak-to-trough variation (January peak, July trough)
- **Market Concentration**: N02BE dominates with 42% share and lowest volatility
- **Universal Decline**: All products showing 10-28% YoY decline
- **Right-Skewed Distribution**: Units distribution heavily right-skewed (skew=1.60)

**Business Impact**: EDA revealed critical inventory planning needs and strategic opportunities that directly informed our recommendations.

---

## Q3: How did you train your model?

**Answer Structure:**
- Training methodology
- Model families
- Hyperparameter tuning
- Validation approach

**Detailed Answer:**

"We implemented a comprehensive model training pipeline covering 11 different algorithms across 3 model families:"

### 1. Training Methodology
- **Separate Approaches**: Time series models trained on aggregated daily totals, ML models on per-drug records
- **Feature Scaling**: Applied StandardScaler for linear models (Ridge)
- **Cross-Validation**: TimeSeriesSplit for ML models to preserve temporal order
- **Early Stopping**: Implemented for gradient boosting models to prevent overfitting

### 2. Model Families & Training Details

#### Baseline Models
- **Naive Forecast**: Simple last-value persistence
- **Seasonal Naive**: Same day from previous week (s=7)
- **Moving Average**: 30-day rolling average

#### Time Series Models
- **SARIMA**: Auto-tuned parameters using grid search on (p,d,q)(P,D,Q,s)
- **Exponential Smoothing**: Holt-Winters with additive trend and seasonality

#### Machine Learning Models
- **Ridge Regression**: L2 regularization, alpha tuned via cross-validation
- **Random Forest**: 200 trees, max_depth=20, min_samples_leaf=5
- **XGBoost**: 500 trees, learning_rate=0.05, max_depth=6
- **LightGBM**: 500 trees, histogram-based splitting
- **Ensembles**: Weighted average (inverse error weights) and Stacking (Ridge meta-learner)

### 3. Hyperparameter Tuning
- **Grid Search**: For SARIMA parameters (p,d,q ranges 0-2)
- **Random Search**: For tree-based models (n_estimators, max_depth, learning_rate)
- **Cross-Validation**: 5-fold TimeSeriesSplit for ML models

### 4. Validation Strategy
- **Holdout Test Set**: Final evaluation on unseen 2019 data
- **Multiple Metrics**: MAPE, RMSE, MAE, R² for comprehensive assessment
- **Segment Analysis**: Evaluated performance per drug category

**Training Time**: Full pipeline completed in 52.5 seconds, demonstrating efficiency for enterprise deployment.

---

## Q4: What algorithm did you use and why you decided to choose that algorithm?

**Answer Structure:**
- Multiple algorithm approach
- Best performing algorithm
- Rationale for algorithm selection
- Context-specific choices

**Detailed Answer:**

"We didn't rely on a single algorithm - we implemented 11 different approaches across multiple families to ensure robustness. However, our best performing model was **Holt-Winters Exponential Smoothing** with a MAPE of 19.74%."

### 1. Algorithm Portfolio Approach
**Why Multiple Algorithms?**
- **Different Strengths**: Time series vs ML models capture different patterns
- **Robustness**: Ensemble approaches reduce model-specific risks
- **Benchmarking**: Baselines provide performance context
- **Flexibility**: Different models may excel in different scenarios

### 2. Best Algorithm: Holt-Winters Exponential Smoothing
**Why It Performed Best:**
- **Seasonality Capture**: Explicitly models seasonal patterns (critical for pharma sales)
- **Trend Adaptation**: Automatically adjusts for the declining trend we observed
- **Noise Handling**: Smoothing component handles daily volatility well
- **Interpretability**: Components (level, trend, season) are business-friendly
- **Efficiency**: Fast training and prediction suitable for daily forecasting

### 3. Algorithm Selection Rationale

#### Time Series Models Chosen Because:
- **Temporal Dependencies**: Sales data has strong autocorrelation
- **Seasonal Patterns**: Clear weekly and monthly cycles
- **Trend Component**: Declining trend requires explicit modeling

#### ML Models Chosen Because:
- **Feature Richness**: 52 engineered features provide predictive power
- **Non-linearity**: Tree models capture complex interactions
- **Drug-Specific Patterns**: Different drugs may have unique behaviors
- **Explainability**: Feature importance provides business insights

#### Ensemble Methods Because:
- **Error Reduction**: Combining models often improves accuracy
- **Stability**: Reduces variance in predictions
- **Robustness**: Less sensitive to individual model failures

### 4. Context-Specific Considerations
**For Pharmaceutical Sales Specifically:**
- **Seasonality is critical** (winter/summer demand shifts)
- **Multiple products** require flexible modeling
- **Business interpretability** is essential for adoption
- **Computational efficiency** needed for daily forecasting

**The combination of Exponential Smoothing's strength in capturing temporal patterns and ML models' ability to leverage rich features gave us the most comprehensive forecasting solution.**

---

## Q5: What was your findings in the dataset you used and what are your conclusions and recommendations?

**Answer Structure:**
- Key dataset findings
- Model performance findings
- Business conclusions
- Actionable recommendations

**Detailed Answer:**

"Our analysis revealed several critical findings about pharmaceutical sales patterns and produced clear business conclusions with actionable recommendations."

### 1. Key Dataset Findings

#### Demand Patterns
- **Strong Seasonality**: 25% peak-to-trough variation with January peak (index 1.123) and July trough (index 0.874)
- **Weekly Cycles**: Clear weekly patterns in sales across all drug categories
- **Universal Decline**: All 8 drug categories showing 10-28% YoY decline (2018→2019)

#### Product Portfolio Insights
- **Market Leader**: N02BE (Paracetamol) dominates with 42% share and lowest volatility (CV=0.27)
- **High Volatility Products**: N05C (CV=1.88) and R03 (CV=1.12) are hardest to forecast
- **BCG Analysis**: Only M01AB qualifies as "Star", most products are "Cash Cows" or "Question Marks"

#### Data Quality Issues
- **Right-Skewed Distribution**: Units heavily right-skewed (skew=1.60), requiring robust modeling
- **Many Zero Sales Days**: Particularly for low-volume products like N05C
- **Price Uniformity**: All prices = 1.0, suggesting unit-based reporting

### 2. Model Performance Findings

#### Overall Results
- **Best Model**: Holt-Winters Exponential Smoothing (MAPE: 19.74%)
- **Time Series Superiority**: Time series models outperformed ML for aggregate forecasting
- **ML Strengths**: Lower absolute errors (RMSE ~4) but higher MAPE due to per-record evaluation

#### Key Performance Insights
- **Feature Importance**: Lag features (7/14-day) and rolling statistics are most predictive
- **Drug-Specific Accuracy**: Forecast difficulty varies by product volatility
- **Direction Accuracy**: ~52% for best models - room for improvement in trend prediction

### 3. Business Conclusions

#### Market Position
- **N02BE is the Crown Jewel**: Reliable, high-volume, low-volatility product worth protecting
- **Portfolio Optimization Needed**: Several products (N05C, M01AE) may need strategic review
- **Seasonal Planning Critical**: 25% seasonal swing requires inventory optimization

#### Operational Insights
- **Forecasting Feasibility**: 19.74% MAPE is acceptable for operational planning
- **Data-Driven Decisions**: Models provide reliable basis for inventory and supply chain decisions
- **Continuous Monitoring Needed**: Universal decline trend requires investigation

### 4. Actionable Recommendations

#### Immediate Actions (High Priority)
1. **Seasonal Inventory Planning**: Build inventory September-November for January peak
2. **Decline Investigation**: Conduct root cause analysis of universal YoY decline
3. **N05C Strategy Review**: Evaluate profitability and consider discontinuation

#### Medium-Term Actions (Medium Priority)
1. **Protect N02BE Position**: Maintain current strategy, explore expansion opportunities
2. **Forecasting System Implementation**: Deploy the Exponential Smoothing model operationally
3. **Data Enhancement**: Incorporate external factors (weather, holidays, promotions)

#### Long-Term Strategic Actions
1. **Market Research**: Understand underlying causes of declining trends
2. **Product Portfolio Optimization**: Consider new product introductions
3. **Advanced Analytics**: Explore deep learning for improved accuracy

### 5. Implementation Roadmap
- **Month 1-2**: Implement seasonal inventory changes and decline investigation
- **Month 3-4**: Deploy forecasting system and N05C review
- **Month 5-6**: Market research and strategic planning

**Bottom Line**: Our analysis provides a data-driven foundation for optimizing pharmaceutical sales operations, with clear seasonal patterns, reliable forecasting capability, and actionable strategic insights for portfolio management.
