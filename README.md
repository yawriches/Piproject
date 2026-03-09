# Pharmaceutical Sales Forecasting Pipeline

Enterprise-grade predictive analytics system for pharmaceutical sales forecasting. Automatically adapts to different CSV formats, builds multiple forecasting models, and delivers actionable business insights.

## Features

- **Universal CSV Adapter**: Automatically detects and maps columns from any pharmaceutical sales CSV (transactional or wide format)
- **Multiple Forecasting Models**: Baseline, SARIMA, Prophet, Exponential Smoothing, Random Forest, XGBoost, LightGBM, Ridge, and Ensemble methods
- **Comprehensive EDA**: 20+ publication-quality visualizations with statistical summaries
- **Business Intelligence**: Automated reports with product rankings, regional analysis, promotion ROI, seasonal planning, and risk flags
- **Modular Architecture**: Clean, documented, enterprise-ready code

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Pipeline

**Option A: Use your existing data (auto-detected)**
```bash
python main.py
```

**Option B: Specify your CSV file**
```bash
python main.py --csv salesdaily.csv
python main.py --csv data/raw/my_pharma_sales.csv
```

**Option C: Generate and use sample data**
```bash
python main.py --use-sample
```

**Option D: Skip slow steps**
```bash
python main.py --csv salesdaily.csv --skip-tuning --skip-eda
```

### 3. Configure Column Mappings (if needed)

**Automatic detection** works for most CSV formats. If columns aren't detected:

```bash
python interactive_mapper.py data/raw/my_data.csv
```

Or manually edit `config/config.yaml`:
```yaml
column_mappings:
  date:
    possible_names: ['your_date_column']
  drug:
    possible_names: ['your_product_column']
```

## Supported Data Formats

### Transactional Format (one row per sale)
```
Date,Drug_Name,Region,Units_Sold,Price,Promotion_Spend
2024-01-15,Amoxicillin,North,150,12.50,500.00
```

### Wide Format (drug categories as columns)
```
datum,M01AB,M01AE,N02BA,N02BE,N05B,N05C,R03,R06
1/2/2014,0,3.67,3.4,32.4,7,0,0,2
```

The pipeline auto-detects the format and converts wide data to long format internally.

## Project Structure

```
project/
├── config/
│   ├── config.yaml           # Column mappings and parameters
│   └── config_template.yaml  # Template for customization
├── data/
│   ├── raw/                  # Place your CSV here
│   ├── processed/            # Cleaned data (auto-generated)
│   └── sample_data.csv       # Generated sample dataset
├── src/
│   ├── config_manager.py     # Configuration handler
│   ├── csv_adapter.py        # Smart data ingestion & mapping
│   ├── data_validator.py     # Schema validation
│   ├── data_loader.py        # Data loading orchestration
│   ├── preprocessor.py       # Data cleaning & outlier detection
│   ├── feature_engineer.py   # Feature creation (lags, rolling, etc.)
│   ├── eda.py                # Exploratory analysis & plots
│   ├── models.py             # All model implementations
│   ├── evaluator.py          # Performance metrics & comparison
│   └── visualizer.py         # Publication-quality plotting
├── outputs/
│   ├── figures/              # 20+ saved visualizations
│   ├── reports/              # Business insights, model comparison
│   ├── models/               # Saved trained models (.pkl)
│   └── logs/                 # Pipeline execution logs
├── interactive_mapper.py     # Interactive column mapping tool
├── main.py                   # Pipeline orchestrator
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Outputs

After running, find results in:

| Directory | Contents |
|-----------|----------|
| `outputs/figures/` | All visualizations (PNG) |
| `outputs/reports/` | Business report, model comparison, EDA summary |
| `outputs/models/` | Saved model artifacts (.pkl), best parameters |
| `outputs/logs/` | Timestamped pipeline execution logs |
| `data/processed/` | Cleaned and processed data |

### Key Reports
- `business_insights_report.txt` - Executive summary, product rankings, recommendations
- `model_evaluation_report.txt` - Detailed model comparison with all metrics
- `data_adaptation_report.txt` - Column mapping and validation results
- `results_summary.txt` - Quick overview of pipeline results

## Models Implemented

| Category | Model | Description |
|----------|-------|-------------|
| Baseline | Naive | Last value carried forward |
| Baseline | Seasonal Naive | Same period last cycle |
| Baseline | Moving Average | 30-day moving average |
| Time Series | SARIMA | Auto-tuned seasonal ARIMA |
| Time Series | Prophet | Facebook Prophet with seasonality |
| Time Series | Exp. Smoothing | Holt-Winters method |
| ML | Ridge | Regularized linear regression |
| ML | Random Forest | Tuned with RandomizedSearchCV |
| ML | XGBoost | Gradient boosting with early stopping |
| ML | LightGBM | Fast gradient boosting |
| Ensemble | Weighted Average | Inverse-error weighted combination |
| Ensemble | Stacking | Ridge meta-learner on model predictions |

## Configuration

Key parameters in `config/config.yaml`:

```yaml
pipeline:
  random_seed: 42          # Reproducibility
  test_size: 0.2           # Train/test split ratio
  cv_folds: 5              # Cross-validation folds
  forecast_horizon: 30     # Days to forecast

validation:
  min_rows: 100            # Minimum records needed
  min_date_range_months: 6 # Minimum time span

features:
  lag_periods: [7, 14, 30, 90]
  rolling_windows: [7, 30, 90]
```

## Troubleshooting

### "Could not find required column"
Use the interactive mapper:
```bash
python interactive_mapper.py your_file.csv
```

### "Date parsing failed"
Add your date format to `config.yaml`:
```yaml
date_formats:
  - '%Y-%m-%d'
  - '%d/%m/%Y'
  - 'your_format_here'
```

### "Insufficient data"
Ensure you have at least 6 months of data with 100+ records.

### "Model training failed"
Try running with `--skip-tuning` to use default parameters, which is faster and more robust.

### Package installation issues
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If Prophet fails to install, the pipeline will still work with all other models.

## Command Line Options

```
python main.py [options]

Options:
  --csv PATH         Path to your CSV data file
  --use-sample       Generate and use sample data
  --config PATH      Path to config file (default: config/config.yaml)
  --skip-eda         Skip exploratory data analysis plots
  --skip-tuning      Skip hyperparameter tuning (faster)
  --output-dir PATH  Output directory (default: outputs)
```
