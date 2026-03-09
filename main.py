"""
Pharmaceutical Sales Forecasting Pipeline - Main Orchestrator
=============================================================
Enterprise-grade predictive analytics for pharmaceutical sales.

Usage:
    python main.py                                    # Use sample data
    python main.py --csv data/raw/my_data.csv         # Use your own CSV
    python main.py --csv salesdaily.csv               # Use existing data
    python main.py --use-sample                       # Generate & use sample data
    python main.py --skip-eda                         # Skip EDA plots
    python main.py --skip-tuning                      # Skip hyperparameter tuning
"""

import argparse
import logging
import sys
import time
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_DIR = Path('outputs/logs')
LOG_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / f'pipeline_{timestamp}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('PharmaForecasting')

# ---------------------------------------------------------------------------
# Imports from src
# ---------------------------------------------------------------------------
from src.config_manager import ConfigManager
from src.csv_adapter import CSVAdapter, generate_mapping_report
from src.data_loader import DataLoader, generate_sample_data
from src.data_validator import DataValidator, generate_validation_summary
from src.preprocessor import Preprocessor
from src.feature_engineer import FeatureEngineer
from src.eda import EDA
from src.models import BaselineModels, TimeSeriesModels, MLModels, EnsembleModel
from src.evaluator import Evaluator
from src.visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description='Pharmaceutical Sales Forecasting Pipeline'
    )
    parser.add_argument(
        '--csv', type=str, default=None,
        help='Path to your CSV data file'
    )
    parser.add_argument(
        '--use-sample', action='store_true',
        help='Generate and use sample data'
    )
    parser.add_argument(
        '--config', type=str, default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--skip-eda', action='store_true',
        help='Skip exploratory data analysis plots'
    )
    parser.add_argument(
        '--skip-tuning', action='store_true',
        help='Skip hyperparameter tuning (use defaults)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='outputs',
        help='Output directory for results'
    )
    return parser.parse_args()


def resolve_csv_path(args) -> str:
    """Determine which CSV file to use."""
    if args.csv:
        path = Path(args.csv)
        if path.exists():
            return str(path)
        # Try relative to data/raw
        alt = Path('data/raw') / path.name
        if alt.exists():
            return str(alt)
        raise FileNotFoundError(
            f"CSV file not found: {args.csv}\n"
            f"Place your file in the project directory or data/raw/"
        )

    if args.use_sample:
        return 'data/sample_data.csv'

    # Auto-detect: check for existing CSV files
    search_dirs = [Path('.'), Path('data/raw'), Path('data')]
    for d in search_dirs:
        if d.exists():
            csvs = list(d.glob('*.csv'))
            if csvs:
                logger.info(f"Auto-detected CSV: {csvs[0]}")
                return str(csvs[0])

    # Generate sample data as fallback
    logger.info("No CSV found. Generating sample data...")
    return 'data/sample_data.csv'


def run_pipeline(args):
    """Execute the full forecasting pipeline."""
    start_time = time.time()

    logger.info("=" * 80)
    logger.info("PHARMACEUTICAL SALES FORECASTING PIPELINE")
    logger.info(f"Started at: {datetime.now().isoformat()}")
    logger.info("=" * 80)

    # =========================================================================
    # STEP 1: Configuration
    # =========================================================================
    logger.info("\n[STEP 1/8] Loading configuration...")
    config_mgr = ConfigManager(args.config)
    config = config_mgr.config

    # =========================================================================
    # STEP 2: Data Loading
    # =========================================================================
    logger.info("\n[STEP 2/8] Loading data...")

    csv_path = resolve_csv_path(args)

    # Generate sample data if needed
    if csv_path == 'data/sample_data.csv' and not Path(csv_path).exists():
        generate_sample_data(
            n_records=12000,
            seed=config.get('pipeline', {}).get('random_seed', 42),
            output_path=csv_path
        )

    loader = DataLoader(config)
    df = loader.load_data(csv_path)
    logger.info(f"Loaded {len(df):,} records, {len(df.columns)} columns")

    # Save processed data
    processed_path = Path('data/processed/cleaned_data.csv')
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STEP 3: Preprocessing
    # =========================================================================
    logger.info("\n[STEP 3/8] Preprocessing...")
    preprocessor = Preprocessor(config)
    df = preprocessor.preprocess(df)

    preprocess_summary = preprocessor.get_preprocessing_summary(df)
    logger.info(preprocess_summary)

    df.to_csv(processed_path, index=False)
    logger.info(f"Processed data saved to {processed_path}")

    # =========================================================================
    # STEP 4: Feature Engineering
    # =========================================================================
    logger.info("\n[STEP 4/8] Feature engineering...")
    feat_eng = FeatureEngineer(config)
    df = feat_eng.engineer_features(df)

    feature_list = feat_eng.get_feature_list()
    logger.info(f"Created {len(feature_list)} features: {feature_list[:10]}...")

    # =========================================================================
    # STEP 5: Exploratory Data Analysis
    # =========================================================================
    if not args.skip_eda:
        logger.info("\n[STEP 5/8] Exploratory Data Analysis...")
        eda = EDA(config)
        insights = eda.run_full_eda(df)
        for i, insight in enumerate(insights, 1):
            logger.info(f"  Insight {i}: {insight}")
    else:
        logger.info("\n[STEP 5/8] EDA skipped (--skip-eda)")
        insights = []

    # =========================================================================
    # STEP 6: Model Training
    # =========================================================================
    logger.info("\n[STEP 6/8] Training models...")

    seed = config.get('pipeline', {}).get('random_seed', 42)
    test_size = config.get('pipeline', {}).get('test_size', 0.2)
    tune = not args.skip_tuning

    # Prepare ML features
    ml_models = MLModels(config)
    ml_features = feat_eng.get_ml_features(df)
    logger.info(f"ML features ({len(ml_features)}): {ml_features[:10]}...")

    X, y, feature_names = ml_models.prepare_data(df, target='units', feature_cols=ml_features)
    X_train, X_test, y_train, y_test = ml_models.time_series_split(X, y, test_size=test_size)

    # Evaluator and visualizer
    evaluator = Evaluator(config)
    visualizer = Visualizer(config)

    # Store predictions for ensemble
    test_predictions = {}
    train_predictions = {}

    # --- A. Baseline Models ---
    logger.info("\n--- Baseline Models ---")
    baselines = BaselineModels()

    # Aggregate time series for baseline models
    ts_data = df.groupby('date')['units'].sum().sort_index()
    split_idx = int(len(ts_data) * (1 - test_size))
    ts_train = ts_data.iloc[:split_idx]
    ts_test = ts_data.iloc[split_idx:]
    horizon = len(ts_test)

    if horizon > 0 and len(ts_train) > 0:
        # Naive
        naive_pred = baselines.naive_forecast(ts_train, horizon)
        evaluator.evaluate_model(ts_test.values, naive_pred, 'Naive')

        # Seasonal naive
        seasonal_pred = baselines.seasonal_naive(ts_train, horizon, period=7)
        evaluator.evaluate_model(ts_test.values, seasonal_pred, 'Seasonal_Naive')

        # Moving average
        ma_pred = baselines.moving_average(ts_train, horizon, window=30)
        evaluator.evaluate_model(ts_test.values, ma_pred, 'Moving_Average_30')

    # --- B. Time Series Models ---
    logger.info("\n--- Time Series Models ---")
    ts_models = TimeSeriesModels(config)

    # Initialize prediction variables for later use in visualization
    sarima_pred = np.array([])
    sarima_lower = np.array([])
    sarima_upper = np.array([])
    es_pred = np.array([])
    prophet_pred = np.array([])

    # SARIMA
    try:
        sarima_model = ts_models.fit_sarima(ts_train)
        if sarima_model is not None:
            sarima_pred, sarima_lower, sarima_upper = ts_models.predict_sarima(sarima_model, horizon)
            if len(sarima_pred) > 0:
                evaluator.evaluate_model(ts_test.values, sarima_pred, 'SARIMA')
    except Exception as e:
        logger.warning(f"SARIMA failed: {e}")

    # Exponential Smoothing
    try:
        es_model = ts_models.fit_exponential_smoothing(ts_train, period=7)
        if es_model is not None:
            es_pred = ts_models.predict_exp_smoothing(es_model, horizon)
            if len(es_pred) > 0:
                evaluator.evaluate_model(ts_test.values, es_pred, 'Exp_Smoothing')
    except Exception as e:
        logger.warning(f"Exponential Smoothing failed: {e}")

    # Prophet
    try:
        prophet_train = df.iloc[:int(len(df) * (1 - test_size))]
        prophet_model = ts_models.fit_prophet(prophet_train)
        if prophet_model is not None:
            prophet_pred, prophet_lower, prophet_upper = ts_models.predict_prophet(
                prophet_model, horizon
            )
            if len(prophet_pred) == len(ts_test):
                evaluator.evaluate_model(ts_test.values, prophet_pred, 'Prophet')
    except Exception as e:
        logger.warning(f"Prophet failed: {e}")

    # --- C. ML Models ---
    logger.info("\n--- Machine Learning Models ---")

    # Ridge Regression
    try:
        ridge = ml_models.train_ridge(X_train, y_train)
        ridge_pred = ml_models.predict('ridge', X_test)
        evaluator.evaluate_model(y_test, ridge_pred, 'Ridge')
        test_predictions['Ridge'] = ridge_pred
        train_predictions['Ridge'] = ml_models.predict('ridge', X_train)
    except Exception as e:
        logger.warning(f"Ridge failed: {e}")

    # Random Forest
    try:
        rf = ml_models.train_random_forest(X_train, y_train, tune=tune)
        rf_pred = ml_models.predict('random_forest', X_test)
        evaluator.evaluate_model(y_test, rf_pred, 'Random_Forest')
        test_predictions['Random_Forest'] = rf_pred
        train_predictions['Random_Forest'] = ml_models.predict('random_forest', X_train)

        # Feature importance
        rf_importance = ml_models.get_feature_importance('random_forest', feature_names)
        visualizer.plot_feature_importance(rf_importance, 'Random_Forest')
    except Exception as e:
        logger.warning(f"Random Forest failed: {e}")

    # XGBoost
    try:
        xgb = ml_models.train_xgboost(X_train, y_train, tune=tune)
        if xgb is not None:
            xgb_pred = ml_models.predict('xgboost', X_test)
            evaluator.evaluate_model(y_test, xgb_pred, 'XGBoost')
            test_predictions['XGBoost'] = xgb_pred
            train_predictions['XGBoost'] = ml_models.predict('xgboost', X_train)

            xgb_importance = ml_models.get_feature_importance('xgboost', feature_names)
            visualizer.plot_feature_importance(xgb_importance, 'XGBoost')
    except Exception as e:
        logger.warning(f"XGBoost failed: {e}")

    # LightGBM
    try:
        lgbm = ml_models.train_lightgbm(X_train, y_train, tune=tune)
        if lgbm is not None:
            lgbm_pred = ml_models.predict('lightgbm', X_test)
            evaluator.evaluate_model(y_test, lgbm_pred, 'LightGBM')
            test_predictions['LightGBM'] = lgbm_pred
            train_predictions['LightGBM'] = ml_models.predict('lightgbm', X_train)

            lgbm_importance = ml_models.get_feature_importance('lightgbm', feature_names)
            visualizer.plot_feature_importance(lgbm_importance, 'LightGBM')
    except Exception as e:
        logger.warning(f"LightGBM failed: {e}")

    # --- D. Ensemble ---
    logger.info("\n--- Ensemble Models ---")
    ensemble = EnsembleModel()

    if len(test_predictions) >= 2:
        # Weighted average ensemble
        try:
            ens_pred, weights = ensemble.weighted_average(test_predictions, y_test)
            if len(ens_pred) > 0:
                evaluator.evaluate_model(y_test, ens_pred, 'Ensemble_Weighted')
                logger.info(f"Ensemble weights: {weights}")
        except Exception as e:
            logger.warning(f"Weighted ensemble failed: {e}")

        # Stacking ensemble
        try:
            if len(train_predictions) >= 2:
                stacked_pred = ensemble.stacking(train_predictions, y_train, test_predictions)
                evaluator.evaluate_model(y_test, stacked_pred, 'Ensemble_Stacked')
        except Exception as e:
            logger.warning(f"Stacking ensemble failed: {e}")

    # =========================================================================
    # STEP 7: Evaluation & Visualization
    # =========================================================================
    logger.info("\n[STEP 7/8] Evaluation & visualization...")

    # Model comparison
    comparison = evaluator.get_comparison_table()
    if not comparison.empty:
        logger.info(f"\nModel Comparison:\n{comparison.to_string()}")
        visualizer.plot_model_comparison(comparison)

    # Best model diagnostics
    best_model_name = evaluator.get_best_model('MAPE')
    best_metrics = evaluator.results.get(best_model_name, {})

    # Determine best ML model (from test_predictions) for detailed diagnostics
    best_ml_name = None
    if test_predictions:
        ml_mapes = {
            name: evaluator.results[name]['MAPE']
            for name in test_predictions
            if name in evaluator.results and not np.isnan(evaluator.results[name].get('MAPE', np.nan))
        }
        if ml_mapes:
            best_ml_name = min(ml_mapes, key=ml_mapes.get)

    # Generate diagnostics for best ML model
    if best_ml_name and best_ml_name in test_predictions:
        best_ml_pred = test_predictions[best_ml_name]
        visualizer.plot_actual_vs_predicted(y_test, best_ml_pred, best_ml_name)
        visualizer.plot_residual_analysis(y_test, best_ml_pred, best_ml_name)

        # Segment analysis
        test_df = df.iloc[-len(y_test):].copy()
        if 'drug' in test_df.columns:
            seg_results = evaluator.evaluate_by_segment(
                test_df, best_ml_pred, best_ml_name, 'drug'
            )
            if not seg_results.empty:
                visualizer.plot_error_by_segment(seg_results, 'segment', best_ml_name)

        if 'region' in test_df.columns:
            seg_region = evaluator.evaluate_by_segment(
                test_df, best_ml_pred, best_ml_name, 'region'
            )

    # Also generate actual vs predicted for ALL ML models
    for ml_name, ml_pred in test_predictions.items():
        if ml_name != best_ml_name:
            visualizer.plot_actual_vs_predicted(y_test, ml_pred, ml_name, suffix='all')

    # Additional plots
    visualizer.plot_drug_trends(df)
    visualizer.plot_regional_dashboard(df)

    # Time series forecast comparison plot
    if 'date' in df.columns and horizon > 0:
        test_dates = ts_test.index.values
        ts_preds = {}
        if 'SARIMA' in evaluator.results and len(sarima_pred) > 0:
            ts_preds['SARIMA'] = sarima_pred
        if 'Exp_Smoothing' in evaluator.results and len(es_pred) > 0:
            ts_preds['Exp_Smoothing'] = es_pred
        if ts_preds:
            visualizer.plot_time_series_comparison(
                test_dates, ts_test.values, ts_preds,
                title='Time Series Model Forecast Comparison'
            )

    # Forecast with confidence intervals (using SARIMA if available)
    try:
        if len(sarima_pred) > 0:
            hist_dates = ts_train.index.values
            hist_values = ts_train.values
            fc_dates = ts_test.index.values

            visualizer.plot_forecast_with_ci(
                hist_dates, hist_values, fc_dates, sarima_pred,
                lower_95=sarima_lower if len(sarima_lower) > 0 else None,
                upper_95=sarima_upper if len(sarima_upper) > 0 else None,
                model_name='SARIMA'
            )
    except Exception as e:
        logger.warning(f"CI plot failed: {e}")

    # Summary dashboard
    total_revenue = df['revenue'].sum() if 'revenue' in df.columns else 0
    top_drug = df.groupby('drug')['units'].sum().idxmax() if 'drug' in df.columns else 'N/A'
    top_region = df.groupby('region')['units'].sum().idxmax() if 'region' in df.columns else 'N/A'

    visualizer.plot_summary_dashboard(
        df, best_model_name,
        best_metrics.get('MAPE', 0),
        total_revenue, top_drug, top_region
    )

    # Save models
    ml_models.save_models()

    # Save evaluation
    evaluator.save_results()

    # =========================================================================
    # STEP 8: Business Intelligence Report
    # =========================================================================
    logger.info("\n[STEP 8/8] Generating business intelligence report...")
    report = generate_business_report(df, evaluator, best_model_name, insights)

    report_path = Path('outputs/reports/business_insights_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Business report saved to {report_path}")

    # Evaluation report
    eval_report = evaluator.generate_report()
    eval_path = Path('outputs/reports/model_evaluation_report.txt')
    with open(eval_path, 'w', encoding='utf-8') as f:
        f.write(eval_report)

    # Results summary
    summary_path = Path('outputs/reports/results_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(generate_results_summary(df, evaluator, best_model_name, start_time))

    elapsed = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"PIPELINE COMPLETE in {elapsed:.1f}s")
    logger.info(f"Best model: {best_model_name} (MAPE: {best_metrics.get('MAPE', 0):.2f}%)")
    logger.info(f"Results saved to: outputs/")
    logger.info("=" * 80)


# =============================================================================
# Business Intelligence Report Generator
# =============================================================================

def generate_business_report(
    df: pd.DataFrame,
    evaluator: Evaluator,
    best_model: str,
    eda_insights: list
) -> str:
    """Generate comprehensive business intelligence report."""
    lines = [
        "=" * 80,
        "PHARMACEUTICAL SALES INTELLIGENCE REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 80,
        "",
        "EXECUTIVE SUMMARY",
        "-" * 80,
    ]

    best_metrics = evaluator.results.get(best_model, {})
    mape = best_metrics.get('MAPE', 0)
    r2 = best_metrics.get('R2', 0)

    lines.append(f"  Forecast Accuracy (MAPE): {mape:.2f}%")
    lines.append(f"  Model R-squared:          {r2:.4f}")
    lines.append(f"  Best Model:               {best_model}")

    if 'revenue' in df.columns:
        total_rev = df['revenue'].sum()
        lines.append(f"  Total Historical Revenue: ${total_rev:,.0f}")

    if 'drug' in df.columns:
        n_products = df['drug'].nunique()
        lines.append(f"  Products Analyzed:        {n_products}")

    if 'region' in df.columns:
        n_regions = df['region'].nunique()
        lines.append(f"  Regions Covered:          {n_regions}")

    if 'date' in df.columns:
        date_range = f"{df['date'].min().date()} to {df['date'].max().date()}"
        lines.append(f"  Date Range:               {date_range}")

    # -------------------------------------------------------------------------
    # Product Performance
    # -------------------------------------------------------------------------
    if 'drug' in df.columns and 'units' in df.columns:
        lines.extend(["", "", "A. PRODUCT PERFORMANCE ANALYSIS", "-" * 80])

        drug_stats = df.groupby('drug').agg(
            total_units=('units', 'sum'),
            avg_units=('units', 'mean'),
            std_units=('units', 'std'),
        ).sort_values('total_units', ascending=False)

        if 'revenue' in df.columns:
            drug_rev = df.groupby('drug')['revenue'].sum()
            drug_stats['total_revenue'] = drug_rev
            drug_stats = drug_stats.sort_values('total_revenue', ascending=False)

        drug_stats['cv'] = drug_stats['std_units'] / drug_stats['avg_units'].replace(0, 1)

        lines.append("\n  Product Rankings (by total units):")
        for i, (drug, row) in enumerate(drug_stats.iterrows(), 1):
            rev_str = f"  Rev: ${row.get('total_revenue', 0):,.0f}" if 'total_revenue' in row.index else ""
            lines.append(
                f"    {i:2d}. {drug:<25s} Units: {row['total_units']:>10,.0f}  "
                f"Avg: {row['avg_units']:>8,.1f}  CV: {row['cv']:.2f}{rev_str}"
            )

        # YoY growth analysis
        if 'year' in df.columns and df['year'].nunique() >= 2:
            years = sorted(df['year'].unique())
            latest = years[-1]
            prev = years[-2]

            annual = df.groupby(['drug', 'year'])['units'].sum().reset_index()
            latest_sales = annual[annual['year'] == latest].set_index('drug')['units']
            prev_sales = annual[annual['year'] == prev].set_index('drug')['units']

            common = latest_sales.index.intersection(prev_sales.index)
            growth = ((latest_sales[common] - prev_sales[common]) / prev_sales[common].replace(0, 1) * 100)
            growth = growth.sort_values(ascending=False)

            lines.append(f"\n  Year-over-Year Growth ({prev} -> {latest}):")
            for drug, g in growth.items():
                direction = "UP" if g > 0 else "DOWN"
                lines.append(f"    {drug:<25s} {g:>+8.1f}%  ({direction})")

            # BCG Classification
            total = latest_sales[common].sum()
            share = (latest_sales[common] / total * 100) if total > 0 else latest_sales[common] * 0
            median_growth = growth.median()
            median_share = share.median()

            lines.append("\n  BCG Classification:")
            for drug in common:
                g = growth.get(drug, 0)
                s = share.get(drug, 0)
                if g > median_growth and s > median_share:
                    cat = "STAR"
                elif g > median_growth and s <= median_share:
                    cat = "QUESTION MARK"
                elif g <= median_growth and s > median_share:
                    cat = "CASH COW"
                else:
                    cat = "DOG"
                lines.append(f"    {drug:<25s} -> {cat:<15s} (Growth: {g:>+.1f}%, Share: {s:.1f}%)")

    # -------------------------------------------------------------------------
    # Regional Analysis
    # -------------------------------------------------------------------------
    if 'region' in df.columns and 'units' in df.columns:
        lines.extend(["", "", "B. REGIONAL ANALYSIS", "-" * 80])

        region_stats = df.groupby('region').agg(
            total_units=('units', 'sum'),
            avg_units=('units', 'mean'),
        ).sort_values('total_units', ascending=False)

        if 'revenue' in df.columns:
            region_rev = df.groupby('region')['revenue'].sum()
            region_stats['total_revenue'] = region_rev

        total_units = region_stats['total_units'].sum()
        region_stats['market_share'] = region_stats['total_units'] / total_units * 100

        lines.append("\n  Regional Performance:")
        for region, row in region_stats.iterrows():
            rev_str = f"  Rev: ${row.get('total_revenue', 0):,.0f}" if 'total_revenue' in row.index else ""
            lines.append(
                f"    {region:<20s} Units: {row['total_units']:>10,.0f}  "
                f"Share: {row['market_share']:.1f}%{rev_str}"
            )

    # -------------------------------------------------------------------------
    # Promotion Effectiveness
    # -------------------------------------------------------------------------
    if 'promotion' in df.columns and df['promotion'].sum() > 0:
        lines.extend(["", "", "C. PROMOTION EFFECTIVENESS", "-" * 80])

        promo_data = df[df['promotion'] > 0]
        no_promo_data = df[df['promotion'] == 0]

        avg_with_promo = promo_data['units'].mean() if len(promo_data) > 0 else 0
        avg_without = no_promo_data['units'].mean() if len(no_promo_data) > 0 else 0
        lift = ((avg_with_promo - avg_without) / avg_without * 100) if avg_without > 0 else 0

        lines.append(f"\n  Average sales WITH promotion:    {avg_with_promo:.1f} units")
        lines.append(f"  Average sales WITHOUT promotion: {avg_without:.1f} units")
        lines.append(f"  Promotion lift:                  {lift:+.1f}%")
        lines.append(f"  Total promotion spend:           ${promo_data['promotion'].sum():,.0f}")

        overall_roi = promo_data['units'].sum() / promo_data['promotion'].sum() if promo_data['promotion'].sum() > 0 else 0
        lines.append(f"  Overall ROI:                     {overall_roi:.3f} units/$")

        if 'drug' in df.columns:
            lines.append("\n  ROI by Product:")
            drug_roi = promo_data.groupby('drug').apply(
                lambda g: g['units'].sum() / g['promotion'].sum() if g['promotion'].sum() > 0 else 0,
                include_groups=False
            ).sort_values(ascending=False)

            for drug, roi in drug_roi.items():
                lines.append(f"    {drug:<25s} ROI: {roi:.4f} units/$")

    # -------------------------------------------------------------------------
    # Seasonal Planning
    # -------------------------------------------------------------------------
    if 'month' in df.columns and 'units' in df.columns:
        lines.extend(["", "", "D. SEASONAL PLANNING", "-" * 80])

        monthly = df.groupby('month')['units'].agg(['mean', 'std'])
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        overall_mean = df['units'].mean()
        lines.append("\n  Monthly Seasonality Index:")
        for m in range(1, 13):
            if m in monthly.index:
                idx = monthly.loc[m, 'mean'] / overall_mean if overall_mean > 0 else 1
                bar = "+" * int(max(0, (idx - 0.5) * 40))
                label = "PEAK" if idx > 1.15 else "LOW" if idx < 0.85 else ""
                lines.append(f"    {month_names[m-1]:>3s}: {idx:.3f}  {bar}  {label}")

        peak_month = monthly['mean'].idxmax()
        trough_month = monthly['mean'].idxmin()
        lines.append(f"\n  Peak month:   {month_names[peak_month-1]} (index: {monthly.loc[peak_month, 'mean']/overall_mean:.3f})")
        lines.append(f"  Trough month: {month_names[trough_month-1]} (index: {monthly.loc[trough_month, 'mean']/overall_mean:.3f})")

    # -------------------------------------------------------------------------
    # Risk Flags
    # -------------------------------------------------------------------------
    lines.extend(["", "", "E. RISK FLAGS", "-" * 80])

    risk_count = 0
    if 'drug' in df.columns and 'year' in df.columns and df['year'].nunique() >= 2:
        years = sorted(df['year'].unique())
        annual = df.groupby(['drug', 'year'])['units'].sum().reset_index()
        latest_yr = annual[annual['year'] == years[-1]].set_index('drug')['units']
        prev_yr = annual[annual['year'] == years[-2]].set_index('drug')['units']
        common = latest_yr.index.intersection(prev_yr.index)

        for drug in common:
            if prev_yr[drug] > 0:
                change = (latest_yr[drug] - prev_yr[drug]) / prev_yr[drug] * 100
                if change < -10:
                    lines.append(f"  [!] DECLINING: {drug} ({change:+.1f}% YoY)")
                    risk_count += 1

    if 'drug' in df.columns:
        cv_by_drug = df.groupby('drug')['units'].agg(lambda x: x.std() / x.mean() if x.mean() > 0 else 0)
        high_vol = cv_by_drug[cv_by_drug > 0.5]
        for drug, cv in high_vol.items():
            lines.append(f"  [!] HIGH VOLATILITY: {drug} (CV={cv:.2f})")
            risk_count += 1

    if risk_count == 0:
        lines.append("  No significant risk flags detected.")

    # -------------------------------------------------------------------------
    # Actionable Recommendations
    # -------------------------------------------------------------------------
    lines.extend(["", "", "F. ACTIONABLE RECOMMENDATIONS", "-" * 80])

    rec_num = 1

    # Recommend based on best/worst products
    if 'drug' in df.columns:
        top_drug = df.groupby('drug')['units'].sum().idxmax()
        bottom_drug = df.groupby('drug')['units'].sum().idxmin()

        lines.extend([
            f"\n  RECOMMENDATION #{rec_num}: Sustain investment in {top_drug}",
            f"  - FINDING:  {top_drug} is the top-selling product",
            f"  - ACTION:   Maintain current strategy; protect market position",
            f"  - PRIORITY: Medium",
            f"  - OWNER:    Sales & Marketing",
        ])
        rec_num += 1

        if bottom_drug != top_drug:
            lines.extend([
                f"\n  RECOMMENDATION #{rec_num}: Review strategy for {bottom_drug}",
                f"  - FINDING:  {bottom_drug} has the lowest sales volume",
                f"  - ACTION:   Evaluate profitability; consider repositioning or discontinuation",
                f"  - PRIORITY: Medium",
                f"  - OWNER:    Product Management",
            ])
            rec_num += 1

    # Promotion recommendations
    if 'promotion' in df.columns and df['promotion'].sum() > 0:
        lines.extend([
            f"\n  RECOMMENDATION #{rec_num}: Optimize promotion spending",
            f"  - FINDING:  Promotion lift is {lift:+.1f}% on average",
            f"  - ACTION:   {'Increase' if lift > 10 else 'Reassess'} promotion budget; "
            f"focus on highest-ROI products",
            f"  - PRIORITY: High",
            f"  - OWNER:    Marketing",
        ])
        rec_num += 1

    # Seasonal recommendation
    if 'month' in df.columns:
        lines.extend([
            f"\n  RECOMMENDATION #{rec_num}: Pre-position inventory for peak season",
            f"  - FINDING:  Peak demand in {month_names[peak_month-1]}",
            f"  - ACTION:   Increase inventory orders 6-8 weeks before peak",
            f"  - PRIORITY: High",
            f"  - TIMELINE: 2 months before {month_names[peak_month-1]}",
            f"  - OWNER:    Supply Chain",
        ])
        rec_num += 1

    # EDA insights
    if eda_insights:
        lines.extend(["", "", "G. KEY DATA INSIGHTS", "-" * 80])
        for i, insight in enumerate(eda_insights, 1):
            lines.append(f"  {i}. {insight}")

    lines.extend(["", "=" * 80, "END OF REPORT", "=" * 80])
    return "\n".join(lines)


def generate_results_summary(
    df: pd.DataFrame,
    evaluator: Evaluator,
    best_model: str,
    start_time: float
) -> str:
    """Generate concise results summary."""
    elapsed = time.time() - start_time
    best_metrics = evaluator.results.get(best_model, {})

    lines = [
        "=" * 60,
        "PIPELINE RESULTS SUMMARY",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        f"Execution time: {elapsed:.1f}s",
        f"Total records processed: {len(df):,}",
        f"Date range: {df['date'].min().date()} to {df['date'].max().date()}" if 'date' in df.columns else "",
        f"Products: {df['drug'].nunique()}" if 'drug' in df.columns else "",
        f"Regions: {df['region'].nunique()}" if 'region' in df.columns else "",
        "",
        "MODEL PERFORMANCE:",
        f"  Best model: {best_model}",
        f"  MAPE:  {best_metrics.get('MAPE', 0):.2f}%",
        f"  RMSE:  {best_metrics.get('RMSE', 0):.2f}",
        f"  MAE:   {best_metrics.get('MAE', 0):.2f}",
        f"  R²:    {best_metrics.get('R2', 0):.4f}",
        "",
        "MODELS EVALUATED:",
    ]

    comparison = evaluator.get_comparison_table()
    if not comparison.empty:
        for model_name, row in comparison.iterrows():
            lines.append(
                f"  {model_name:<25s} MAPE={row.get('MAPE', 0):>7.2f}%  "
                f"R²={row.get('R2', 0):>7.4f}"
            )

    lines.extend([
        "",
        "OUTPUT FILES:",
        "  outputs/figures/        - Visualizations",
        "  outputs/reports/        - Reports and summaries",
        "  outputs/models/         - Saved model artifacts",
        "  outputs/logs/           - Pipeline logs",
        "  data/processed/         - Cleaned data",
        "",
        "=" * 60,
    ])

    return "\n".join(lines)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == '__main__':
    try:
        args = parse_args()
        run_pipeline(args)
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.info("Please place your CSV file in the project directory or data/raw/")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        logger.error("CSV file is empty")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nPipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
