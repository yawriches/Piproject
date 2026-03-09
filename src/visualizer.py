"""
Visualizer: Publication-quality plots for model evaluation, forecasting,
feature importance, and business intelligence dashboards.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from scipy import stats
import logging
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B',
          '#44BBA4', '#E94F37', '#393E41', '#5C946E', '#7B2D8E']
FIG_SIZE = (14, 7)
DPI = 150


class Visualizer:
    """Creates publication-quality visualizations for model evaluation and insights."""

    def __init__(self, config: Dict[str, Any], output_dir: str = 'outputs/figures'):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except OSError:
            plt.style.use('ggplot')

    def _save_fig(self, fig: plt.Figure, name: str):
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        logger.info(f"Saved: {path}")

    # =========================================================================
    # Actual vs Predicted
    # =========================================================================
    def plot_actual_vs_predicted(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        suffix: str = ''
    ):
        """Scatter plot of actual vs predicted with diagonal reference."""
        fig, ax = plt.subplots(figsize=(10, 10))

        ax.scatter(y_true, y_pred, alpha=0.3, s=10, color=COLORS[0])

        # Diagonal reference
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Perfect Prediction')

        # Trend line
        z = np.polyfit(y_true, y_pred, 1)
        p = np.poly1d(z)
        x_range = np.linspace(lo, hi, 100)
        ax.plot(x_range, p(x_range), color=COLORS[2], linewidth=1.5,
                linestyle='-.', label=f'Trend (slope={z[0]:.3f})')

        from sklearn.metrics import r2_score, mean_absolute_error
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        ax.annotate(
            f"R² = {r2:.4f}\nMAE = {mae:.2f}\nn = {len(y_true):,}",
            xy=(0.05, 0.92), xycoords='axes fraction',
            fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7)
        )

        ax.set_title(f'Actual vs Predicted: {model_name}', fontweight='bold')
        ax.set_xlabel('Actual Values')
        ax.set_ylabel('Predicted Values')
        ax.legend(loc='lower right')

        fname = f'11_actual_vs_predicted_{model_name.lower().replace(" ", "_")}'
        if suffix:
            fname += f'_{suffix}'
        self._save_fig(fig, fname)

    # =========================================================================
    # Time Series Comparison
    # =========================================================================
    def plot_time_series_comparison(
        self,
        dates: np.ndarray,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        title: str = 'Forecast Comparison'
    ):
        """Plot actual vs multiple model predictions over time."""
        fig, ax = plt.subplots(figsize=(16, 7))

        ax.plot(dates, y_true, color='black', linewidth=1.5, label='Actual', alpha=0.8)

        for i, (name, preds) in enumerate(predictions.items()):
            if len(preds) == len(dates):
                ax.plot(dates, preds, color=COLORS[i % len(COLORS)],
                        linewidth=1.2, alpha=0.7, label=name)

        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Units')
        ax.legend(loc='upper left', framealpha=0.9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.xticks(rotation=45)
        plt.tight_layout()
        self._save_fig(fig, '12_time_series_comparison')

    # =========================================================================
    # Residual Analysis
    # =========================================================================
    def plot_residual_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str
    ):
        """Four-panel residual diagnostic plot."""
        residuals = y_true - y_pred

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Histogram of residuals
        axes[0, 0].hist(residuals, bins=50, alpha=0.7, color=COLORS[0], edgecolor='white')
        axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=1.5)
        axes[0, 0].set_title('Residual Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Residual')
        axes[0, 0].set_ylabel('Frequency')

        # Stats
        axes[0, 0].annotate(
            f"Mean: {residuals.mean():.2f}\nStd: {residuals.std():.2f}\n"
            f"Skew: {pd.Series(residuals).skew():.3f}",
            xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

        # 2. Q-Q plot
        try:
            stats.probplot(residuals, dist='norm', plot=axes[0, 1])
            axes[0, 1].set_title('Q-Q Plot (Normality Check)', fontweight='bold')
            axes[0, 1].get_lines()[0].set_color(COLORS[0])
            axes[0, 1].get_lines()[0].set_markersize(3)
            axes[0, 1].get_lines()[1].set_color('red')
        except Exception:
            axes[0, 1].text(0.5, 0.5, 'Q-Q plot unavailable', ha='center', va='center')

        # 3. Residuals vs Fitted
        axes[1, 0].scatter(y_pred, residuals, alpha=0.3, s=8, color=COLORS[0])
        axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=1.5)
        axes[1, 0].set_title('Residuals vs Fitted (Heteroscedasticity)', fontweight='bold')
        axes[1, 0].set_xlabel('Fitted Values')
        axes[1, 0].set_ylabel('Residuals')

        # 4. ACF of residuals
        try:
            from statsmodels.graphics.tsaplots import plot_acf
            plot_acf(residuals, ax=axes[1, 1], lags=min(40, len(residuals) // 3),
                    alpha=0.05, title='')
            axes[1, 1].set_title('ACF of Residuals (Autocorrelation)', fontweight='bold')
        except Exception:
            axes[1, 1].bar(range(min(20, len(residuals))),
                          pd.Series(residuals).autocorr(lag=1) if len(residuals) > 1 else [0],
                          color=COLORS[0])
            axes[1, 1].set_title('Autocorrelation', fontweight='bold')

        fig.suptitle(f'Residual Analysis: {model_name}', fontweight='bold', y=1.01)
        plt.tight_layout()
        self._save_fig(fig, f'13_residual_analysis_{model_name.lower().replace(" ", "_")}')

    # =========================================================================
    # Feature Importance
    # =========================================================================
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        model_name: str,
        top_n: int = 20
    ):
        """Horizontal bar chart of feature importance."""
        if importance_df.empty:
            return

        top = importance_df.head(top_n).sort_values('importance', ascending=True)

        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))

        bars = ax.barh(
            range(len(top)), top['importance'].values,
            color=[COLORS[i % len(COLORS)] for i in range(len(top))],
            edgecolor='white'
        )
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top['feature'].values)
        ax.set_title(f'Feature Importance: {model_name}', fontweight='bold')
        ax.set_xlabel('Importance')

        # Value labels
        max_imp = top['importance'].max()
        for bar, val in zip(bars, top['importance'].values):
            ax.text(
                bar.get_width() + max_imp * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9
            )

        plt.tight_layout()
        self._save_fig(fig, f'14_feature_importance_{model_name.lower().replace(" ", "_")}')

    # =========================================================================
    # Model Comparison Table Plot
    # =========================================================================
    def plot_model_comparison(self, comparison_df: pd.DataFrame):
        """Bar chart comparing key metrics across models."""
        if comparison_df.empty:
            return

        metrics_to_plot = ['MAPE', 'RMSE', 'MAE', 'R2']
        existing = [m for m in metrics_to_plot if m in comparison_df.columns]

        if not existing:
            return

        n_metrics = len(existing)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
        if n_metrics == 1:
            axes = [axes]

        models = comparison_df.index.tolist()

        for idx, metric in enumerate(existing):
            values = comparison_df[metric].values
            colors = [COLORS[i % len(COLORS)] for i in range(len(models))]

            bars = axes[idx].bar(range(len(models)), values, color=colors, edgecolor='white')

            # Highlight best
            if metric in ('R2', 'Direction_Accuracy', 'Explained_Variance'):
                best_idx = np.argmax(values)
            else:
                best_idx = np.argmin(values)

            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)

            axes[idx].set_xticks(range(len(models)))
            axes[idx].set_xticklabels(models, rotation=45, ha='right')
            axes[idx].set_title(metric, fontweight='bold')

            # Value labels
            for bar, val in zip(bars, values):
                label = f'{val:.2f}%' if metric in ('MAPE', 'sMAPE') else f'{val:.3f}' if metric == 'R2' else f'{val:.1f}'
                axes[idx].text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    label, ha='center', va='bottom', fontsize=9
                )

        fig.suptitle('Model Performance Comparison', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_fig(fig, '15_model_comparison')

    # =========================================================================
    # Forecast with Confidence Intervals
    # =========================================================================
    def plot_forecast_with_ci(
        self,
        dates_hist: np.ndarray,
        y_hist: np.ndarray,
        dates_forecast: np.ndarray,
        y_forecast: np.ndarray,
        lower_50: Optional[np.ndarray] = None,
        upper_50: Optional[np.ndarray] = None,
        lower_80: Optional[np.ndarray] = None,
        upper_80: Optional[np.ndarray] = None,
        lower_95: Optional[np.ndarray] = None,
        upper_95: Optional[np.ndarray] = None,
        model_name: str = 'Model'
    ):
        """Plot forecast with multiple confidence interval bands."""
        fig, ax = plt.subplots(figsize=(16, 7))

        # Historical data
        ax.plot(dates_hist[-90:], y_hist[-90:], color='black', linewidth=1.5,
                label='Historical', alpha=0.8)

        # Forecast
        ax.plot(dates_forecast, y_forecast, color=COLORS[0], linewidth=2,
                label='Forecast', linestyle='--')

        # CI bands
        if lower_95 is not None and upper_95 is not None:
            ax.fill_between(dates_forecast, lower_95, upper_95,
                          alpha=0.1, color=COLORS[0], label='95% CI')
        if lower_80 is not None and upper_80 is not None:
            ax.fill_between(dates_forecast, lower_80, upper_80,
                          alpha=0.2, color=COLORS[0], label='80% CI')
        if lower_50 is not None and upper_50 is not None:
            ax.fill_between(dates_forecast, lower_50, upper_50,
                          alpha=0.3, color=COLORS[0], label='50% CI')

        ax.axvline(dates_forecast[0], color='gray', linestyle=':', alpha=0.5)
        ax.set_title(f'Sales Forecast: {model_name}', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Units')
        ax.legend(loc='upper left')
        plt.tight_layout()
        self._save_fig(fig, f'16_forecast_ci_{model_name.lower().replace(" ", "_")}')

    # =========================================================================
    # Error Distribution by Segment
    # =========================================================================
    def plot_error_by_segment(
        self,
        segment_df: pd.DataFrame,
        segment_col: str = 'segment',
        model_name: str = ''
    ):
        """Box plot / bar chart of error distribution by segment."""
        if segment_df.empty:
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        top_n = min(15, len(segment_df))
        segment_sorted = segment_df.sort_values('MAPE').head(top_n)

        # MAPE by segment
        colors = [COLORS[i % len(COLORS)] for i in range(top_n)]
        axes[0].barh(
            range(top_n), segment_sorted['MAPE'].values,
            color=colors, edgecolor='white'
        )
        axes[0].set_yticks(range(top_n))
        axes[0].set_yticklabels(segment_sorted[segment_col].values)
        axes[0].set_title(f'MAPE by {segment_col.title()} ({model_name})', fontweight='bold')
        axes[0].set_xlabel('MAPE (%)')

        # Bias by segment
        axes[1].barh(
            range(top_n), segment_sorted['Bias'].values,
            color=[COLORS[3] if b > 0 else COLORS[0] for b in segment_sorted['Bias']],
            edgecolor='white'
        )
        axes[1].set_yticks(range(top_n))
        axes[1].set_yticklabels(segment_sorted[segment_col].values)
        axes[1].axvline(0, color='black', linewidth=1)
        axes[1].set_title(f'Forecast Bias by {segment_col.title()} ({model_name})', fontweight='bold')
        axes[1].set_xlabel('Bias (+ = over-forecast)')

        plt.tight_layout()
        self._save_fig(fig, f'17_error_by_{segment_col}_{model_name.lower().replace(" ", "_")}')

    # =========================================================================
    # Learning Curves
    # =========================================================================
    def plot_learning_curves(
        self,
        train_sizes: np.ndarray,
        train_scores: np.ndarray,
        val_scores: np.ndarray,
        model_name: str
    ):
        """Plot training vs validation error as a function of training set size."""
        fig, ax = plt.subplots(figsize=(12, 7))

        ax.plot(train_sizes, train_scores, 'o-', color=COLORS[0],
                label='Training Error', linewidth=2)
        ax.plot(train_sizes, val_scores, 'o-', color=COLORS[3],
                label='Validation Error', linewidth=2)

        ax.fill_between(train_sizes, train_scores, val_scores, alpha=0.1, color='gray')

        ax.set_title(f'Learning Curves: {model_name}', fontweight='bold')
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('MAE')
        ax.legend()
        plt.tight_layout()
        self._save_fig(fig, f'18_learning_curves_{model_name.lower().replace(" ", "_")}')

    # =========================================================================
    # Promotion What-If Analysis
    # =========================================================================
    def plot_promotion_whatif(
        self,
        spend_levels: np.ndarray,
        predicted_sales: np.ndarray,
        current_spend: float,
        current_sales: float
    ):
        """What-if analysis: varying promotion spend."""
        fig, ax = plt.subplots(figsize=(12, 7))

        ax.plot(spend_levels, predicted_sales, 'o-', color=COLORS[0],
                linewidth=2, markersize=6)

        # Current point
        ax.scatter([current_spend], [current_sales], color=COLORS[3],
                  s=150, zorder=5, label='Current Level', edgecolors='black')

        # Optimal point (max marginal return)
        if len(predicted_sales) > 1:
            marginal = np.diff(predicted_sales) / np.diff(spend_levels)
            optimal_idx = np.argmax(marginal)
            ax.scatter(
                [spend_levels[optimal_idx]], [predicted_sales[optimal_idx]],
                color=COLORS[2], s=150, zorder=5, marker='*',
                label='Optimal Point', edgecolors='black'
            )

        ax.set_title('Promotion Spend What-If Analysis', fontweight='bold')
        ax.set_xlabel('Promotion Spend ($)')
        ax.set_ylabel('Predicted Units Sold')
        ax.legend()
        plt.tight_layout()
        self._save_fig(fig, '19_promotion_whatif')

    # =========================================================================
    # Regional Performance Dashboard
    # =========================================================================
    def plot_regional_dashboard(self, df: pd.DataFrame):
        """Multi-panel regional performance summary."""
        if 'region' not in df.columns or 'units' not in df.columns:
            return

        regions = df['region'].unique()
        n_regions = len(regions)
        if n_regions < 2:
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Total sales by region (pie)
        region_total = df.groupby('region')['units'].sum().sort_values(ascending=False)
        axes[0, 0].pie(
            region_total.values, labels=region_total.index,
            autopct='%1.1f%%', colors=COLORS[:len(region_total)],
            startangle=90
        )
        axes[0, 0].set_title('Market Share by Region', fontweight='bold')

        # 2. Monthly trends by region
        if 'date' in df.columns:
            for i, region in enumerate(regions[:5]):
                region_data = df[df['region'] == region]
                monthly = region_data.groupby(region_data['date'].dt.to_period('M'))['units'].sum()
                monthly.index = monthly.index.to_timestamp()
                axes[0, 1].plot(monthly.index, monthly.values,
                              color=COLORS[i % len(COLORS)], label=region, linewidth=1.5)
            axes[0, 1].set_title('Monthly Sales Trends by Region', fontweight='bold')
            axes[0, 1].legend(fontsize=9)
            axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. Average units per region (bar)
        region_avg = df.groupby('region')['units'].mean().sort_values(ascending=True)
        axes[1, 0].barh(
            range(len(region_avg)), region_avg.values,
            color=[COLORS[i % len(COLORS)] for i in range(len(region_avg))]
        )
        axes[1, 0].set_yticks(range(len(region_avg)))
        axes[1, 0].set_yticklabels(region_avg.index)
        axes[1, 0].set_title('Average Sales by Region', fontweight='bold')
        axes[1, 0].set_xlabel('Avg Units')

        # 4. Revenue by region (if available)
        if 'revenue' in df.columns:
            region_rev = df.groupby('region')['revenue'].sum().sort_values(ascending=True)
            axes[1, 1].barh(
                range(len(region_rev)), region_rev.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(region_rev))]
            )
            axes[1, 1].set_yticks(range(len(region_rev)))
            axes[1, 1].set_yticklabels(region_rev.index)
            axes[1, 1].set_title('Total Revenue by Region', fontweight='bold')
            axes[1, 1].set_xlabel('Revenue ($)')
        else:
            axes[1, 1].set_visible(False)

        fig.suptitle('Regional Performance Dashboard', fontweight='bold', y=1.01)
        plt.tight_layout()
        self._save_fig(fig, '20_regional_dashboard')

    # =========================================================================
    # Drug Performance Over Time
    # =========================================================================
    def plot_drug_trends(self, df: pd.DataFrame, top_n: int = 8):
        """Line chart of top drugs' sales over time."""
        if 'drug' not in df.columns or 'units' not in df.columns or 'date' not in df.columns:
            return

        # Top drugs by total sales
        top_drugs = df.groupby('drug')['units'].sum().nlargest(top_n).index.tolist()

        fig, ax = plt.subplots(figsize=(16, 7))

        for i, drug in enumerate(top_drugs):
            drug_data = df[df['drug'] == drug]
            monthly = drug_data.groupby(drug_data['date'].dt.to_period('M'))['units'].sum()
            monthly.index = monthly.index.to_timestamp()
            ax.plot(monthly.index, monthly.values, color=COLORS[i % len(COLORS)],
                   label=drug, linewidth=1.5, marker='o', markersize=3)

        ax.set_title(f'Top {top_n} Product Sales Trends', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Monthly Units Sold')
        ax.legend(loc='upper left', framealpha=0.9)
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        self._save_fig(fig, '21_drug_trends')

    # =========================================================================
    # Comprehensive Summary Dashboard
    # =========================================================================
    def plot_summary_dashboard(
        self,
        df: pd.DataFrame,
        best_model_name: str,
        best_mape: float,
        total_revenue: float,
        top_drug: str,
        top_region: str
    ):
        """Executive summary dashboard with key KPIs."""
        fig = plt.figure(figsize=(16, 10))

        # KPI cards at top
        kpi_data = [
            ('Best Model', best_model_name, ''),
            ('Forecast MAPE', f'{best_mape:.1f}%', ''),
            ('Total Revenue', f'${total_revenue:,.0f}', ''),
            ('Top Product', top_drug, ''),
            ('Top Region', top_region, ''),
        ]

        for i, (label, value, _) in enumerate(kpi_data):
            ax = fig.add_axes([0.02 + i * 0.195, 0.82, 0.18, 0.15])
            ax.text(0.5, 0.7, value, ha='center', va='center',
                   fontsize=14, fontweight='bold', color=COLORS[i % len(COLORS)])
            ax.text(0.5, 0.25, label, ha='center', va='center',
                   fontsize=10, color='gray')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.patch.set_facecolor('#f5f5f5')
            ax.patch.set_alpha(0.5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#ddd')

        # Sales trend
        ax_trend = fig.add_axes([0.08, 0.08, 0.55, 0.65])
        if 'date' in df.columns and 'units' in df.columns:
            daily = df.groupby('date')['units'].sum().reset_index().sort_values('date')
            daily['ma30'] = daily['units'].rolling(30, min_periods=1).mean()
            ax_trend.plot(daily['date'], daily['units'], alpha=0.2, color=COLORS[0])
            ax_trend.plot(daily['date'], daily['ma30'], color=COLORS[0], linewidth=2)
            ax_trend.set_title('Overall Sales Trend', fontweight='bold')
            ax_trend.set_xlabel('Date')
            ax_trend.set_ylabel('Units')

        # Product breakdown
        ax_prod = fig.add_axes([0.70, 0.08, 0.27, 0.65])
        if 'drug' in df.columns and 'units' in df.columns:
            drug_sales = df.groupby('drug')['units'].sum().sort_values(ascending=True).tail(8)
            ax_prod.barh(
                range(len(drug_sales)), drug_sales.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(drug_sales))]
            )
            ax_prod.set_yticks(range(len(drug_sales)))
            ax_prod.set_yticklabels(drug_sales.index, fontsize=9)
            ax_prod.set_title('Top Products', fontweight='bold')

        self._save_fig(fig, '22_summary_dashboard')
