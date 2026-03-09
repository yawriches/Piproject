"""
Exploratory Data Analysis: Comprehensive visualizations and statistical summaries
for pharmaceutical sales data.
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

warnings.filterwarnings('ignore', category=FutureWarning)

logger = logging.getLogger(__name__)

# Consistent styling
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B',
          '#44BBA4', '#E94F37', '#393E41', '#5C946E', '#7B2D8E']
FIG_SIZE = (14, 7)
DPI = 150


def setup_plot_style(config: Optional[Dict] = None):
    """Configure matplotlib for publication-quality plots."""
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        plt.style.use('ggplot')

    plt.rcParams.update({
        'figure.figsize': FIG_SIZE,
        'figure.dpi': DPI,
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
        'savefig.bbox': 'tight',
        'savefig.dpi': DPI,
    })


class EDA:
    """Generates comprehensive exploratory analysis for pharmaceutical sales data."""

    def __init__(self, config: Dict[str, Any], output_dir: str = 'outputs/figures'):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_plot_style(config.get('visualization'))
        self.insights: List[str] = []

    def run_full_eda(self, df: pd.DataFrame) -> List[str]:
        """
        Run all EDA analyses and save plots.

        Args:
            df: Preprocessed DataFrame

        Returns:
            List of key insights discovered
        """
        logger.info("Starting Exploratory Data Analysis...")

        self._plot_overall_sales_trend(df)
        self._plot_time_series_decomposition(df)
        self._plot_distributions(df)
        self._plot_categorical_analysis(df)
        self._plot_correlation_heatmap(df)
        self._plot_scatter_analysis(df)
        self._plot_seasonal_patterns(df)
        self._plot_regional_heatmap(df)
        self._plot_product_portfolio(df)
        self._plot_promotion_effectiveness(df)
        self._generate_statistical_summary(df)

        logger.info(f"EDA complete. {len(self.insights)} insights discovered.")
        return self.insights

    def _save_fig(self, fig: plt.Figure, name: str):
        """Save figure to output directory."""
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        logger.info(f"Saved: {path}")

    # =========================================================================
    # 1. Overall Sales Trend
    # =========================================================================
    def _plot_overall_sales_trend(self, df: pd.DataFrame):
        """Time series plot of overall sales with peak/trough annotations."""
        if 'date' not in df.columns or 'units' not in df.columns:
            return

        daily = df.groupby('date')['units'].sum().reset_index()
        daily = daily.sort_values('date')

        # 30-day rolling average
        daily['rolling_30'] = daily['units'].rolling(30, min_periods=1).mean()

        fig, ax = plt.subplots(figsize=(16, 7))
        ax.plot(daily['date'], daily['units'], alpha=0.3, color=COLORS[0], label='Daily Sales')
        ax.plot(daily['date'], daily['rolling_30'], color=COLORS[1], linewidth=2, label='30-Day MA')

        # Annotate peak and trough
        peak_idx = daily['rolling_30'].idxmax()
        trough_idx = daily['rolling_30'].idxmin()

        if pd.notna(peak_idx):
            peak = daily.loc[peak_idx]
            ax.annotate(
                f"Peak: {peak['rolling_30']:.0f}",
                xy=(peak['date'], peak['rolling_30']),
                xytext=(20, 20), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color=COLORS[3]),
                fontsize=10, color=COLORS[3], fontweight='bold'
            )

        if pd.notna(trough_idx):
            trough = daily.loc[trough_idx]
            ax.annotate(
                f"Trough: {trough['rolling_30']:.0f}",
                xy=(trough['date'], trough['rolling_30']),
                xytext=(20, -25), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color=COLORS[2]),
                fontsize=10, color=COLORS[2], fontweight='bold'
            )

        ax.set_title('Overall Sales Trend with 30-Day Moving Average', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Total Units Sold')
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)

        total_units = daily['units'].sum()
        avg_daily = daily['units'].mean()
        self.insights.append(
            f"Total units sold: {total_units:,.0f} | "
            f"Average daily: {avg_daily:,.0f}"
        )

        self._save_fig(fig, '01_overall_sales_trend')

    # =========================================================================
    # 2. Time Series Decomposition
    # =========================================================================
    def _plot_time_series_decomposition(self, df: pd.DataFrame):
        """Decompose time series into trend, seasonality, residual."""
        if 'date' not in df.columns or 'units' not in df.columns:
            return

        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            daily = df.groupby('date')['units'].sum().reset_index()
            daily = daily.set_index('date').asfreq('D')
            daily['units'] = daily['units'].interpolate(method='linear')

            if len(daily) < 60:
                logger.warning("Not enough data for seasonal decomposition (need 60+ days)")
                return

            period = min(30, len(daily) // 3)
            decomposition = seasonal_decompose(daily['units'], model='additive', period=period)

            fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
            components = [
                (decomposition.observed, 'Observed', COLORS[0]),
                (decomposition.trend, 'Trend', COLORS[1]),
                (decomposition.seasonal, 'Seasonal', COLORS[2]),
                (decomposition.resid, 'Residual', COLORS[3]),
            ]

            for ax, (data, title, color) in zip(axes, components):
                ax.plot(data, color=color, linewidth=1.2)
                ax.set_ylabel(title)
                ax.set_title(title, fontweight='bold', loc='left')

            fig.suptitle('Time Series Decomposition (Additive)', fontweight='bold', y=1.01)
            plt.tight_layout()
            self._save_fig(fig, '02_time_series_decomposition')

        except Exception as e:
            logger.warning(f"Could not perform decomposition: {e}")

    # =========================================================================
    # 3. Distribution Analysis
    # =========================================================================
    def _plot_distributions(self, df: pd.DataFrame):
        """Histograms, box plots, KDE for numerical features."""
        numeric_cols = ['units', 'price', 'promotion', 'revenue']
        existing = [c for c in numeric_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

        if not existing:
            return

        n_cols = len(existing)
        fig, axes = plt.subplots(2, n_cols, figsize=(5 * n_cols, 10))
        if n_cols == 1:
            axes = axes.reshape(-1, 1)

        for i, col in enumerate(existing):
            data = df[col].dropna()

            # Histogram + KDE
            axes[0, i].hist(data, bins=50, alpha=0.7, color=COLORS[i % len(COLORS)], edgecolor='white')
            ax_twin = axes[0, i].twinx()
            try:
                data.plot.kde(ax=ax_twin, color=COLORS[3], linewidth=2)
            except Exception:
                pass
            ax_twin.set_ylabel('')
            ax_twin.set_yticks([])
            axes[0, i].set_title(f'{col} Distribution', fontweight='bold')
            axes[0, i].set_xlabel(col)

            # Stats annotation
            stats_text = (
                f"Mean: {data.mean():.1f}\n"
                f"Median: {data.median():.1f}\n"
                f"Std: {data.std():.1f}\n"
                f"Skew: {data.skew():.2f}"
            )
            axes[0, i].annotate(
                stats_text, xy=(0.95, 0.95), xycoords='axes fraction',
                ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )

            # Box plot
            axes[1, i].boxplot(data, vert=True, patch_artist=True,
                             boxprops=dict(facecolor=COLORS[i % len(COLORS)], alpha=0.7))
            axes[1, i].set_title(f'{col} Box Plot', fontweight='bold')
            axes[1, i].set_ylabel(col)

        fig.suptitle('Distribution Analysis of Numerical Features', fontweight='bold', y=1.01)
        plt.tight_layout()
        self._save_fig(fig, '03_distributions')

    # =========================================================================
    # 4. Categorical Analysis
    # =========================================================================
    def _plot_categorical_analysis(self, df: pd.DataFrame):
        """Bar charts for sales by drug and region."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Sales by drug
        if 'drug' in df.columns and 'units' in df.columns:
            drug_sales = df.groupby('drug')['units'].sum().sort_values(ascending=True)
            top_n = min(15, len(drug_sales))
            drug_top = drug_sales.tail(top_n)

            bars = axes[0].barh(
                range(len(drug_top)), drug_top.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(drug_top))]
            )
            axes[0].set_yticks(range(len(drug_top)))
            axes[0].set_yticklabels(drug_top.index)
            axes[0].set_title('Top Products by Total Units Sold', fontweight='bold')
            axes[0].set_xlabel('Total Units')

            # Add value labels
            for bar, val in zip(bars, drug_top.values):
                axes[0].text(
                    bar.get_width() + drug_top.max() * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:,.0f}', va='center', fontsize=9
                )

            top_drug = drug_sales.index[-1]
            top_units = drug_sales.iloc[-1]
            self.insights.append(
                f"Top product: {top_drug} with {top_units:,.0f} total units"
            )

        # Sales by region
        if 'region' in df.columns and 'units' in df.columns:
            region_sales = df.groupby('region')['units'].sum().sort_values(ascending=True)
            bars = axes[1].barh(
                range(len(region_sales)), region_sales.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(region_sales))]
            )
            axes[1].set_yticks(range(len(region_sales)))
            axes[1].set_yticklabels(region_sales.index)
            axes[1].set_title('Sales by Region', fontweight='bold')
            axes[1].set_xlabel('Total Units')

            for bar, val in zip(bars, region_sales.values):
                axes[1].text(
                    bar.get_width() + region_sales.max() * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:,.0f}', va='center', fontsize=9
                )

        plt.tight_layout()
        self._save_fig(fig, '04_categorical_analysis')

    # =========================================================================
    # 5. Correlation Heatmap
    # =========================================================================
    def _plot_correlation_heatmap(self, df: pd.DataFrame):
        """Correlation matrix for numerical features."""
        numeric_df = df.select_dtypes(include=[np.number])
        # Select important columns only
        important = ['units', 'price', 'promotion', 'revenue',
                     'month', 'quarter', 'day_of_week', 'is_weekend',
                     'monthly_seasonality_index', 'has_promotion']
        cols = [c for c in important if c in numeric_df.columns]
        if len(cols) < 3:
            cols = numeric_df.columns[:15].tolist()

        corr = numeric_df[cols].corr()

        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            vmin=-1, vmax=1,
            annot_kws={'size': 9}
        )
        ax.set_title('Feature Correlation Heatmap', fontweight='bold', pad=20)
        plt.tight_layout()
        self._save_fig(fig, '05_correlation_heatmap')

        # Find strongest correlations with units (exclude revenue which is derived)
        if 'units' in corr.columns:
            corr_units = corr['units'].drop(['units', 'revenue'], errors='ignore').abs().sort_values(ascending=False)
            if len(corr_units) > 0:
                top_feature = corr_units.index[0]
                top_corr = corr_units.iloc[0]
                self.insights.append(
                    f"Strongest correlation with units: {top_feature} (r={top_corr:.3f})"
                )

    # =========================================================================
    # 6. Scatter Analysis
    # =========================================================================
    def _plot_scatter_analysis(self, df: pd.DataFrame):
        """Price vs units and promotion vs sales scatter plots."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Price vs Units
        if 'price' in df.columns and 'units' in df.columns:
            sample = df.sample(n=min(2000, len(df)), random_state=42)
            axes[0].scatter(
                sample['price'], sample['units'],
                alpha=0.3, s=15, color=COLORS[0]
            )

            # Trend line
            z = np.polyfit(sample['price'].values, sample['units'].values, 1)
            p = np.poly1d(z)
            x_range = np.linspace(sample['price'].min(), sample['price'].max(), 100)
            axes[0].plot(x_range, p(x_range), color=COLORS[3], linewidth=2, linestyle='--',
                        label=f'Trend (slope={z[0]:.2f})')

            axes[0].set_title('Price vs Units Sold', fontweight='bold')
            axes[0].set_xlabel('Price')
            axes[0].set_ylabel('Units Sold')
            axes[0].legend()

        # Promotion vs Units
        if 'promotion' in df.columns and 'units' in df.columns:
            promo_data = df[df['promotion'] > 0].copy()
            if len(promo_data) > 0:
                sample = promo_data.sample(n=min(2000, len(promo_data)), random_state=42)
                axes[1].scatter(
                    sample['promotion'], sample['units'],
                    alpha=0.3, s=15, color=COLORS[2]
                )

                z = np.polyfit(sample['promotion'].values, sample['units'].values, 1)
                p = np.poly1d(z)
                x_range = np.linspace(sample['promotion'].min(), sample['promotion'].max(), 100)
                axes[1].plot(x_range, p(x_range), color=COLORS[3], linewidth=2, linestyle='--',
                            label=f'Trend (slope={z[0]:.4f})')

                axes[1].set_title('Promotion Spend vs Units Sold', fontweight='bold')
                axes[1].set_xlabel('Promotion Spend ($)')
                axes[1].set_ylabel('Units Sold')
                axes[1].legend()

        plt.tight_layout()
        self._save_fig(fig, '06_scatter_analysis')

    # =========================================================================
    # 7. Seasonal Patterns
    # =========================================================================
    def _plot_seasonal_patterns(self, df: pd.DataFrame):
        """Monthly and quarterly sales aggregations with error bars."""
        if 'units' not in df.columns:
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Monthly pattern
        if 'month' in df.columns:
            monthly = df.groupby('month')['units'].agg(['mean', 'std']).reset_index()
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

            axes[0].bar(
                monthly['month'], monthly['mean'],
                yerr=monthly['std'], capsize=4,
                color=COLORS[0], alpha=0.8, edgecolor='white'
            )
            axes[0].set_xticks(range(1, 13))
            axes[0].set_xticklabels(month_names)
            axes[0].set_title('Average Monthly Sales', fontweight='bold')
            axes[0].set_xlabel('Month')
            axes[0].set_ylabel('Average Units')

            # Highlight peak month
            peak_month = monthly.loc[monthly['mean'].idxmax()]
            axes[0].bar(
                [peak_month['month']], [peak_month['mean']],
                color=COLORS[3], alpha=0.9, edgecolor='white'
            )

            peak_name = month_names[int(peak_month['month']) - 1]
            self.insights.append(f"Peak sales month: {peak_name}")

        # Quarterly pattern
        if 'quarter' in df.columns:
            quarterly = df.groupby('quarter')['units'].agg(['mean', 'std']).reset_index()
            q_labels = ['Q1', 'Q2', 'Q3', 'Q4']

            axes[1].bar(
                quarterly['quarter'], quarterly['mean'],
                yerr=quarterly['std'], capsize=4,
                color=COLORS[1], alpha=0.8, edgecolor='white'
            )
            axes[1].set_xticks([1, 2, 3, 4])
            axes[1].set_xticklabels(q_labels)
            axes[1].set_title('Average Quarterly Sales', fontweight='bold')
            axes[1].set_xlabel('Quarter')
            axes[1].set_ylabel('Average Units')

        plt.tight_layout()
        self._save_fig(fig, '07_seasonal_patterns')

    # =========================================================================
    # 8. Regional Heatmap
    # =========================================================================
    def _plot_regional_heatmap(self, df: pd.DataFrame):
        """Heatmap of sales performance by region and time."""
        if 'region' not in df.columns or 'units' not in df.columns:
            return
        if 'year' not in df.columns or 'month' not in df.columns:
            return

        df['year_month'] = df['year'].astype(str) + '-' + df['month'].astype(str).str.zfill(2)

        # Aggregate: average units per region per year-month
        pivot = df.groupby(['region', 'year_month'])['units'].mean().reset_index()
        pivot_table = pivot.pivot(index='region', columns='year_month', values='units')

        # Limit columns if too many
        if pivot_table.shape[1] > 24:
            pivot_table = pivot_table.iloc[:, -24:]

        fig, ax = plt.subplots(figsize=(max(16, pivot_table.shape[1] * 0.5), 6))
        sns.heatmap(
            pivot_table, cmap='YlOrRd', annot=False, ax=ax,
            linewidths=0.5, cbar_kws={'label': 'Avg Units'}
        )
        ax.set_title('Regional Sales Performance Over Time', fontweight='bold')
        ax.set_xlabel('Year-Month')
        ax.set_ylabel('Region')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        df.drop(columns=['year_month'], inplace=True, errors='ignore')
        self._save_fig(fig, '08_regional_heatmap')

    # =========================================================================
    # 9. Product Portfolio Matrix (BCG-style)
    # =========================================================================
    def _plot_product_portfolio(self, df: pd.DataFrame):
        """BCG-style matrix: growth rate vs market share."""
        if 'drug' not in df.columns or 'units' not in df.columns:
            return
        if 'year' not in df.columns:
            return

        years = sorted(df['year'].unique())
        if len(years) < 2:
            logger.warning("Need at least 2 years for BCG matrix")
            return

        # Calculate growth and share per drug
        annual = df.groupby(['drug', 'year'])['units'].sum().reset_index()
        latest = annual[annual['year'] == years[-1]].set_index('drug')['units']
        previous = annual[annual['year'] == years[-2]].set_index('drug')['units']

        drugs = latest.index.intersection(previous.index)
        if len(drugs) == 0:
            return

        growth = ((latest[drugs] - previous[drugs]) / previous[drugs].replace(0, 1)) * 100
        total_latest = latest[drugs].sum()
        share = (latest[drugs] / total_latest) * 100 if total_latest > 0 else latest[drugs] * 0

        fig, ax = plt.subplots(figsize=(12, 10))
        sizes = share.values * 50 + 100  # Bubble size proportional to share

        scatter = ax.scatter(
            share.values, growth.values, s=sizes,
            c=growth.values, cmap='RdYlGn', alpha=0.7, edgecolors='gray', linewidth=1
        )

        for drug in drugs:
            ax.annotate(
                drug, (share[drug], growth[drug]),
                textcoords='offset points', xytext=(5, 5), fontsize=9
            )

        # Quadrant lines
        ax.axhline(y=growth.median(), color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=share.median(), color='gray', linestyle='--', alpha=0.5)

        # Labels for quadrants
        ax.text(share.max() * 0.8, growth.max() * 0.9, 'STARS', fontsize=12, fontweight='bold', alpha=0.3)
        ax.text(share.min(), growth.max() * 0.9, 'QUESTION\nMARKS', fontsize=12, fontweight='bold', alpha=0.3)
        ax.text(share.max() * 0.8, growth.min() * 0.9, 'CASH\nCOWS', fontsize=12, fontweight='bold', alpha=0.3)
        ax.text(share.min(), growth.min() * 0.9, 'DOGS', fontsize=12, fontweight='bold', alpha=0.3)

        ax.set_title('Product Portfolio Matrix (BCG)', fontweight='bold')
        ax.set_xlabel('Market Share (%)')
        ax.set_ylabel('YoY Growth Rate (%)')
        plt.colorbar(scatter, label='Growth Rate (%)')
        plt.tight_layout()
        self._save_fig(fig, '09_product_portfolio_bcg')

        # Identify stars
        stars = [d for d in drugs if growth[d] > growth.median() and share[d] > share.median()]
        if stars:
            self.insights.append(f"Star products (high growth, high share): {', '.join(stars)}")

    # =========================================================================
    # 10. Promotion Effectiveness
    # =========================================================================
    def _plot_promotion_effectiveness(self, df: pd.DataFrame):
        """Promotion ROI curves and effectiveness analysis."""
        if 'promotion' not in df.columns or 'units' not in df.columns:
            return

        promo_data = df[df['promotion'] > 0].copy()
        if len(promo_data) < 10:
            logger.warning("Insufficient promotion data for analysis")
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Binned ROI curve
        promo_data['promo_bin'] = pd.qcut(promo_data['promotion'], q=10, duplicates='drop')
        binned = promo_data.groupby('promo_bin', observed=True).agg(
            avg_spend=('promotion', 'mean'),
            avg_units=('units', 'mean'),
            count=('units', 'count')
        ).reset_index()

        axes[0].plot(binned['avg_spend'], binned['avg_units'], 'o-',
                    color=COLORS[0], markersize=8, linewidth=2)
        axes[0].fill_between(binned['avg_spend'], binned['avg_units'],
                            alpha=0.1, color=COLORS[0])
        axes[0].set_title('Promotion Spend vs Average Sales', fontweight='bold')
        axes[0].set_xlabel('Average Promotion Spend ($)')
        axes[0].set_ylabel('Average Units Sold')

        # ROI by drug
        if 'drug' in df.columns:
            drug_roi = promo_data.groupby('drug').apply(
                lambda g: g['units'].sum() / g['promotion'].sum() if g['promotion'].sum() > 0 else 0,
                include_groups=False
            ).sort_values(ascending=True)

            top_n = min(10, len(drug_roi))
            drug_roi_top = drug_roi.tail(top_n)

            axes[1].barh(
                range(len(drug_roi_top)), drug_roi_top.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(drug_roi_top))]
            )
            axes[1].set_yticks(range(len(drug_roi_top)))
            axes[1].set_yticklabels(drug_roi_top.index)
            axes[1].set_title('Promotion ROI by Product', fontweight='bold')
            axes[1].set_xlabel('Units per Dollar Spent')

            best_roi_drug = drug_roi_top.index[-1]
            self.insights.append(
                f"Best promotion ROI: {best_roi_drug} "
                f"({drug_roi_top.iloc[-1]:.3f} units/$)"
            )

        plt.tight_layout()
        self._save_fig(fig, '10_promotion_effectiveness')

    # =========================================================================
    # Statistical Summary
    # =========================================================================
    def _generate_statistical_summary(self, df: pd.DataFrame):
        """Generate and save comprehensive statistical summary."""
        lines = [
            "=" * 80,
            "STATISTICAL SUMMARY",
            "=" * 80, ""
        ]

        # Basic stats
        lines.append("DATASET OVERVIEW:")
        lines.append(f"  Total records: {len(df):,}")
        lines.append(f"  Columns: {len(df.columns)}")

        if 'date' in df.columns:
            lines.append(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
            lines.append(f"  Total days: {(df['date'].max() - df['date'].min()).days}")

        if 'drug' in df.columns:
            lines.append(f"  Unique products: {df['drug'].nunique()}")
        if 'region' in df.columns:
            lines.append(f"  Unique regions: {df['region'].nunique()}")

        # Numerical summaries
        numeric_cols = ['units', 'price', 'promotion', 'revenue']
        existing = [c for c in numeric_cols if c in df.columns]

        if existing:
            lines.extend(["", "NUMERICAL SUMMARIES:", "-" * 60])
            for col in existing:
                data = df[col].dropna()
                lines.append(f"\n  {col.upper()}:")
                lines.append(f"    Mean:   {data.mean():>12,.2f}")
                lines.append(f"    Median: {data.median():>12,.2f}")
                lines.append(f"    Std:    {data.std():>12,.2f}")
                lines.append(f"    Min:    {data.min():>12,.2f}")
                lines.append(f"    Max:    {data.max():>12,.2f}")
                lines.append(f"    Skew:   {data.skew():>12,.3f}")
                lines.append(f"    Kurt:   {data.kurtosis():>12,.3f}")

        # Insights
        lines.extend(["", "KEY INSIGHTS:", "-" * 60])
        for i, insight in enumerate(self.insights, 1):
            lines.append(f"  {i}. {insight}")

        lines.append("\n" + "=" * 80)

        summary_text = "\n".join(lines)

        # Save report
        report_path = Path('outputs/reports/eda_summary.txt')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(summary_text)
        logger.info(f"EDA summary saved to {report_path}")
