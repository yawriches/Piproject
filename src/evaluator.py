"""
Evaluator: Comprehensive model evaluation metrics, comparison tables,
and business-oriented performance analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score
)
import json
import logging

logger = logging.getLogger(__name__)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 1.0) -> float:
    """Mean Absolute Percentage Error, excluding near-zero actuals."""
    mask = np.abs(y_true) > threshold
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def safe_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = (np.abs(y_true) + np.abs(y_pred))
    mask = denom != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error."""
    y_true_clip = np.clip(y_true, 0, None)
    y_pred_clip = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_true_clip) - np.log1p(y_pred_clip)) ** 2))


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of correct up/down direction predictions."""
    if len(y_true) < 2:
        return np.nan
    true_dir = np.diff(y_true) >= 0
    pred_dir = np.diff(y_pred) >= 0
    return np.mean(true_dir == pred_dir) * 100


def forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean error (positive = over-forecast, negative = under-forecast)."""
    return np.mean(y_pred - y_true)


class Evaluator:
    """Comprehensive model evaluation suite."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.results: Dict[str, Dict[str, float]] = {}
        self.segment_results: Dict[str, pd.DataFrame] = {}

    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str
    ) -> Dict[str, float]:
        """
        Calculate all metrics for a single model.

        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name: Name identifier for the model

        Returns:
            Dictionary of metric_name -> metric_value
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        # Remove NaN pairs
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        if len(y_true) == 0:
            logger.warning(f"No valid data for model '{model_name}'")
            return {}

        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MAPE': safe_mape(y_true, y_pred),
            'sMAPE': safe_smape(y_true, y_pred),
            'RMSLE': rmsle(y_true, y_pred),
            'R2': r2_score(y_true, y_pred),
            'Explained_Variance': explained_variance_score(y_true, y_pred),
            'Forecast_Bias': forecast_bias(y_true, y_pred),
            'Direction_Accuracy': direction_accuracy(y_true, y_pred),
            'N_Samples': float(len(y_true)),
        }

        # Adjusted R²
        n = len(y_true)
        # Use a reasonable p approximation
        p = 10
        if n > p + 1:
            metrics['Adjusted_R2'] = 1.0 - (1.0 - metrics['R2']) * (n - 1) / (n - p - 1)
        else:
            metrics['Adjusted_R2'] = metrics['R2']

        self.results[model_name] = metrics

        logger.info(
            f"Model '{model_name}': RMSE={metrics['RMSE']:.2f}, "
            f"MAE={metrics['MAE']:.2f}, MAPE={metrics['MAPE']:.2f}%, "
            f"R²={metrics['R2']:.4f}"
        )

        return metrics

    def evaluate_by_segment(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        model_name: str,
        segment_col: str = 'drug'
    ) -> pd.DataFrame:
        """
        Evaluate model performance by segment (drug, region, etc.).

        Args:
            df: DataFrame with segment column and actual 'units'
            y_pred: Model predictions (aligned with df)
            model_name: Model identifier
            segment_col: Column to segment by

        Returns:
            DataFrame with per-segment metrics
        """
        if segment_col not in df.columns or 'units' not in df.columns:
            return pd.DataFrame()

        df_eval = df.copy()
        df_eval['predicted'] = y_pred

        results = []
        for segment, group in df_eval.groupby(segment_col):
            y_t = group['units'].values
            y_p = group['predicted'].values

            if len(y_t) < 5:
                continue

            results.append({
                'segment': segment,
                'n_samples': len(y_t),
                'MAE': mean_absolute_error(y_t, y_p),
                'MAPE': safe_mape(y_t, y_p),
                'RMSE': np.sqrt(mean_squared_error(y_t, y_p)),
                'R2': r2_score(y_t, y_p) if len(y_t) > 1 else np.nan,
                'Bias': forecast_bias(y_t, y_p),
            })

        segment_df = pd.DataFrame(results)
        if len(segment_df) > 0:
            segment_df = segment_df.sort_values('MAPE').reset_index(drop=True)

        key = f"{model_name}_{segment_col}"
        self.segment_results[key] = segment_df
        return segment_df

    def get_comparison_table(self) -> pd.DataFrame:
        """
        Create a comparison table of all evaluated models.

        Returns:
            DataFrame with models as rows and metrics as columns,
            sorted by MAPE (ascending).
        """
        if not self.results:
            return pd.DataFrame()

        comparison = pd.DataFrame(self.results).T
        comparison.index.name = 'Model'

        # Sort by MAPE (lower is better)
        if 'MAPE' in comparison.columns:
            comparison = comparison.sort_values('MAPE')

        return comparison

    def get_best_model(self, metric: str = 'MAPE') -> str:
        """Return the name of the best-performing model."""
        comparison = self.get_comparison_table()
        if comparison.empty or metric not in comparison.columns:
            return ''

        # For R2/Explained_Variance, higher is better; for errors, lower is better
        higher_better = {'R2', 'Adjusted_R2', 'Explained_Variance', 'Direction_Accuracy'}
        if metric in higher_better:
            return comparison[metric].idxmax()
        return comparison[metric].idxmin()

    def save_results(self, output_dir: str = 'outputs/reports'):
        """Save evaluation results to files."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Comparison table
        comparison = self.get_comparison_table()
        if not comparison.empty:
            comparison.to_csv(out / 'model_comparison.csv')
            logger.info(f"Saved model comparison to {out / 'model_comparison.csv'}")

        # Segment results
        for key, df in self.segment_results.items():
            if not df.empty:
                df.to_csv(out / f'segment_results_{key}.csv', index=False)

        # Raw metrics as JSON
        metrics_json = {}
        for model, metrics in self.results.items():
            metrics_json[model] = {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in metrics.items()
            }
        with open(out / 'evaluation_metrics.json', 'w') as f:
            json.dump(metrics_json, f, indent=2)
        logger.info(f"Saved evaluation metrics to {out / 'evaluation_metrics.json'}")

    def generate_report(self) -> str:
        """Generate a comprehensive evaluation report."""
        lines = [
            "=" * 80,
            "MODEL EVALUATION REPORT",
            "=" * 80, ""
        ]

        comparison = self.get_comparison_table()
        if comparison.empty:
            lines.append("No models evaluated yet.")
            return "\n".join(lines)

        # Overview
        best_model = self.get_best_model('MAPE')
        lines.append(f"Best model (by MAPE): {best_model}")
        lines.append(f"Number of models evaluated: {len(self.results)}")
        lines.append("")

        # Comparison table
        lines.append("MODEL COMPARISON (sorted by MAPE):")
        lines.append("-" * 80)

        display_cols = ['RMSE', 'MAE', 'MAPE', 'sMAPE', 'R2', 'Direction_Accuracy', 'Forecast_Bias']
        existing_cols = [c for c in display_cols if c in comparison.columns]

        header = f"{'Model':<25s}"
        for col in existing_cols:
            header += f"{col:>12s}"
        lines.append(header)
        lines.append("-" * 80)

        for model_name, row in comparison.iterrows():
            line = f"{model_name:<25s}"
            for col in existing_cols:
                val = row.get(col, np.nan)
                if pd.isna(val):
                    line += f"{'N/A':>12s}"
                elif col in ('MAPE', 'sMAPE', 'Direction_Accuracy'):
                    line += f"{val:>11.2f}%"
                elif col == 'R2':
                    line += f"{val:>12.4f}"
                else:
                    line += f"{val:>12.2f}"
            lines.append(line)

        # Best model highlight
        if best_model:
            best_metrics = self.results.get(best_model, {})
            lines.extend([
                "",
                f"BEST MODEL: {best_model}",
                "-" * 40,
                f"  MAPE:   {best_metrics.get('MAPE', 0):.2f}%",
                f"  RMSE:   {best_metrics.get('RMSE', 0):.2f}",
                f"  MAE:    {best_metrics.get('MAE', 0):.2f}",
                f"  R²:     {best_metrics.get('R2', 0):.4f}",
                f"  Bias:   {best_metrics.get('Forecast_Bias', 0):.2f}",
            ])

        # Segment summaries
        if self.segment_results:
            lines.extend(["", "SEGMENT-LEVEL PERFORMANCE:", "-" * 80])
            for key, df in self.segment_results.items():
                if df.empty:
                    continue
                lines.append(f"\n  {key}:")
                best_seg = df.iloc[0]
                worst_seg = df.iloc[-1]
                lines.append(f"    Best segment:  {best_seg['segment']} (MAPE={best_seg['MAPE']:.2f}%)")
                lines.append(f"    Worst segment: {worst_seg['segment']} (MAPE={worst_seg['MAPE']:.2f}%)")
                lines.append(f"    Average MAPE:  {df['MAPE'].mean():.2f}%")

        lines.append("\n" + "=" * 80)
        return "\n".join(lines)
