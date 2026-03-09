"""
Preprocessor: Data cleaning, outlier detection, and transformation pipeline.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """Handles data cleaning, outlier detection, and transformation."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outlier_bounds: Dict[str, Tuple[float, float]] = {}
        self.imputation_values: Dict[str, float] = {}

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run full preprocessing pipeline.

        Args:
            df: Raw adapted DataFrame

        Returns:
            Cleaned and transformed DataFrame
        """
        logger.info(f"Starting preprocessing on {len(df):,} records")
        df = df.copy()

        df = self._ensure_dtypes(df)
        df = self._sort_data(df)
        df = self._remove_duplicates(df)
        df = self._handle_missing_values(df)
        df = self._detect_and_handle_outliers(df)
        df = self._add_revenue_column(df)
        df = self._extract_date_features(df)

        logger.info(f"Preprocessing complete: {len(df):,} records remaining")
        return df

    def _ensure_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure correct data types for all columns."""
        if 'date' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['date']):
                df['date'] = pd.to_datetime(df['date'], errors='coerce')

        numeric_cols = ['units', 'price', 'promotion']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        for col in ['drug', 'region']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()

        return df

    def _sort_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort by date for time series consistency."""
        if 'date' in df.columns:
            sort_cols = ['date']
            if 'drug' in df.columns:
                sort_cols.append('drug')
            if 'region' in df.columns:
                sort_cols.append('region')
            df = df.sort_values(sort_cols).reset_index(drop=True)
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows."""
        n_before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        n_removed = n_before - len(df)
        if n_removed > 0:
            logger.info(f"Removed {n_removed:,} duplicate rows")
        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values using appropriate strategies."""
        # Drop rows with missing dates
        if 'date' in df.columns:
            n_before = len(df)
            df = df.dropna(subset=['date'])
            n_dropped = n_before - len(df)
            if n_dropped > 0:
                logger.info(f"Dropped {n_dropped} rows with missing dates")

        # For units: fill with median per drug (if available)
        if 'units' in df.columns:
            if 'drug' in df.columns and df['units'].isna().any():
                medians = df.groupby('drug')['units'].transform('median')
                df['units'] = df['units'].fillna(medians)
            df['units'] = df['units'].fillna(df['units'].median())
            self.imputation_values['units'] = df['units'].median()

        # For price: fill with median per drug
        if 'price' in df.columns:
            if 'drug' in df.columns and df['price'].isna().any():
                medians = df.groupby('drug')['price'].transform('median')
                df['price'] = df['price'].fillna(medians)
            df['price'] = df['price'].fillna(df['price'].median())
            self.imputation_values['price'] = df['price'].median()

        # For promotion: fill with 0
        if 'promotion' in df.columns:
            df['promotion'] = df['promotion'].fillna(0)

        remaining = df.isna().sum()
        remaining = remaining[remaining > 0]
        if len(remaining) > 0:
            logger.warning(f"Remaining missing values:\n{remaining}")
            df = df.dropna()

        return df

    def _detect_and_handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect outliers using IQR method and cap them."""
        numeric_cols = ['units', 'price', 'promotion']
        existing = [c for c in numeric_cols if c in df.columns]

        for col in existing:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1

            lower = max(0, q1 - 3.0 * iqr)
            upper = q3 + 3.0 * iqr

            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if n_outliers > 0:
                logger.info(
                    f"Column '{col}': {n_outliers} outliers detected "
                    f"(bounds: [{lower:.2f}, {upper:.2f}]). Capping values."
                )
                df[col] = df[col].clip(lower=lower, upper=upper)

            self.outlier_bounds[col] = (lower, upper)

        return df

    def _add_revenue_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate revenue = units * price."""
        if 'units' in df.columns and 'price' in df.columns:
            df['revenue'] = df['units'] * df['price']
        return df

    def _extract_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract temporal features from date column."""
        if 'date' not in df.columns:
            return df

        df['year'] = df['date'].dt.year
        df['quarter'] = df['date'].dt.quarter
        df['month'] = df['date'].dt.month
        df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_month'] = df['date'].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)

        # Cyclical encoding for month and day_of_week
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    def get_preprocessing_summary(self, df: pd.DataFrame) -> str:
        """Generate preprocessing summary report."""
        lines = [
            "=" * 60,
            "PREPROCESSING SUMMARY",
            "=" * 60,
            f"Records: {len(df):,}",
            f"Columns: {len(df.columns)}",
            f"Date range: {df['date'].min().date()} to {df['date'].max().date()}" if 'date' in df.columns else "",
            "",
            "Outlier bounds applied:",
        ]
        for col, (lo, hi) in self.outlier_bounds.items():
            lines.append(f"  {col}: [{lo:.2f}, {hi:.2f}]")

        if self.imputation_values:
            lines.append("\nImputation values used:")
            for col, val in self.imputation_values.items():
                lines.append(f"  {col}: {val:.2f}")

        lines.append("=" * 60)
        return "\n".join(lines)
