"""
Data Validator: Schema validation and data quality checks for pharmaceutical sales data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates pharmaceutical sales data against configurable rules."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.validation_rules = config.get('validation', {})

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
        """
        Run all validation checks on the dataframe.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, error_messages, warning_messages)
        """
        errors = []
        warnings = []

        errors.extend(self._check_required_columns(df))
        errors.extend(self._check_row_count(df))
        errors.extend(self._check_date_range(df))
        warnings.extend(self._check_cardinality(df))
        warnings.extend(self._check_numeric_ranges(df))
        warnings.extend(self._check_missing_values(df))
        warnings.extend(self._check_duplicates(df))
        warnings.extend(self._check_data_consistency(df))

        is_valid = len(errors) == 0

        if is_valid:
            logger.info("Data validation PASSED")
        else:
            logger.error(f"Data validation FAILED with {len(errors)} error(s)")

        for w in warnings:
            logger.warning(f"Validation warning: {w}")

        return is_valid, errors, warnings

    def _check_required_columns(self, df: pd.DataFrame) -> List[str]:
        """Check that minimum required columns exist."""
        errors = []
        # At minimum we need date and at least one value column
        if 'date' not in df.columns:
            errors.append("Missing required column: 'date'")
        if 'units' not in df.columns and 'drug' not in df.columns:
            errors.append("Missing required columns: need at least 'units' or 'drug'")
        return errors

    def _check_row_count(self, df: pd.DataFrame) -> List[str]:
        """Check minimum number of rows."""
        min_rows = self.validation_rules.get('min_rows', 100)
        if len(df) < min_rows:
            return [f"Insufficient data: {len(df)} rows (minimum: {min_rows})"]
        return []

    def _check_date_range(self, df: pd.DataFrame) -> List[str]:
        """Check minimum date range."""
        if 'date' not in df.columns:
            return []
        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            return ["Date column is not in datetime format"]

        date_range_months = (df['date'].max() - df['date'].min()).days / 30.0
        min_months = self.validation_rules.get('min_date_range_months', 6)

        if date_range_months < min_months:
            return [
                f"Insufficient date range: {date_range_months:.1f} months "
                f"(minimum: {min_months})"
            ]
        return []

    def _check_cardinality(self, df: pd.DataFrame) -> List[str]:
        """Check for excessive unique values in categorical columns."""
        warnings = []
        max_categories = self.validation_rules.get('max_categories', {})

        for col, max_val in max_categories.items():
            if col in df.columns:
                n_unique = df[col].nunique()
                if n_unique > max_val:
                    warnings.append(
                        f"High cardinality in '{col}': {n_unique} unique values "
                        f"(expected < {max_val})"
                    )
        return warnings

    def _check_numeric_ranges(self, df: pd.DataFrame) -> List[str]:
        """Check that numeric values fall within expected ranges."""
        warnings = []
        numeric_ranges = self.validation_rules.get('numeric_ranges', {})

        for col, bounds in numeric_ranges.items():
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                min_val, max_val = bounds
                below = (df[col] < min_val).sum()
                above = (df[col] > max_val).sum()

                if below > 0:
                    warnings.append(f"'{col}': {below} values below minimum {min_val}")
                if above > 0:
                    warnings.append(f"'{col}': {above} values above maximum {max_val}")
        return warnings

    def _check_missing_values(self, df: pd.DataFrame) -> List[str]:
        """Check for excessive missing values."""
        warnings = []
        threshold = self.validation_rules.get('missing_threshold', 0.5)

        for col in df.columns:
            missing_pct = df[col].isna().sum() / len(df)
            if missing_pct > threshold:
                warnings.append(
                    f"'{col}' has {missing_pct:.1%} missing values "
                    f"(threshold: {threshold:.1%})"
                )
        return warnings

    def _check_duplicates(self, df: pd.DataFrame) -> List[str]:
        """Check for duplicate rows."""
        warnings = []
        n_dupes = df.duplicated().sum()
        if n_dupes > 0:
            pct = n_dupes / len(df)
            warnings.append(f"Found {n_dupes} duplicate rows ({pct:.1%} of data)")
        return warnings

    def _check_data_consistency(self, df: pd.DataFrame) -> List[str]:
        """Check for logical inconsistencies."""
        warnings = []

        if 'units' in df.columns and pd.api.types.is_numeric_dtype(df['units']):
            neg = (df['units'] < 0).sum()
            if neg > 0:
                warnings.append(f"Found {neg} negative values in 'units' column")

        if 'price' in df.columns and pd.api.types.is_numeric_dtype(df['price']):
            neg = (df['price'] < 0).sum()
            if neg > 0:
                warnings.append(f"Found {neg} negative values in 'price' column")

        if 'date' in df.columns and pd.api.types.is_datetime64_any_dtype(df['date']):
            future = (df['date'] > pd.Timestamp.now()).sum()
            if future > 0:
                warnings.append(f"Found {future} records with future dates")

        return warnings


def generate_validation_summary(df: pd.DataFrame) -> str:
    """Generate a quick data quality summary."""
    lines = [
        "=" * 60,
        "DATA QUALITY SUMMARY",
        "=" * 60,
        f"Total records: {len(df):,}",
        f"Columns: {len(df.columns)}",
        f"Date range: {df['date'].min()} to {df['date'].max()}" if 'date' in df.columns else "",
    ]

    if 'drug' in df.columns:
        lines.append(f"Unique drugs: {df['drug'].nunique()}")
    if 'region' in df.columns:
        lines.append(f"Unique regions: {df['region'].nunique()}")

    lines.append("\nMissing values:")
    for col in df.columns:
        missing = df[col].isna().sum()
        if missing > 0:
            lines.append(f"  {col}: {missing} ({missing/len(df):.1%})")

    if df.select_dtypes(include=[np.number]).columns.tolist():
        lines.append("\nNumeric summary:")
        for col in df.select_dtypes(include=[np.number]).columns:
            lines.append(
                f"  {col}: mean={df[col].mean():.2f}, "
                f"std={df[col].std():.2f}, "
                f"min={df[col].min():.2f}, "
                f"max={df[col].max():.2f}"
            )

    lines.append("=" * 60)
    return "\n".join(lines)
