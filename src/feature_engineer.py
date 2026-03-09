"""
Feature Engineer: Creates lag features, rolling statistics, seasonality indices,
promotion ROI, price elasticity proxies, and market concentration metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates predictive features from pharmaceutical sales data."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        features_cfg = config.get('features', {})
        self.lag_periods: List[int] = features_cfg.get('lag_periods', [7, 14, 30, 90])
        self.rolling_windows: List[int] = features_cfg.get('rolling_windows', [7, 30, 90])
        self.created_features: List[str] = []

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full feature engineering pipeline.

        Args:
            df: Preprocessed DataFrame with date features already extracted

        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering...")
        df = df.copy()

        # Need aggregated time series for lag/rolling features
        # Group by date + drug (+ region if useful) for feature creation
        has_drug = 'drug' in df.columns
        has_region = 'region' in df.columns
        has_units = 'units' in df.columns
        has_price = 'price' in df.columns
        has_promo = 'promotion' in df.columns

        if has_units and has_drug:
            df = self._create_lag_features(df)
            df = self._create_rolling_features(df)

        if has_units:
            df = self._create_seasonality_indices(df)

        if has_promo and has_units:
            df = self._create_promotion_features(df)

        if has_price and has_units:
            df = self._create_price_features(df)

        if has_units and has_drug:
            df = self._create_yoy_growth(df)

        if has_units and has_drug and has_region:
            df = self._create_market_concentration(df)

        # Encode categorical variables
        df = self._encode_categoricals(df)

        # Drop rows with NaN from lag/rolling (initial window periods)
        n_before = len(df)
        df = df.dropna().reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            logger.info(
                f"Dropped {n_dropped:,} rows with NaN from lag/rolling features "
                f"({len(df):,} remaining)"
            )

        logger.info(f"Feature engineering complete: {len(self.created_features)} new features created")
        return df

    def _create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lag features for units sold, grouped by drug."""
        logger.info(f"Creating lag features: {self.lag_periods}")

        df = df.sort_values(['drug', 'date']).reset_index(drop=True)

        for lag in self.lag_periods:
            col_name = f'units_lag_{lag}'
            df[col_name] = df.groupby('drug')['units'].shift(lag)
            self.created_features.append(col_name)

        # Also create lag for revenue if available
        if 'revenue' in df.columns:
            for lag in self.lag_periods[:2]:  # Only short lags for revenue
                col_name = f'revenue_lag_{lag}'
                df[col_name] = df.groupby('drug')['revenue'].shift(lag)
                self.created_features.append(col_name)

        return df

    def _create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create rolling mean, std, min, max features."""
        logger.info(f"Creating rolling features: windows={self.rolling_windows}")

        df = df.sort_values(['drug', 'date']).reset_index(drop=True)

        for window in self.rolling_windows:
            # Rolling mean
            col_mean = f'units_rolling_mean_{window}'
            df[col_mean] = df.groupby('drug')['units'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
            )
            self.created_features.append(col_mean)

            # Rolling std
            col_std = f'units_rolling_std_{window}'
            df[col_std] = df.groupby('drug')['units'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=2).std()
            )
            self.created_features.append(col_std)

            # Rolling min
            col_min = f'units_rolling_min_{window}'
            df[col_min] = df.groupby('drug')['units'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).min()
            )
            self.created_features.append(col_min)

            # Rolling max
            col_max = f'units_rolling_max_{window}'
            df[col_max] = df.groupby('drug')['units'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).max()
            )
            self.created_features.append(col_max)

        return df

    def _create_seasonality_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create monthly and quarterly seasonality indices."""
        logger.info("Creating seasonality indices")

        if 'month' in df.columns:
            overall_mean = df['units'].mean()
            if overall_mean > 0:
                monthly_means = df.groupby('month')['units'].mean()
                monthly_index = (monthly_means / overall_mean).to_dict()
                df['monthly_seasonality_index'] = df['month'].map(monthly_index)
                self.created_features.append('monthly_seasonality_index')

        if 'quarter' in df.columns:
            overall_mean = df['units'].mean()
            if overall_mean > 0:
                quarterly_means = df.groupby('quarter')['units'].mean()
                quarterly_index = (quarterly_means / overall_mean).to_dict()
                df['quarterly_seasonality_index'] = df['quarter'].map(quarterly_index)
                self.created_features.append('quarterly_seasonality_index')

        return df

    def _create_promotion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create promotion effectiveness features."""
        logger.info("Creating promotion features")

        # Promotion ROI: units per dollar spent (handle division by zero)
        df['promo_roi'] = np.where(
            df['promotion'] > 0,
            df['units'] / df['promotion'],
            0.0
        )
        self.created_features.append('promo_roi')

        # Binary: had promotion
        df['has_promotion'] = (df['promotion'] > 0).astype(int)
        self.created_features.append('has_promotion')

        # Log promotion spend (handle zeros)
        df['log_promotion'] = np.log1p(df['promotion'])
        self.created_features.append('log_promotion')

        # Rolling promotion spend
        if 'drug' in df.columns:
            df['promo_rolling_mean_30'] = df.groupby('drug')['promotion'].transform(
                lambda x: x.shift(1).rolling(window=30, min_periods=1).mean()
            )
            self.created_features.append('promo_rolling_mean_30')

        return df

    def _create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create price-related features including elasticity proxies."""
        logger.info("Creating price features")

        # Price relative to drug average
        if 'drug' in df.columns:
            drug_avg_price = df.groupby('drug')['price'].transform('mean')
            df['price_relative'] = np.where(
                drug_avg_price > 0,
                df['price'] / drug_avg_price,
                1.0
            )
            self.created_features.append('price_relative')

            # Price change from previous period
            df['price_change'] = df.groupby('drug')['price'].pct_change()
            df['price_change'] = df['price_change'].fillna(0).clip(-1, 1)
            self.created_features.append('price_change')

            # Units change from previous period (for elasticity proxy)
            df['units_change'] = df.groupby('drug')['units'].pct_change()
            df['units_change'] = df['units_change'].fillna(0).clip(-5, 5)

            # Price elasticity proxy
            df['price_elasticity_proxy'] = np.where(
                df['price_change'].abs() > 0.001,
                df['units_change'] / df['price_change'],
                0.0
            )
            df['price_elasticity_proxy'] = df['price_elasticity_proxy'].clip(-10, 10)
            self.created_features.append('price_elasticity_proxy')

            # Clean up intermediate
            df.drop(columns=['units_change'], inplace=True, errors='ignore')

        # Log price
        df['log_price'] = np.log1p(df['price'])
        self.created_features.append('log_price')

        return df

    def _create_yoy_growth(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create year-over-year growth rate features."""
        logger.info("Creating YoY growth features")

        if 'month' not in df.columns or 'year' not in df.columns:
            return df

        # Monthly aggregation per drug for YoY
        monthly = df.groupby(['drug', 'year', 'month'])['units'].sum().reset_index()
        monthly['units_prev_year'] = monthly.groupby(['drug', 'month'])['units'].shift(1)
        monthly['yoy_growth'] = np.where(
            monthly['units_prev_year'] > 0,
            (monthly['units'] - monthly['units_prev_year']) / monthly['units_prev_year'],
            0.0
        )
        monthly['yoy_growth'] = monthly['yoy_growth'].clip(-2, 5)

        # Merge back
        yoy_map = monthly.set_index(['drug', 'year', 'month'])['yoy_growth'].to_dict()
        df['yoy_growth'] = df.apply(
            lambda r: yoy_map.get((r['drug'], r['year'], r['month']), 0.0), axis=1
        )
        self.created_features.append('yoy_growth')

        return df

    def _create_market_concentration(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create Herfindahl-Hirschman Index (HHI) by region and period."""
        logger.info("Creating market concentration features (HHI)")

        if 'month' not in df.columns or 'year' not in df.columns:
            return df

        # HHI by region per month
        monthly_region = df.groupby(['year', 'month', 'region'])['units'].sum().reset_index()
        monthly_total = df.groupby(['year', 'month'])['units'].sum().reset_index()
        monthly_total = monthly_total.rename(columns={'units': 'total_units'})

        monthly_region = monthly_region.merge(monthly_total, on=['year', 'month'])
        monthly_region['market_share'] = np.where(
            monthly_region['total_units'] > 0,
            monthly_region['units'] / monthly_region['total_units'],
            0.0
        )
        monthly_region['share_sq'] = monthly_region['market_share'] ** 2

        hhi = monthly_region.groupby(['year', 'month'])['share_sq'].sum().reset_index()
        hhi = hhi.rename(columns={'share_sq': 'hhi_region'})

        df = df.merge(hhi, on=['year', 'month'], how='left')
        df['hhi_region'] = df['hhi_region'].fillna(1.0)
        self.created_features.append('hhi_region')

        return df

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-encode categorical columns for ML models."""
        logger.info("Encoding categorical variables")

        for col in ['drug', 'region']:
            if col in df.columns:
                # Label encoding
                le_col = f'{col}_encoded'
                categories = df[col].astype(str).unique()
                cat_map = {cat: i for i, cat in enumerate(sorted(categories))}
                df[le_col] = df[col].map(cat_map)
                self.created_features.append(le_col)

        return df

    def get_feature_list(self) -> List[str]:
        """Return list of all created feature names."""
        return self.created_features.copy()

    def get_ml_features(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of columns suitable for ML model training.
        Excludes date, raw categoricals, and target variable.
        """
        exclude = {'date', 'drug', 'region', 'units', 'revenue'}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c not in exclude]
