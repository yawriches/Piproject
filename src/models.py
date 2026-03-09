"""
Models: Implements baseline, time series, and ML models for pharmaceutical sales forecasting.
Includes hyperparameter tuning, ensemble methods, and model persistence.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import joblib
import json
import logging
import warnings

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
)

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class BaselineModels:
    """Simple baseline forecasting models."""

    @staticmethod
    def naive_forecast(train: pd.Series, horizon: int) -> np.ndarray:
        """Predict next values as the last known value."""
        return np.full(horizon, train.iloc[-1])

    @staticmethod
    def seasonal_naive(train: pd.Series, horizon: int, period: int = 7) -> np.ndarray:
        """Predict using same period from last cycle."""
        predictions = []
        for i in range(horizon):
            idx = len(train) - period + (i % period)
            if idx >= 0:
                predictions.append(train.iloc[idx])
            else:
                predictions.append(train.mean())
        return np.array(predictions)

    @staticmethod
    def moving_average(train: pd.Series, horizon: int, window: int = 30) -> np.ndarray:
        """Predict using moving average of last `window` values."""
        ma = train.iloc[-window:].mean()
        return np.full(horizon, ma)


class TimeSeriesModels:
    """Time series models: SARIMA, Prophet, Exponential Smoothing."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.seed = config.get('pipeline', {}).get('random_seed', 42)

    def fit_sarima(
        self,
        train: pd.Series,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)
    ) -> Any:
        """Fit SARIMA model with auto-parameter selection fallback."""
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            # Try auto_arima first
            try:
                import pmdarima as pm
                auto_model = pm.auto_arima(
                    train, seasonal=True, m=7,
                    max_p=3, max_q=3, max_P=2, max_Q=2,
                    stepwise=True, suppress_warnings=True,
                    error_action='ignore', trace=False
                )
                order = auto_model.order
                seasonal_order = auto_model.seasonal_order
                logger.info(f"Auto ARIMA selected: order={order}, seasonal={seasonal_order}")
            except ImportError:
                logger.info("pmdarima not available, using default SARIMA parameters")
            except Exception as e:
                logger.warning(f"Auto ARIMA failed: {e}. Using defaults.")

            model = SARIMAX(
                train, order=order, seasonal_order=seasonal_order,
                enforce_stationarity=False, enforce_invertibility=False
            )
            fitted = model.fit(disp=False, maxiter=200)
            logger.info(f"SARIMA fitted: AIC={fitted.aic:.1f}")
            return fitted

        except Exception as e:
            logger.error(f"SARIMA fitting failed: {e}")
            return None

    def predict_sarima(self, model: Any, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate SARIMA forecast with confidence intervals."""
        if model is None:
            return np.array([]), np.array([]), np.array([])

        forecast = model.get_forecast(steps=horizon)
        mean = forecast.predicted_mean.values
        ci = forecast.conf_int()
        lower = ci.iloc[:, 0].values
        upper = ci.iloc[:, 1].values
        return mean, lower, upper

    def fit_prophet(self, train_df: pd.DataFrame) -> Any:
        """Fit Facebook Prophet model."""
        try:
            from prophet import Prophet

            # Prophet requires columns: ds, y
            prophet_df = train_df[['date', 'units']].copy()
            prophet_df = prophet_df.rename(columns={'date': 'ds', 'units': 'y'})
            prophet_df = prophet_df.groupby('ds')['y'].sum().reset_index()

            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0
            )
            model.fit(prophet_df)
            logger.info("Prophet model fitted successfully")
            return model

        except ImportError:
            logger.warning("Prophet not installed. Skipping Prophet model.")
            return None
        except Exception as e:
            logger.error(f"Prophet fitting failed: {e}")
            return None

    def predict_prophet(self, model: Any, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate Prophet forecast with confidence intervals."""
        if model is None:
            return np.array([]), np.array([]), np.array([])

        future = model.make_future_dataframe(periods=horizon)
        forecast = model.predict(future)
        predictions = forecast.tail(horizon)

        mean = predictions['yhat'].values
        lower = predictions['yhat_lower'].values
        upper = predictions['yhat_upper'].values
        return mean, lower, upper

    def fit_exponential_smoothing(self, train: pd.Series, period: int = 7) -> Any:
        """Fit Holt-Winters exponential smoothing."""
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            # Ensure positive values for multiplicative model
            train_pos = train.clip(lower=0.01)

            try:
                model = ExponentialSmoothing(
                    train_pos, trend='add', seasonal='add',
                    seasonal_periods=period
                ).fit(optimized=True)
                logger.info("Exponential Smoothing (additive) fitted")
                return model
            except Exception:
                model = ExponentialSmoothing(
                    train_pos, trend='add', seasonal=None
                ).fit(optimized=True)
                logger.info("Exponential Smoothing (no seasonal) fitted")
                return model

        except Exception as e:
            logger.error(f"Exponential Smoothing failed: {e}")
            return None

    def predict_exp_smoothing(self, model: Any, horizon: int) -> np.ndarray:
        """Generate exponential smoothing forecast."""
        if model is None:
            return np.array([])
        return model.forecast(horizon).values


class MLModels:
    """Machine learning models for sales forecasting."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.seed = config.get('pipeline', {}).get('random_seed', 42)
        self.n_jobs = config.get('pipeline', {}).get('n_jobs', -1)
        self.cv_folds = config.get('pipeline', {}).get('cv_folds', 5)
        self.models: Dict[str, Any] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.best_params: Dict[str, Dict] = {}

    def prepare_data(
        self,
        df: pd.DataFrame,
        target: str = 'units',
        feature_cols: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and target for ML models.

        Args:
            df: DataFrame with features
            target: Target column name
            feature_cols: Explicit feature columns; auto-detected if None

        Returns:
            Tuple of (X, y, feature_names)
        """
        if feature_cols is None:
            exclude = {'date', 'drug', 'region', target}
            feature_cols = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c not in exclude
            ]

        X = df[feature_cols].values
        y = df[target].values

        # Handle any remaining NaN
        nan_mask = np.isnan(X).any(axis=1) | np.isnan(y)
        if nan_mask.sum() > 0:
            logger.warning(f"Removing {nan_mask.sum()} rows with NaN in ML data")
            X = X[~nan_mask]
            y = y[~nan_mask]

        return X, y, feature_cols

    def time_series_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Chronological train/test split."""
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        logger.info(
            f"Train/test split: {len(X_train):,} train, "
            f"{len(X_test):,} test ({test_size:.0%})"
        )
        return X_train, X_test, y_train, y_test

    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune: bool = True
    ) -> RandomForestRegressor:
        """Train Random Forest with optional hyperparameter tuning."""
        logger.info("Training Random Forest...")

        if tune:
            param_dist = {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.5],
            }

            base_model = RandomForestRegressor(random_state=self.seed, n_jobs=self.n_jobs)
            tscv = TimeSeriesSplit(n_splits=min(self.cv_folds, 3))

            search = RandomizedSearchCV(
                base_model, param_dist, n_iter=20,
                cv=tscv, scoring='neg_mean_absolute_error',
                random_state=self.seed, n_jobs=self.n_jobs, verbose=0
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            self.best_params['random_forest'] = search.best_params_
            logger.info(f"RF best params: {search.best_params_}")
        else:
            model = RandomForestRegressor(
                n_estimators=200, max_depth=20,
                random_state=self.seed, n_jobs=self.n_jobs
            )
            model.fit(X_train, y_train)

        self.models['random_forest'] = model
        return model

    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        tune: bool = True
    ) -> Any:
        """Train XGBoost with early stopping."""
        try:
            from xgboost import XGBRegressor

            logger.info("Training XGBoost...")

            if tune:
                param_dist = {
                    'n_estimators': [200, 500, 800],
                    'max_depth': [4, 6, 8, 10],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'subsample': [0.7, 0.8, 0.9],
                    'colsample_bytree': [0.7, 0.8, 0.9],
                    'min_child_weight': [1, 3, 5],
                    'reg_alpha': [0, 0.1, 1.0],
                    'reg_lambda': [1.0, 2.0, 5.0],
                }

                base_model = XGBRegressor(
                    random_state=self.seed, n_jobs=self.n_jobs,
                    verbosity=0, tree_method='hist'
                )
                tscv = TimeSeriesSplit(n_splits=min(self.cv_folds, 3))

                search = RandomizedSearchCV(
                    base_model, param_dist, n_iter=20,
                    cv=tscv, scoring='neg_mean_absolute_error',
                    random_state=self.seed, n_jobs=self.n_jobs, verbose=0
                )
                search.fit(X_train, y_train)
                model = search.best_estimator_
                self.best_params['xgboost'] = search.best_params_
                logger.info(f"XGB best params: {search.best_params_}")
            else:
                model = XGBRegressor(
                    n_estimators=500, max_depth=6, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=self.seed, n_jobs=self.n_jobs,
                    verbosity=0, tree_method='hist'
                )

                fit_params = {}
                if X_val is not None and y_val is not None:
                    fit_params['eval_set'] = [(X_val, y_val)]
                    fit_params['verbose'] = False

                model.fit(X_train, y_train, **fit_params)

            self.models['xgboost'] = model
            return model

        except ImportError:
            logger.warning("XGBoost not installed. Skipping.")
            return None

    def train_lightgbm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune: bool = True
    ) -> Any:
        """Train LightGBM model."""
        try:
            from lightgbm import LGBMRegressor

            logger.info("Training LightGBM...")

            if tune:
                param_dist = {
                    'n_estimators': [200, 500, 800],
                    'max_depth': [4, 6, 8, -1],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'subsample': [0.7, 0.8, 0.9],
                    'colsample_bytree': [0.7, 0.8, 0.9],
                    'min_child_samples': [5, 10, 20],
                    'reg_alpha': [0, 0.1, 1.0],
                    'reg_lambda': [1.0, 2.0, 5.0],
                    'num_leaves': [31, 50, 80],
                }

                base_model = LGBMRegressor(
                    random_state=self.seed, n_jobs=self.n_jobs, verbose=-1
                )
                tscv = TimeSeriesSplit(n_splits=min(self.cv_folds, 3))

                search = RandomizedSearchCV(
                    base_model, param_dist, n_iter=20,
                    cv=tscv, scoring='neg_mean_absolute_error',
                    random_state=self.seed, n_jobs=self.n_jobs, verbose=0
                )
                search.fit(X_train, y_train)
                model = search.best_estimator_
                self.best_params['lightgbm'] = search.best_params_
                logger.info(f"LGBM best params: {search.best_params_}")
            else:
                model = LGBMRegressor(
                    n_estimators=500, max_depth=6, learning_rate=0.05,
                    random_state=self.seed, n_jobs=self.n_jobs, verbose=-1
                )
                model.fit(X_train, y_train)

            self.models['lightgbm'] = model
            return model

        except ImportError:
            logger.warning("LightGBM not installed. Skipping.")
            return None

    def train_ridge(self, X_train: np.ndarray, y_train: np.ndarray) -> Ridge:
        """Train Ridge regression (regularized linear baseline)."""
        logger.info("Training Ridge regression...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        self.scalers['ridge'] = scaler

        model = Ridge(alpha=1.0, random_state=self.seed)
        model.fit(X_scaled, y_train)
        self.models['ridge'] = model
        return model

    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Generate predictions from a trained model."""
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not found or not trained")

        if model_name in self.scalers:
            X = self.scalers[model_name].transform(X)

        return model.predict(X)

    def get_feature_importance(
        self,
        model_name: str,
        feature_names: List[str]
    ) -> pd.DataFrame:
        """Get feature importance from tree-based models."""
        model = self.models.get(model_name)
        if model is None:
            return pd.DataFrame()

        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
        else:
            return pd.DataFrame()

        df_imp = pd.DataFrame({
            'feature': feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=False).reset_index(drop=True)

        return df_imp

    def save_models(self, output_dir: str = 'outputs/models'):
        """Save all trained models to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():
            path = out / f'{name}_model.pkl'
            joblib.dump(model, path)
            logger.info(f"Saved model: {path}")

        # Save scalers
        for name, scaler in self.scalers.items():
            path = out / f'{name}_scaler.pkl'
            joblib.dump(scaler, path)

        # Save best params
        if self.best_params:
            params_path = out / 'best_params.json'
            # Convert numpy types to native Python
            clean_params = {}
            for model_name, params in self.best_params.items():
                clean_params[model_name] = {
                    k: int(v) if isinstance(v, (np.integer,)) else
                    float(v) if isinstance(v, (np.floating,)) else v
                    for k, v in params.items()
                }
            with open(params_path, 'w') as f:
                json.dump(clean_params, f, indent=2)
            logger.info(f"Saved best parameters: {params_path}")


class EnsembleModel:
    """Ensemble of multiple models with weighted averaging or stacking."""

    def __init__(self):
        self.weights: Dict[str, float] = {}
        self.meta_model: Optional[Any] = None

    def weighted_average(
        self,
        predictions: Dict[str, np.ndarray],
        y_val: np.ndarray,
        metric: str = 'mae'
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Create weighted ensemble based on validation performance.

        Args:
            predictions: Dict of model_name -> predictions array
            y_val: True validation values
            metric: Metric to use for weighting ('mae' or 'rmse')

        Returns:
            Tuple of (ensemble_predictions, weights_dict)
        """
        scores = {}
        for name, preds in predictions.items():
            if len(preds) != len(y_val):
                continue
            if metric == 'mae':
                scores[name] = mean_absolute_error(y_val, preds)
            else:
                scores[name] = np.sqrt(mean_squared_error(y_val, preds))

        if not scores:
            return np.array([]), {}

        # Inverse error weighting: better models get higher weight
        total_inv = sum(1.0 / s for s in scores.values() if s > 0)
        if total_inv == 0:
            n = len(scores)
            self.weights = {name: 1.0 / n for name in scores}
        else:
            self.weights = {
                name: (1.0 / score) / total_inv
                for name, score in scores.items() if score > 0
            }

        logger.info(f"Ensemble weights: {self.weights}")

        # Weighted predictions
        ensemble_pred = np.zeros(len(y_val))
        for name, weight in self.weights.items():
            ensemble_pred += weight * predictions[name]

        return ensemble_pred, self.weights

    def stacking(
        self,
        train_predictions: Dict[str, np.ndarray],
        y_train: np.ndarray,
        test_predictions: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Stacking ensemble with Ridge as meta-learner.

        Args:
            train_predictions: Dict of model_name -> train predictions
            y_train: True training values
            test_predictions: Dict of model_name -> test predictions

        Returns:
            Stacked ensemble predictions
        """
        # Build meta-features
        model_names = sorted(train_predictions.keys())
        X_meta_train = np.column_stack([train_predictions[n] for n in model_names])
        X_meta_test = np.column_stack([test_predictions[n] for n in model_names])

        self.meta_model = Ridge(alpha=1.0)
        self.meta_model.fit(X_meta_train, y_train)

        stacked_pred = self.meta_model.predict(X_meta_test)
        logger.info("Stacking ensemble trained with Ridge meta-learner")

        return stacked_pred
