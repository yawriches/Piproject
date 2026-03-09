"""
Data Loader: Orchestrates data loading with CSV adapter integration.
Handles both file-based loading and sample data generation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging

from src.csv_adapter import CSVAdapter, generate_mapping_report
from src.config_manager import ConfigManager
from src.data_validator import DataValidator, generate_validation_summary

logger = logging.getLogger(__name__)


class DataLoader:
    """Main data loading orchestrator."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.adapter = CSVAdapter(config)
        self.validator = DataValidator(config)

    def load_data(
        self,
        csv_path: str,
        save_report: bool = True
    ) -> pd.DataFrame:
        """
        Load and adapt pharmaceutical sales data.

        Args:
            csv_path: Path to CSV file
            save_report: Whether to save adaptation report

        Returns:
            pd.DataFrame: Clean, adapted data ready for analysis
        """
        logger.info(f"Starting data load from {csv_path}")

        if not Path(csv_path).exists():
            raise FileNotFoundError(
                f"CSV file not found: {csv_path}\n"
                f"Please place your data file in data/raw/ directory"
            )

        # Use CSV adapter to load and transform data
        df, report = self.adapter.load_and_adapt(csv_path)

        # Generate and display report
        report_text = generate_mapping_report(
            report['mapping'], report['validation']
        )
        print(report_text)

        # Save report
        if save_report:
            report_path = Path('outputs/reports/data_adaptation_report.txt')
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
                f.write("\n\n")
                f.write(generate_validation_summary(df))
            logger.info(f"Adaptation report saved to {report_path}")

        # Validate
        if not report['validation']['passed']:
            logger.error("Data validation failed. Check errors above.")
            raise ValueError("Data validation failed. See report for details.")

        for w in report['validation'].get('warnings', []):
            logger.warning(w)

        logger.info(
            f"Successfully loaded {len(df):,} records with "
            f"{len(df.columns)} columns "
            f"(format: {report.get('format_detected', 'unknown')})"
        )
        return df


def generate_sample_data(
    n_records: int = 12000,
    seed: int = 42,
    output_path: str = 'data/sample_data.csv'
) -> pd.DataFrame:
    """
    Generate realistic pharmaceutical sales sample data.

    Creates data with seasonal patterns, regional variations,
    product lifecycle curves, promotion effects, and realistic missing data.

    Args:
        n_records: Number of records to generate
        seed: Random seed for reproducibility
        output_path: Path to save the CSV

    Returns:
        pd.DataFrame: Generated sample data
    """
    np.random.seed(seed)
    logger.info(f"Generating {n_records:,} sample records...")

    # Define products with realistic characteristics
    drugs = {
        'Amoxicillin':     {'base_price': 12.50, 'base_units': 150, 'trend': 0.02, 'seasonality': 'winter'},
        'Ibuprofen':       {'base_price': 8.99,  'base_units': 200, 'trend': 0.01, 'seasonality': 'flat'},
        'Metformin':       {'base_price': 15.75, 'base_units': 180, 'trend': 0.05, 'seasonality': 'flat'},
        'Lisinopril':      {'base_price': 22.00, 'base_units': 120, 'trend': 0.03, 'seasonality': 'flat'},
        'Atorvastatin':    {'base_price': 35.50, 'base_units': 100, 'trend': -0.01, 'seasonality': 'q4_spike'},
        'Omeprazole':      {'base_price': 18.25, 'base_units': 140, 'trend': 0.00, 'seasonality': 'summer'},
        'Salbutamol':      {'base_price': 28.00, 'base_units': 90,  'trend': 0.04, 'seasonality': 'winter'},
        'Cetirizine':      {'base_price': 9.50,  'base_units': 110, 'trend': 0.02, 'seasonality': 'spring'},
        'Paracetamol':     {'base_price': 5.99,  'base_units': 250, 'trend': 0.01, 'seasonality': 'winter'},
        'Ciprofloxacin':   {'base_price': 45.00, 'base_units': 60,  'trend': -0.02, 'seasonality': 'flat'},
    }

    regions = {
        'North':     {'multiplier': 1.2,  'growth': 0.03},
        'South':     {'multiplier': 1.0,  'growth': 0.01},
        'East':      {'multiplier': 0.8,  'growth': 0.05},
        'West':      {'multiplier': 1.1,  'growth': 0.02},
        'Central':   {'multiplier': 0.9,  'growth': 0.04},
    }

    # Generate date range
    start_date = pd.Timestamp('2020-01-01')
    end_date = pd.Timestamp('2024-12-31')
    all_dates = pd.date_range(start_date, end_date, freq='D')

    records = []
    records_per_combo = n_records // (len(drugs) * len(regions))
    records_per_combo = max(records_per_combo, 1)

    for drug_name, drug_info in drugs.items():
        for region_name, region_info in regions.items():
            # Sample dates
            n = min(records_per_combo, len(all_dates))
            sampled_dates = np.random.choice(all_dates, size=n, replace=False)
            sampled_dates = np.sort(sampled_dates)

            for date in sampled_dates:
                dt = pd.Timestamp(date)
                days_from_start = (dt - start_date).days

                # Base units with trend
                trend_factor = 1.0 + drug_info['trend'] * (days_from_start / 365.0)
                base = drug_info['base_units'] * region_info['multiplier'] * trend_factor

                # Regional growth
                regional_growth = 1.0 + region_info['growth'] * (days_from_start / 365.0)
                base *= regional_growth

                # Seasonality
                month = dt.month
                season = drug_info['seasonality']
                if season == 'winter':
                    seasonal_factor = 1.0 + 0.4 * np.sin(2 * np.pi * (month - 1) / 12.0)
                elif season == 'summer':
                    seasonal_factor = 1.0 + 0.3 * np.sin(2 * np.pi * (month - 7) / 12.0)
                elif season == 'spring':
                    seasonal_factor = 1.0 + 0.35 * np.sin(2 * np.pi * (month - 4) / 12.0)
                elif season == 'q4_spike':
                    seasonal_factor = 1.3 if month >= 10 else 1.0
                else:
                    seasonal_factor = 1.0

                base *= seasonal_factor

                # Day of week effect (lower on weekends)
                dow = dt.dayofweek
                if dow >= 5:
                    base *= 0.6

                # Promotion spend
                has_promo = np.random.random() < 0.3
                if has_promo:
                    promo_spend = np.random.uniform(500, 5000)
                    promo_lift = 1.0 + 0.15 * np.log1p(promo_spend / 1000.0)
                    base *= promo_lift
                else:
                    promo_spend = 0.0

                # Add noise
                units = max(0, int(base + np.random.normal(0, base * 0.15)))

                # Price with slight variation
                price = drug_info['base_price'] * (1.0 + np.random.normal(0, 0.02))
                price = round(max(0.5, price), 2)

                records.append({
                    'Date': dt.strftime('%Y-%m-%d'),
                    'Drug_Name': drug_name,
                    'Region': region_name,
                    'Units_Sold': units,
                    'Price': price,
                    'Promotion_Spend': round(promo_spend, 2)
                })

    df = pd.DataFrame(records)

    # Introduce realistic missing data (~2% random)
    n_total = len(df)
    for col in ['Units_Sold', 'Price', 'Promotion_Spend']:
        mask = np.random.random(n_total) < 0.02
        df.loc[mask, col] = np.nan

    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info(f"Sample data saved to {out} ({len(df):,} records)")

    return df
