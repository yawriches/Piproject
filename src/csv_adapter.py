"""
CSV Adapter: Automatically detects and maps columns from any pharmaceutical sales CSV.
Handles both transactional format (one row per sale) and wide format (drug categories as columns).
"""

import pandas as pd
import numpy as np
from fuzzywuzzy import fuzz
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CSVAdapter:
    """
    Intelligent CSV adapter that automatically maps columns and handles format variations.
    Supports both transactional (long) and wide-format pharmaceutical sales data.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.column_mappings = config.get('column_mappings', {})
        self.validation_rules = config.get('validation', {})
        self.wide_format_config = config.get('wide_format', {})
        self.detected_format: Optional[str] = None  # 'transactional' or 'wide'

    def load_and_adapt(self, filepath: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Main method: Load CSV and automatically adapt to expected schema.

        Args:
            filepath: Path to CSV file

        Returns:
            Tuple of (adapted_dataframe, mapping_report)
        """
        logger.info(f"Loading CSV from {filepath}")

        # Step 1: Load raw CSV
        df_raw = self._load_csv_flexible(filepath)
        logger.info(f"Raw CSV shape: {df_raw.shape}, columns: {list(df_raw.columns)}")

        # Step 2: Detect format (wide vs transactional)
        is_wide = self._detect_wide_format(df_raw)

        if is_wide:
            self.detected_format = 'wide'
            logger.info("Detected WIDE format (drug categories as columns)")
            df_adapted, mapping_report = self._adapt_wide_format(df_raw)
        else:
            self.detected_format = 'transactional'
            logger.info("Detected TRANSACTIONAL format")
            df_adapted, mapping_report = self._adapt_transactional_format(df_raw)

        # Step 3: Validate final data
        validation_report = self._validate_data(df_adapted)

        full_report = {
            'mapping': mapping_report,
            'validation': validation_report,
            'format_detected': self.detected_format,
            'original_shape': df_raw.shape,
            'final_shape': df_adapted.shape
        }

        return df_adapted, full_report

    # =========================================================================
    # CSV Loading
    # =========================================================================

    def _load_csv_flexible(self, filepath: str) -> pd.DataFrame:
        """Try multiple CSV loading strategies for robustness."""
        strategies = [
            {'encoding': 'utf-8', 'sep': ','},
            {'encoding': 'latin-1', 'sep': ','},
            {'encoding': 'utf-8', 'sep': ';'},
            {'encoding': 'utf-8', 'sep': '\t'},
            {'encoding': 'cp1252', 'sep': ','},
        ]

        for strategy in strategies:
            try:
                df = pd.read_csv(filepath, **strategy, low_memory=False)
                if len(df.columns) > 1:
                    logger.info(f"Loaded CSV with encoding={strategy['encoding']}, sep='{strategy['sep']}'")
                    return df
            except Exception:
                continue

        raise ValueError(
            f"Could not load CSV from {filepath} with any strategy. "
            f"Please check file format and encoding."
        )

    # =========================================================================
    # Wide Format Detection & Adaptation
    # =========================================================================

    def _detect_wide_format(self, df: pd.DataFrame) -> bool:
        """Detect if the CSV uses wide format (drug categories as columns)."""
        known_prefixes = self.wide_format_config.get('known_drug_prefixes', [])
        min_numeric = self.wide_format_config.get('min_numeric_cols', 3)

        # Check if multiple columns match known ATC drug code prefixes
        drug_cols = []
        for col in df.columns:
            col_upper = str(col).upper().strip()
            for prefix in known_prefixes:
                if col_upper.startswith(prefix.upper()):
                    drug_cols.append(col)
                    break

        if len(drug_cols) >= min_numeric:
            return True

        # Fallback: check if there are many numeric columns (>3) and a date column
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        date_candidates = [c for c in df.columns if any(
            n.lower() in str(c).lower()
            for n in ['date', 'datum', 'time', 'dt']
        )]

        if len(numeric_cols) >= min_numeric and len(date_candidates) > 0:
            # No explicit drug/region/units columns => likely wide format
            has_drug_col = any(
                str(c).lower() in ['drug', 'product', 'drug_name', 'product_name']
                for c in df.columns
            )
            if not has_drug_col:
                return True

        return False

    def _adapt_wide_format(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Convert wide-format data (drugs as columns) to long/transactional format.
        """
        mapping_report = {
            'exact_matches': [],
            'fuzzy_matches': [],
            'not_found': [],
            'optional_missing': [],
            'wide_format_info': {}
        }

        # Identify the date column
        date_col = self._find_date_column(df)
        if date_col is None:
            raise ValueError(
                "Could not find a date column in wide-format data. "
                f"Columns found: {list(df.columns)}"
            )
        mapping_report['exact_matches'].append({'standard': 'date', 'found': date_col})

        # Identify drug value columns (numeric columns that aren't metadata)
        meta_cols = set()
        meta_cols.add(date_col)

        # Detect other metadata columns (Year, Month, Hour, Weekday, etc.)
        metadata_names = [
            'year', 'month', 'day', 'hour', 'weekday', 'weekday name',
            'week', 'quarter', 'dayofweek'
        ]
        for col in df.columns:
            if str(col).lower().strip() in metadata_names:
                meta_cols.add(col)

        # Drug columns are all remaining columns
        drug_cols = [c for c in df.columns if c not in meta_cols]

        # Filter to only numeric-able columns
        valid_drug_cols = []
        for col in drug_cols:
            try:
                pd.to_numeric(df[col], errors='raise')
                valid_drug_cols.append(col)
            except (ValueError, TypeError):
                # Try coercion
                converted = pd.to_numeric(df[col], errors='coerce')
                if converted.notna().sum() > len(df) * 0.5:
                    valid_drug_cols.append(col)

        mapping_report['wide_format_info'] = {
            'date_column': date_col,
            'drug_columns': valid_drug_cols,
            'metadata_columns': list(meta_cols - {date_col}),
            'num_drug_categories': len(valid_drug_cols)
        }

        logger.info(f"Wide format: {len(valid_drug_cols)} drug columns detected: {valid_drug_cols}")

        # Melt wide to long format
        df_long = df.melt(
            id_vars=[date_col],
            value_vars=valid_drug_cols,
            var_name='drug',
            value_name='units'
        )

        # Rename date column
        df_long = df_long.rename(columns={date_col: 'date'})

        # Parse dates
        df_long['date'] = self._parse_date_flexible(df_long['date'])

        # Parse numeric values
        df_long['units'] = pd.to_numeric(df_long['units'], errors='coerce')

        # Add default columns for missing fields
        df_long['region'] = 'All'
        df_long['price'] = 1.0  # placeholder: not available in wide format
        df_long['promotion'] = 0.0

        # Drop NaN units
        df_long = df_long.dropna(subset=['units', 'date'])

        # Sort by date and drug
        df_long = df_long.sort_values(['date', 'drug']).reset_index(drop=True)

        return df_long, mapping_report

    def _find_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the date column in the dataframe."""
        date_names = self.column_mappings.get('date', {}).get('possible_names', [])
        date_names += ['Date', 'date', 'datum', 'Datum', 'DATE']

        # Exact match (case-insensitive)
        for col in df.columns:
            if col.lower().strip() in [n.lower() for n in date_names]:
                return col

        # Fuzzy match
        for col in df.columns:
            for name in date_names:
                if fuzz.ratio(col.lower(), name.lower()) > 80:
                    return col

        return None

    # =========================================================================
    # Transactional Format Adaptation
    # =========================================================================

    def _adapt_transactional_format(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Adapt transactional (long) format CSV."""
        # Detect column mappings
        column_map, mapping_report = self._detect_columns(df)

        # Rename columns to standard names
        df_mapped = self._apply_mapping(df, column_map)

        # Parse and convert data types
        df_typed = self._convert_data_types(df_mapped)

        # Handle missing values
        df_clean = self._handle_missing_data(df_typed)

        return df_clean, mapping_report

    def _detect_columns(self, df: pd.DataFrame) -> Tuple[Dict, Dict]:
        """Automatically detect column mappings using exact + fuzzy matching."""
        detected_mapping = {}
        detection_report = {
            'exact_matches': [],
            'fuzzy_matches': [],
            'not_found': [],
            'optional_missing': []
        }

        csv_columns = df.columns.tolist()
        used_columns = set()

        for standard_name, col_config in self.column_mappings.items():
            possible_names = col_config.get('possible_names', [])
            is_optional = col_config.get('optional', False)

            # Try exact match (case-insensitive)
            exact_match = None
            for csv_col in csv_columns:
                if csv_col in used_columns:
                    continue
                if csv_col.lower().strip() in [n.lower() for n in possible_names]:
                    exact_match = csv_col
                    break

            if exact_match:
                detected_mapping[standard_name] = exact_match
                used_columns.add(exact_match)
                detection_report['exact_matches'].append({
                    'standard': standard_name,
                    'found': exact_match
                })
                continue

            # Try fuzzy matching
            best_match = None
            best_score = 0

            for csv_col in csv_columns:
                if csv_col in used_columns:
                    continue
                for possible_name in possible_names:
                    score = fuzz.ratio(csv_col.lower(), possible_name.lower())
                    if score > best_score:
                        best_score = score
                        best_match = csv_col

            if best_score > 70:
                detected_mapping[standard_name] = best_match
                used_columns.add(best_match)
                detection_report['fuzzy_matches'].append({
                    'standard': standard_name,
                    'found': best_match,
                    'confidence': best_score
                })
            elif is_optional:
                detection_report['optional_missing'].append(standard_name)
            else:
                detection_report['not_found'].append(standard_name)

        return detected_mapping, detection_report

    def _apply_mapping(self, df: pd.DataFrame, column_map: Dict) -> pd.DataFrame:
        """Rename columns to standard names and add defaults for missing optional cols."""
        df_mapped = df.copy()
        rename_dict = {v: k for k, v in column_map.items()}
        df_mapped = df_mapped.rename(columns=rename_dict)

        # Add optional columns with default values if missing
        for standard_name, col_config in self.column_mappings.items():
            if col_config.get('optional', False) and standard_name not in df_mapped.columns:
                default_val = col_config.get('default_value', 0)
                df_mapped[standard_name] = default_val
                logger.info(f"Added missing optional column '{standard_name}' with default={default_val}")

        # Keep only standard columns that exist
        standard_cols = list(self.column_mappings.keys())
        available_cols = [col for col in standard_cols if col in df_mapped.columns]
        return df_mapped[available_cols]

    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse dates and convert numeric columns."""
        df_typed = df.copy()

        if 'date' in df_typed.columns:
            df_typed['date'] = self._parse_date_flexible(df_typed['date'])

        numeric_cols = ['units', 'price', 'promotion']
        for col in numeric_cols:
            if col in df_typed.columns:
                df_typed[col] = self._parse_numeric_flexible(df_typed[col])

        categorical_cols = ['drug', 'region']
        for col in categorical_cols:
            if col in df_typed.columns:
                df_typed[col] = df_typed[col].astype(str).str.strip()

        return df_typed

    def _parse_date_flexible(self, date_series: pd.Series) -> pd.Series:
        """Try multiple date formats until one works."""
        date_formats = self.config.get('date_formats', ['%Y-%m-%d', '%m/%d/%Y'])

        # Try pandas automatic parsing first
        try:
            return pd.to_datetime(date_series, format='mixed', dayfirst=False)
        except Exception:
            pass

        for date_format in date_formats:
            try:
                return pd.to_datetime(date_series, format=date_format)
            except Exception:
                continue

        result = pd.to_datetime(date_series, errors='coerce')
        if result.isna().sum() > len(result) * 0.5:
            raise ValueError(f"Could not parse dates. Tried formats: {date_formats}")
        return result

    def _parse_numeric_flexible(self, numeric_series: pd.Series) -> pd.Series:
        """Handle different numeric formats (commas, decimals, etc.)."""
        if pd.api.types.is_numeric_dtype(numeric_series):
            return pd.to_numeric(numeric_series, errors='coerce')

        clean_series = numeric_series.astype(str).str.strip()
        missing_codes = self.config.get('missing_indicators', [])
        clean_series = clean_series.replace(missing_codes, np.nan)

        for sep in [',', ' ']:
            try:
                test_series = clean_series.str.replace(sep, '', regex=False)
                result = pd.to_numeric(test_series, errors='coerce')
                if result.notna().sum() > len(result) * 0.5:
                    return result
            except Exception:
                continue

        return pd.to_numeric(clean_series, errors='coerce')

    def _handle_missing_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values appropriately."""
        df_clean = df.copy()
        threshold = self.validation_rules.get('missing_threshold', 0.5)

        for col in df_clean.columns:
            missing_pct = df_clean[col].isna().sum() / len(df_clean)
            if missing_pct > threshold:
                logger.warning(
                    f"Column '{col}' has {missing_pct:.1%} missing values "
                    f"(threshold: {threshold:.1%})"
                )

        required_cols = ['date', 'drug', 'units']
        existing_required = [c for c in required_cols if c in df_clean.columns]
        df_clean = df_clean.dropna(subset=existing_required)

        if 'promotion' in df_clean.columns:
            df_clean['promotion'] = df_clean['promotion'].fillna(0)
        if 'price' in df_clean.columns:
            df_clean['price'] = df_clean['price'].fillna(df_clean['price'].median() if df_clean['price'].notna().any() else 1.0)

        return df_clean

    # =========================================================================
    # Validation
    # =========================================================================

    def _validate_data(self, df: pd.DataFrame) -> Dict:
        """Validate final data against rules."""
        report = {'passed': True, 'errors': [], 'warnings': []}

        min_rows = self.validation_rules.get('min_rows', 100)
        if len(df) < min_rows:
            report['errors'].append(f"Insufficient data: {len(df)} rows (minimum: {min_rows})")
            report['passed'] = False

        if 'date' in df.columns and pd.api.types.is_datetime64_any_dtype(df['date']):
            date_range_months = (df['date'].max() - df['date'].min()).days / 30
            min_months = self.validation_rules.get('min_date_range_months', 6)
            if date_range_months < min_months:
                report['errors'].append(
                    f"Insufficient date range: {date_range_months:.1f} months (minimum: {min_months})"
                )
                report['passed'] = False

        max_categories = self.validation_rules.get('max_categories', {})
        for col, max_val in max_categories.items():
            if col in df.columns:
                n_unique = df[col].nunique()
                if n_unique > max_val:
                    report['warnings'].append(
                        f"High cardinality in '{col}': {n_unique} unique (expected < {max_val})"
                    )

        numeric_ranges = self.validation_rules.get('numeric_ranges', {})
        for col, bounds in numeric_ranges.items():
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                min_val, max_val = bounds
                out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
                if out_of_range > 0:
                    report['warnings'].append(
                        f"'{col}' has {out_of_range} values outside [{min_val}, {max_val}]"
                    )

        return report


def generate_mapping_report(mapping_report: Dict, validation_report: Dict) -> str:
    """Generate human-readable adaptation report."""
    lines = [
        "=" * 80,
        "CSV ADAPTER REPORT",
        "=" * 80, ""
    ]

    # Format info
    if 'wide_format_info' in mapping_report:
        info = mapping_report['wide_format_info']
        lines.append("FORMAT: Wide (drug categories as columns)")
        lines.append(f"  Date column: {info.get('date_column')}")
        lines.append(f"  Drug columns ({info.get('num_drug_categories', 0)}): {info.get('drug_columns', [])}")
        lines.append(f"  Metadata columns: {info.get('metadata_columns', [])}")
        lines.append("")

    lines.extend(["COLUMN MAPPING:", "-" * 80])

    if mapping_report.get('exact_matches'):
        lines.append("\n[OK] Exact Matches Found:")
        for m in mapping_report['exact_matches']:
            lines.append(f"  - {m['standard']:15s} <- {m['found']}")

    if mapping_report.get('fuzzy_matches'):
        lines.append("\n[!!] Fuzzy Matches (please verify):")
        for m in mapping_report['fuzzy_matches']:
            lines.append(f"  - {m['standard']:15s} <- {m['found']} (confidence: {m['confidence']}%)")

    if mapping_report.get('optional_missing'):
        lines.append("\n[--] Optional Columns Missing (using defaults):")
        for col in mapping_report['optional_missing']:
            lines.append(f"  - {col}")

    if mapping_report.get('not_found'):
        lines.append("\n[XX] Required Columns NOT FOUND:")
        for col in mapping_report['not_found']:
            lines.append(f"  - {col}")

    lines.extend(["", "DATA VALIDATION:", "-" * 80])

    if validation_report['passed']:
        lines.append("\n[OK] All validation checks passed")
    else:
        lines.append("\n[XX] Validation FAILED:")
        for error in validation_report['errors']:
            lines.append(f"  - {error}")

    if validation_report.get('warnings'):
        lines.append("\n[!!] Warnings:")
        for w in validation_report['warnings']:
            lines.append(f"  - {w}")

    lines.append("\n" + "=" * 80)
    return "\n".join(lines)
