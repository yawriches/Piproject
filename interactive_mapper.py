"""
Interactive Column Mapper: Help users configure column mappings for their CSV data.
Usage: python interactive_mapper.py data/raw/your_data.csv
"""

import pandas as pd
import yaml
from pathlib import Path
import sys


def interactive_column_mapper(csv_path: str, config_path: str = 'config/config.yaml'):
    """
    Interactive tool to help users map their CSV columns to the pipeline schema.

    Args:
        csv_path: Path to the CSV file to inspect
        config_path: Path to the configuration file to update
    """
    print("=" * 80)
    print("INTERACTIVE COLUMN MAPPER")
    print("Pharmaceutical Sales Forecasting Pipeline")
    print("=" * 80)

    # Load CSV preview
    try:
        df = pd.read_csv(csv_path, nrows=5, low_memory=False)
    except Exception as e:
        print(f"\nError loading CSV: {e}")
        return

    print(f"\nFile: {csv_path}")
    print(f"Found {len(df.columns)} columns:\n")

    for i, col in enumerate(df.columns, 1):
        sample_vals = df[col].head(3).tolist()
        dtype = df[col].dtype
        print(f"  {i:3d}. {col:<30s} (type: {dtype})")
        print(f"       Sample values: {sample_vals}")

    # Required mappings
    required_fields = {
        'date': 'Date column (e.g., transaction dates)',
        'drug': 'Product/Drug name column',
        'region': 'Geographic region column',
        'units': 'Units sold / quantity column',
        'price': 'Unit price column'
    }

    optional_fields = {
        'promotion': 'Promotion/marketing spend column'
    }

    mappings = {}
    columns = df.columns.tolist()

    print("\n" + "=" * 80)
    print("Map your columns to the required fields.")
    print("Enter the column number or name. Press Enter to skip optional fields.")
    print("=" * 80)

    for field, description in required_fields.items():
        while True:
            print(f"\n  {field.upper()}: {description}")
            user_input = input(f"  Enter column name or number: ").strip()

            if not user_input:
                print(f"  [!] '{field}' is required. Please provide a mapping.")
                continue

            # Handle numeric input
            if user_input.isdigit():
                idx = int(user_input) - 1
                if 0 <= idx < len(columns):
                    col_name = columns[idx]
                else:
                    print(f"  [!] Invalid number. Enter 1-{len(columns)}.")
                    continue
            else:
                col_name = user_input

            if col_name in columns:
                mappings[field] = col_name
                print(f"  [OK] Mapped '{field}' -> '{col_name}'")
                break
            else:
                print(f"  [!] Column '{col_name}' not found in CSV.")
                print(f"       Available: {columns}")

    for field, description in optional_fields.items():
        print(f"\n  {field.upper()} (optional): {description}")
        user_input = input(f"  Enter column name or number (Enter to skip): ").strip()

        if not user_input:
            print(f"  [--] Skipped '{field}' (will default to 0)")
            continue

        if user_input.isdigit():
            idx = int(user_input) - 1
            if 0 <= idx < len(columns):
                col_name = columns[idx]
            else:
                print(f"  [!] Invalid number. Skipping.")
                continue
        else:
            col_name = user_input

        if col_name in columns:
            mappings[field] = col_name
            print(f"  [OK] Mapped '{field}' -> '{col_name}'")
        else:
            print(f"  [!] Column '{col_name}' not found. Skipping.")

    # Summary
    print("\n" + "=" * 80)
    print("MAPPING SUMMARY:")
    print("=" * 80)
    for field, col_name in mappings.items():
        print(f"  {field:<15s} -> {col_name}")

    # Generate config snippet
    print("\n" + "=" * 80)
    print("CONFIGURATION UPDATE:")
    print("=" * 80)

    # Update config.yaml
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        config = {'column_mappings': {}}

    for field, col_name in mappings.items():
        if field in config.get('column_mappings', {}):
            existing = config['column_mappings'][field].get('possible_names', [])
            if col_name not in existing:
                existing.insert(0, col_name)
            config['column_mappings'][field]['possible_names'] = existing
        else:
            config['column_mappings'][field] = {'possible_names': [col_name]}

    save = input(f"\nSave mappings to {config_path}? (y/n): ").strip().lower()
    if save == 'y':
        config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        print(f"[OK] Configuration saved to {config_path}")
    else:
        print("\nAdd these to your config.yaml manually:")
        print()
        snippet = yaml.dump(
            {'column_mappings': {f: {'possible_names': [mappings[f]]} for f in mappings}},
            default_flow_style=False
        )
        print(snippet)

    print("\nYou can now run the pipeline:")
    print(f"  python main.py --csv {csv_path}")
    print()


if __name__ == '__main__':
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
        config = sys.argv[2] if len(sys.argv) > 2 else 'config/config.yaml'
        interactive_column_mapper(csv_file, config)
    else:
        print("Usage: python interactive_mapper.py <path_to_csv> [config_path]")
        print("\nExample:")
        print("  python interactive_mapper.py data/raw/my_sales.csv")
        print("  python interactive_mapper.py data/raw/my_sales.csv config/config.yaml")
