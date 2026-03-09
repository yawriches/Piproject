"""
Configuration Manager: Load and validate configuration from YAML files.
Provides centralized access to all pipeline parameters.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration loading, validation, and access."""

    def __init__(self, config_path: str = 'config/config.yaml'):
        self.config_path = Path(config_path)
        self.config = self.load_config()

    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}\n"
                f"Please create it or copy from config/config_template.yaml"
            )

        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        self._validate_config(config)
        logger.info(f"Configuration loaded from {self.config_path}")
        return config

    def _validate_config(self, config: Dict[str, Any]) -> None:
        """Ensure configuration has all required sections."""
        required_sections = [
            'column_mappings',
            'date_formats',
            'validation',
            'pipeline'
        ]
        missing = [s for s in required_sections if s not in config]
        if missing:
            raise ValueError(
                f"Configuration missing required sections: {missing}"
            )

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot-separated key path."""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def update_column_mapping(self, standard_name: str, actual_name: str) -> None:
        """Allow users to manually add column mappings at runtime."""
        if standard_name in self.config['column_mappings']:
            names = self.config['column_mappings'][standard_name]['possible_names']
            if actual_name not in names:
                names.insert(0, actual_name)
                logger.info(
                    f"Added '{actual_name}' to mappings for '{standard_name}'"
                )

    def save_config(self, path: Optional[str] = None) -> None:
        """Save current configuration to YAML file."""
        save_path = Path(path) if path else self.config_path
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Configuration saved to {save_path}")
