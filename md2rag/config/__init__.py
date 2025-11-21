"""Configuration management for md2rag."""

import os
from pathlib import Path
from typing import Dict, Any, Optional
import yaml


class ConfigManager:
    """Manages configuration loading and validation."""

    DEFAULT_CONFIG = {
        'output': {'format': 'json', 'indent': 4},
        'metadata': {
            'book_title': 'DİB İlmihal Cilt 1',
            'fields': {
                'BookTitle': {'source': 'book_title', 'required': True},
                'Topic': {'source': 'h1', 'required': False, 'strip_markdown': True},
                'SubTopic': {'source': 'h2', 'required': False, 'strip_markdown': True},
                'Question': {'source': 'auto', 'required': False, 'strip_markdown': True},
                'page': {'source': 'page_number', 'required': False}
            }
        },
        'processing': {
            'normalize': {
                'lowercase': True,
                'remove_accents': True,
                'remove_markdown': True,
                'clean_whitespace': True
            },
            'split': {
                'default_depth': 6,
                'filter_empty': True,
                'include_preamble': False,
                'lines_per_page': 50
            }
        }
    }

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or Path.cwd() / 'config.yaml'
        self._config = None

    @property
    def config(self) -> Dict[str, Any]:
        """Get the current configuration."""
        if self._config is None:
            self._config = self.load_config()
        return self._config

    def load_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """Load configuration from file or return defaults."""
        if config_path:
            self.config_path = config_path
        config_path = self.config_path
        if config_path.exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    # Merge with defaults
                    config = self.DEFAULT_CONFIG.copy()
                    self._deep_update(config, loaded_config)
                    return config
            except Exception as e:
                print(f"Warning: Could not load config from {config_path}: {e}")
                return self.DEFAULT_CONFIG.copy()
        else:
            return self.DEFAULT_CONFIG.copy()

    def save_config(self, config: Dict[str, Any]) -> None:
        """Save configuration to file."""
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    def get_qdrant_config(self) -> Dict[str, Any]:
        """Get Qdrant-specific configuration."""
        qdrant_config_path = Path.cwd() / 'qdrant_config.yaml'
        if qdrant_config_path.exists():
            try:
                with open(qdrant_config_path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
            except Exception:
                pass
        return {}

    @staticmethod
    def _deep_update(base_dict: Dict[str, Any], update_dict: Dict[str, Any]) -> None:
        """Deep update a dictionary."""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                ConfigManager._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value


# Global config instance
config_manager = ConfigManager()