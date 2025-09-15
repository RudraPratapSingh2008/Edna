"""Utility functions for eDNA pipeline."""

from pathlib import Path
import json
import yaml
import logging
from typing import Any, Dict

def save_json(obj: Any, path: str | Path) -> None:
    """Save object as JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)

def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(path) as f:
        return yaml.safe_load(f)

def setup_logging(config_path: str | Path = "configs/logging.yaml") -> None:
    """Setup logging configuration."""
    if Path(config_path).exists():
        config = load_config(config_path)
        logging.config.dictConfig(config)
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
