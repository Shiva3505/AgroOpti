"""Configuration loader for AgroOpti."""
import yaml
import os
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """Load YAML configuration file."""
    if config_path is None:
        # Resolve relative to project root
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "config" / "config.yaml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    return config


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[2]


def get_data_path(relative_path: str) -> Path:
    """Return absolute path to a data file given a relative path."""
    return get_project_root() / relative_path


def get_raw_data_path(filename: str) -> str:
    """Return absolute path to a raw data file."""
    cfg = load_config()
    root = get_project_root()
    # Raw data lives one level up (the workspace), not inside AgroOpti
    raw_dir = root.parent  # Desktop/BDA+opti
    path = raw_dir / filename
    if path.exists():
        return str(path)
    # Fallback: check inside AgroOpti/data/raw
    path2 = root / cfg["paths"]["raw_data"] / filename
    if path2.exists():
        return str(path2)
    raise FileNotFoundError(f"Raw data file not found: {filename}")


def get_processed_path(filename: str) -> str:
    """Return absolute path to processed data."""
    cfg = load_config()
    root = get_project_root()
    path = root / cfg["paths"]["processed_data"]
    path.mkdir(parents=True, exist_ok=True)
    return str(path / filename)


def get_model_path(filename: str) -> str:
    """Return absolute path to saved model."""
    cfg = load_config()
    root = get_project_root()
    path = root / cfg["paths"]["models"]
    path.mkdir(parents=True, exist_ok=True)
    return str(path / filename)


def get_figure_path(filename: str) -> str:
    """Return absolute path to output figure."""
    cfg = load_config()
    root = get_project_root()
    path = root / cfg["paths"]["figures"]
    path.mkdir(parents=True, exist_ok=True)
    return str(path / filename)


def get_optimization_result_path(filename: str) -> str:
    """Return absolute path to optimization results."""
    cfg = load_config()
    root = get_project_root()
    path = root / cfg["paths"]["optimization_results"]
    path.mkdir(parents=True, exist_ok=True)
    return str(path / filename)
