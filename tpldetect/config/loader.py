"""
--- INPUT CONFIG LOADING ---
Functions to load config from YAML file
"""

from pathlib import Path
from typing import Any
import yaml

from tpldetect.utils.helpers import get_root_and_config_paths
from tpldetect.config.schema import RunConfig
from tpldetect.config.utils import check_file


ROOT_DIR, DEFAULT_CONFIG_PATH = get_root_and_config_paths()


def load_config(
    config_path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> RunConfig:
    """
    Load configuration from YAML file or CLI arguments.
    1. load from default.yaml or, optionally, user-provided config file
    2. override parameters with optional user inputs from CLI flags

    :param config_path: Path to the configuration file.
    :param overrides: Optional overrides from CLI arguments.
    """
    # load user parameters from a YAML config (either user-provided or default)
    yaml_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = load_yaml(yaml_path)

    # override yaml values with user-provided flags
    if overrides:
        cfg = update_config(cfg, overrides)

    cfg = RunConfig(**cfg)
    return cfg


def load_yaml(yaml_path: Path) -> dict[str, Any]:
    """
    Load a YAML file while ensuring relative paths are resolved.

    :param yaml_path: path to YAML file
    :return: loaded yaml dict
    """
    check_file(yaml_path)
    with open(yaml_path, "r") as f:
        return resolve_relative_paths(yaml.safe_load(f)) or {}


def resolve_relative_paths(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve all string paths relative to the working directory.

    :param cfg_dict: configuration dict
    :return: dictionary with relative paths turned into absolute paths
    """

    def resolve(value):
        value = interpret(value)
        if isinstance(value, str) and (
            value.startswith("/data") or value.startswith("/models")
        ):
            return Path(ROOT_DIR, Path(value.lstrip("/")))
        return value

    for section, vals in cfg_dict.items():
        if isinstance(vals, dict):
            cfg_dict[section] = {k: resolve(v) for k, v in vals.items()}
    return cfg_dict


def update_config(base: dict, updates: dict) -> dict:
    """
    Update cfg dictionary with override values.

    :param base: dict of values
    :param updates: dict of updates
    :return: updated base dict
    """
    updated = base.copy()
    for k, v in updates.items():
        v = interpret(v)
        if isinstance(v, dict) and isinstance(updated.get(k), dict):
            updated[k] = update_config(updated[k], v)
        else:
            updated[k] = v
    return updated


def interpret(value: Any) -> Any:
    """
    Redefine value if 'None' as true None.

    :param value: value to check
    :return: updated value
    """
    if isinstance(value, str) and value.lower() == "none":
        return None
    return value
