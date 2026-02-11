"""
--- ORCHESTRATION ---

Command line interface with which to coordinate config creation and initiate
pipeline runs
"""

import logging
import typer
from multiprocessing import set_start_method
from typing import List, Dict, Any
from tpldetect.config.loader import load_config
from tpldetect.config.logger import configure_main_logging, color

app = typer.Typer(help="Thermography-based pipeline leak detection in DHSs")


@app.command()
def run(
    config_path: str = typer.Option(
        None,
        "--cfg-path",
        "-c",
        help="Optional path to config YAML file (in lieu of default.yaml).",
    ),
    cfg_options: List[str] = typer.Option(
        None,
        "--cfg-options",
        "-o",
        help="Override config values (supports nested keys). "
        "Example: -o paths.output_dir=./out -o uav.type=M600 "
        "-o run.n_jobs=8",
    ),
):
    """
    App for pipeline run orchestration.

    :param config_path: Path to config YAML file (in lieu of default.yaml).
    :param cfg_options: Override config values (supports nested keys).
    """
    set_start_method("spawn", force=True)  # this works for all OSs!

    # --- load config (with parsed overrides)
    overrides = parse_key_value_pairs(cfg_options) if cfg_options else None
    cfg = load_config(config_path=config_path, overrides=overrides)

    # --- set up global logging
    log_queue = configure_main_logging(
        output_dir=cfg.paths.output_dir,
        log_level=cfg.run.log_level,
    )
    logger = logging.getLogger(__name__)
    cfg_path = config_path if not None else "configs/default.yaml"
    logger.info(color(f"Config loaded from '{cfg_path}'", c="y"))
    logger.info(f"Config options:\n{cfg.model_dump_json(indent=2)}")

    # --- run main
    from tpldetect.main import main

    main(cfg, log_queue)


def parse_key_value_pairs(pairs: List[str]) -> Dict[str, Any]:
    """
    Parse ['a.b=x', ...] into nested dictionary.

    :param pairs: List of key/value pairs to parse
    :return: Dictionary of nested key/value pairs
    """
    result = {}
    for pair in pairs:
        if "=" not in pair:
            raise typer.BadParameter(
                f"Invalid format for override '{pair}', expected key=value"
            )
        key, value = pair.split("=", 1)

        # support nested keys (dot notation)
        keys = key.split(".")
        current = result
        for k in keys[:-1]:
            current = current.setdefault(k, {})
        current[keys[-1]] = value
    return result


if __name__ == "__main__":
    app()
