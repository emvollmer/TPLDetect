# tests/config/test_schema_paths.py
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from tpldetect.config.schema import RunConfig


def test_config_validates(config: dict) -> None:
    """
    Happy path for RunConfig schema.

    :param config (dict): Dictionary of default config.
    """
    cfg_dict = config

    received_cfg_obj = RunConfig.model_validate(cfg_dict)
    received_cfg_dict = received_cfg_obj.model_dump(mode="json")

    for k, exp_v in cfg_dict.items():
        if isinstance(exp_v, dict):
            for sub_k, sub_v in exp_v.items():
                received_v = received_cfg_dict[k][sub_k]
                if isinstance(sub_v, str) and ("/" in sub_v or "\\" in sub_v):
                    assert Path(received_v) == Path(sub_v)
                else:
                    assert received_v == sub_v
        else:
            assert received_cfg_dict[k] == exp_v


def test_config_with_missing_files(config: dict) -> None:
    """
    Failure path for RunConfig path fields.

    Check that RunConfig raises errors when any of the relevant files or
    directories are missing.

    :param config (dict): Dictionary of default config.
    """
    paths_strings = [
        v2
        for v1 in config.values()
        for k2, v2 in v1.items()
        if "_dir" in k2 or "_path" in k2
    ]

    for path_str in paths_strings:
        path = Path(path_str)

        if path.is_dir():
            paths_in_path = list(Path(path).iterdir())

            if any(paths_in_path):
                for p in paths_in_path:
                    if p.is_file():
                        p.unlink()
                        with pytest.raises((ValidationError, FileNotFoundError)):
                            RunConfig.model_validate(config)
                        p.touch()

            shutil.rmtree(path)
        else:
            path.touch()

        with pytest.raises((ValidationError, FileNotFoundError)):
            RunConfig.model_validate(config)
