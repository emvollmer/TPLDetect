from pathlib import Path

import pytest
import yaml


@pytest.fixture()
def config(tmp_path: Path) -> dict:
    """
    Create a dictionary with example default config.

    :param tmp_path: Path to the temporary directory.
    :returns: Dictionary of example config.
    """
    images_dir = Path(tmp_path, "images")
    images_dir.mkdir()
    (Path(images_dir, "DJI_0001_R.jpg")).touch()
    output_dir = Path(tmp_path, "outputs")
    output_dir.mkdir()
    resources_dir = Path(tmp_path, "resources")
    resources_dir.mkdir()
    taseg_dir = Path(tmp_path, "TASeg")
    taseg_dir.mkdir()
    (Path(taseg_dir, "train_config.json")).touch()
    (Path(taseg_dir, "taseg.ckpt")).touch()
    (Path(taseg_dir, "taseg.ckpt.dir")).mkdir()
    tufseg_dir = Path(tmp_path, "TUFSeg")
    tufseg_dir.mkdir()
    (Path(tufseg_dir, "run_config.json")).touch()
    (Path(tufseg_dir, "tufseg.hdf5")).touch()

    network_path = Path(resources_dir, "DHS_network.shp")
    network_path.touch()
    (Path(resources_dir, "DHS_network.shx")).touch()
    (Path(resources_dir, "DHS_network.prj")).touch()
    lod1_path = Path(resources_dir, "LOD1.shp")
    lod1_path.touch()
    (Path(resources_dir, "LOD1.shx")).touch()
    (Path(resources_dir, "LOD1.dbf")).touch()
    dtm_path = Path(resources_dir, "DTM.txt")
    dtm_path.touch()

    cfg_dict = {
        "paths": {
            "images_dir": str(images_dir),
            "output_dir": str(output_dir),
            "network_path": str(network_path),
            "lod1_path": str(lod1_path),
            "dtm_path": str(dtm_path),
        },
        "acquisition": {
            "uav": "DJI_M600",
            "emissivity": None,
            "atmospheric_temp_c": None,
            "reflected_temp_c": None,
            "ir_window_temp_c": None,
            "ir_window_transmission": None,
            "relative_humidity": None,
        },
        "models": {
            "taseg_dir": str(taseg_dir),
            "tufseg_dir": str(tufseg_dir),
            "infer_threshold": 0.1,
        },
        "run": {
            "n_jobs": 4,
            "log_level": "INFO",
            "skip_completed_steps": True,
        },
    }
    return cfg_dict


@pytest.fixture()
def tmp_config_path(tmp_path: Path, config: dict) -> Path:
    """
    Create a temporary configs/ folder with default config inside it.

    :param tmp_path: Path to the temporary root folder.
    :param config: Dictionary of exemplary pipeline config.
    :returns: Path to the temporary config directory.
    """
    cfg_dir = Path(tmp_path, "configs")
    cfg_dir.mkdir()
    cfg_path = Path(cfg_dir, "config.yaml")
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return cfg_path
