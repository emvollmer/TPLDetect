"""
--- PREPROCESSING STEP FOR TUFSeg ---
Building the image processor for TUFSeg inputs
"""

import logging
import os

import cv2
import numpy as np
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tufseg.scripts.configuration import write_conf, read_conf
from tufseg.scripts.segm_models._utils import ImageProcessor

logger = logging.getLogger(__name__)


class InMemoryImageProcessor(ImageProcessor):
    """
    Replacement class to process either npy file paths or in memory arrays
    """

    def load_image(self, array_or_path) -> np.ndarray:
        """Load and resize image."""

        if isinstance(array_or_path, np.ndarray):
            return array_or_path

        else:
            # Case 2: original behaviour (Path/str)
            img_path = Path(array_or_path)
            self.check_file_exists(img_path)
            img = np.load(str(img_path))

        # Resize image to size of choice (of the same aspect ratio)
        height, width, dim = img.shape
        if width / height != self.SIZE_W / self.SIZE_H:
            raise ValueError(
                f"Aspect ratios of image {(width, height)} and destination "
                f"shape {(self.SIZE_W, self.SIZE_H)} don't match!"
            )
        return np.asarray(cv2.resize(img, (self.SIZE_W, self.SIZE_H)))


def get_tufseg_data_processor(model_dir: Path) -> InMemoryImageProcessor:
    """
    Get TUFSeg data processor

    :param model_dir: path to model
    """
    model_cfg_path = Path(model_dir, "run_config.json")

    # update model config with user-defined model path
    model_cfg = read_conf(model_cfg_path)
    update = {
        "model_root": model_dir.parent,
        "model_folder": model_dir.name,
    }
    model_cfg = update_model_config(conf=model_cfg, params=update)
    write_conf(conf=model_cfg, config_path=model_cfg_path)

    # get data processor
    img_processor = InMemoryImageProcessor(config=model_cfg)
    return img_processor


def update_model_config(conf: dict, params: dict) -> dict:
    """
    --- ADAPTED VERSION FROM TUFSeg PACKAGE ---
    Update config by replacing values of provided parameters
    in dictionary form

    :param conf: dictionary of configuration values
    :param params: dictionary of values to update
    """
    from tufseg.scripts.configuration import flatten_dict
    from pathlib import PosixPath

    # flatten params dictionary if it's nested
    if any(isinstance(v, dict) for v in params.values()):
        params = flatten_dict(params)

    # replace PosixPath instances with strings
    for k, v in params.items():
        if isinstance(v, PosixPath):
            params[k] = str(v)

    # update configuration dictionary
    for key, value in conf.items():
        if isinstance(value, dict):
            update_model_config(value, params)
        else:
            if key in params.keys():
                conf[key] = params[key]

    return conf
