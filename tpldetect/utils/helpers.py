"""
--- UTILS ---
General helper functions for software pipeline
"""

import io
from lz4.frame import compress, decompress
import os
from pathlib import Path

import numpy as np

from tpldetect.utils.constants import ImageDictKeys as Keys


def make_directories(dirs: list[Path]) -> None:
    """
    Make directories recursively from a list of Paths

    :param dirs: list of Paths
    """
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def get_filestem(file_path: Path) -> str:
    """
    Get name of file without any suffixes.

    :param file_path: Path to file
    :return: name of file without any suffixes
    """
    return str(file_path.name).removesuffix("".join(file_path.suffixes))


def get_root_and_config_paths() -> tuple[Path, Path]:
    """
    Get paths of project root directory and default config yaml file.

    :return: Project root directory and default config file path.
    """
    root_dir = os.environ.get("ROOT_DIR")
    if root_dir:
        root_dir = Path(root_dir).resolve()
    else:
        root_dir = Path(__file__).resolve().parents[2]

    config_path = Path(root_dir, "configs", "default.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(
            "Could not find default.yaml. Set --cfg-path or ENV ROOT_DIR."
        )
    return root_dir, config_path


def iter_active(images: dict):
    """
    Iterate through images dict, yielding (idx, img_dict) only for
    active images (those that aren't skipped).

    :param images: images dict
    """
    for idx, img_dict in images.items():
        if not img_dict.get(Keys.SKIP, False):
            yield idx, img_dict


def check_pytorch_model_complete(model_dir: Path) -> bool:
    """
    Check if all files of PyTorch model exist for usage

    :param model_dir: model directory to check
    :return: bool that is True if all files exist and model can be loaded
    """
    return (
        True
        if (
            model_dir.is_dir()
            and Path(model_dir, "pytorch_model.bin").is_file()
            and Path(model_dir, "config.json").is_file()
        )
        else False
    )


def save_npy_lz4_file(array: np.ndarray, path: Path | str) -> None:
    """
    Save image array to compressed .npy.lz4 file path.

    :param array: numpy array to save
    :param path: Path for numpy file
    """
    if not str(path).endswith(".npy.lz4"):
        raise ValueError(f"Provided path '{path}' does not end in .npy.lz4!")

    buffer = io.BytesIO()
    np.save(buffer, array)
    path.write_bytes(compress(buffer.getvalue()))


def load_npy_lz4_file(path: str | Path) -> np.ndarray:
    """
    Load image from compressed .npy.lz4 file.

    :param path: Path to numpy file
    :return: loaded numpy array
    """
    if not str(path).endswith(".npy.lz4"):
        raise ValueError(f"Provided path '{path}' is not a .npy.lz4 file!")

    with open(str(path), "rb") as f:
        compressed_data = f.read()
        uncompressed_data = decompress(compressed_data)
        file_like_object = io.BytesIO(uncompressed_data)
        array = np.load(file_like_object)

    return array
