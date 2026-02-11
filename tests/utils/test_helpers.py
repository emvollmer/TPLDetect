# tests/utils/test_helpers.py

from pathlib import Path

import numpy as np

from tpldetect.utils.helpers import (
    get_filestem,
    check_pytorch_model_complete,
    save_npy_lz4_file,
    load_npy_lz4_file,
)


def test_get_filestem() -> None:
    """Happy path for "get_filestem"."""
    path = Path("my_model.ckpt.dir")
    assert get_filestem(path) == "my_model"


def test_check_pytorch_model_complete(tmp_path: Path) -> None:
    """
    Happy path for "check_pytorch_model_complete"

    :param tmp_path: Path to the temporary directory.
    """
    model_dir = Path(tmp_path, "model.dir")
    model_dir.mkdir()
    # minimal set of files the helper expects
    (Path(model_dir, "pytorch_model.bin")).touch()
    (Path(model_dir, "config.json")).touch()

    assert check_pytorch_model_complete(model_dir) is True


def test_check_pytorch_model_complete_false(tmp_path: Path):
    """
    Failure path for "check_pytorch_model_complete" when directory is incomplete

    :param tmp_path: Path to the temporary directory.
    """
    # directory missing one or both files
    incomplete_dir = Path(tmp_path, "incomplete.dir")
    incomplete_dir.mkdir()
    (Path(incomplete_dir, "pytorch_model.bin")).touch()

    assert check_pytorch_model_complete(incomplete_dir) is False


def test_npy_lz4_save_and_load(tmp_path: Path) -> None:
    """
    Happy path for "save_npy_lz4_file" and "load_npy_lz4_file".

    :param tmp_path: Path to the temporary directory.
    """
    arr = np.random.rand(4, 5).astype("float32")
    path = Path(tmp_path, "test.npy.lz4")

    save_npy_lz4_file(arr, path)
    assert path.is_file()

    loaded = load_npy_lz4_file(path)
    assert loaded.shape == arr.shape
    assert np.allclose(loaded, arr)
