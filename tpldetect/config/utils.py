"""
--- UTILS ---
General helper functions for config loading
"""

from pathlib import Path
from typing import Iterable


def check_file(file_path: Path, ending: str | Iterable[str] | None = None) -> None:
    """Ensure a file exists and (optionally) has an allowed ending."""
    if not Path(file_path).is_file():
        raise FileNotFoundError(f"File '{file_path}' does not exist!")

    if ending:
        allowed = {ending} if isinstance(ending, str) else set(ending)
        if not any(str(file_path).endswith(e) for e in allowed):
            raise ValueError(
                f"File '{file_path}' does not have an allowed suffix "
                f"({', '.join(allowed)})"
            )


def check_dir(dir_path: Path) -> None:
    """Check to ensure a directory exists at the given path"""
    if not Path(dir_path).is_dir():
        raise FileNotFoundError(f"Directory '{dir_path}' does not exist!")


def check_dir_not_empty(dir_path: Path) -> None:
    """Check to ensure a directory contains at least one file"""
    check_dir(dir_path)
    if not sorted(dir_path.iterdir()):
        raise ValueError(
            f"Directory '{dir_path}' does not contain any folders or files!"
        )


def find_in_dir(dir_path: Path, pattern: str) -> Path:
    """Find a file within the given directory using the given pattern"""
    try:
        return next(dir_path.rglob(pattern))
    except StopIteration:
        raise FileNotFoundError(
            f"Directory '{dir_path}' does not contain a "
            f"file matching the pattern '{pattern}'!"
        )
