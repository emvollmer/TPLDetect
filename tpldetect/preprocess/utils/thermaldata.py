"""
--- UTILS ---
Functions for handling helper temperature data calculations
"""

import math
from pathlib import Path
import logging
import numpy as np

from tpldetect.preprocess.utils.composite_SD import composite_SD
from tpldetect.utils.plotting import plot_pdf

logger = logging.getLogger(__name__)


def calculate_temp_limits(T_arrays: np.ndarray, dst_dir: Path = None) -> tuple:
    """
    Calculate the relative temperature limits of a dataset of thermal arrays
    based on the overall mean and standard deviation of PDF of the normal
    distribution, which is used to define the relative minimum and maximum
    temperatures.
    Relative set temperature limits:
    T_min = set_mean - 3 * set_STD
    T_max = set_mean + 9 * set_STD.
    This favours the more important warmer values while "discarding" cold
    outliers.

    :param T_arrays: array that includes all image temperature arrays
    :param dst_dir: (Optional) destination directory for saving histogram
    plot to
    :return: T_min_abs, T_max_abs, T_min_rel, T_max_rel, mean, std
    """

    T_arrays_flat = np.ndarray.flatten(T_arrays)

    # calculated absolute temperature limits
    T_min_abs = min(T_arrays_flat)
    T_max_abs = max(T_arrays_flat)

    # define number of bins where each bin has size 1°C and the bins themselves
    bins = [*range(math.floor(T_min_abs), math.ceil(T_max_abs) + 1)]

    # create probability histogram directly from np command
    # -> because bin width = 1, histogram areas = histogram, prob = area of PDF
    prob_hist, _ = np.histogram(T_arrays_flat, bins=bins, density=True)

    M = len(T_arrays)  # total number of T arrays
    N = len(T_arrays[0].flatten())  # number of pixels in single temp array
    list_mean = []
    list_std = []
    for arr in T_arrays:
        list_mean.append(np.mean(arr))
        list_std.append(np.std(arr))
    # calculate total mean and standard deviation of all T arrays combined
    mean = sum(list_mean) / M
    std = composite_SD(list_mean, list_std, ncounts=N)

    # define relative T limits as mean +/- 3 SD -> includes 99.73% of all values
    T_min_rel = mean - 3 * std
    T_max_rel = mean + 9 * std

    # ensure the relative upper limit do not exceed the maximum limit
    if T_max_rel > T_max_abs:
        T_max_rel = T_max_abs

    if dst_dir:
        plot_pdf(
            dst_dir,
            bins,
            prob_hist,
            mean,
            std,
            T_min_abs,
            T_max_abs,
            T_min_rel,
            T_max_rel,
        )

    return T_min_abs, T_max_abs, T_min_rel, T_max_rel, mean, std


def calculate_vc_map(T_arrays_clipped: list[np.ndarray]) -> np.ndarray:
    """
    Calculate vignetting correction map.

    :param T_arrays_clipped: list of numpy arrays
    :return: correction map array
    """
    T_arrays_iterator = iter(T_arrays_clipped)

    # get first image from iterator
    first_image = next(T_arrays_iterator)
    image_count = np.float32(len(T_arrays_clipped))
    mean_map = np.array(first_image, dtype=np.float32) / image_count

    # iterate through images
    for image in T_arrays_iterator:
        mean_map += image / image_count

    # return correction map
    return -(mean_map - np.max(mean_map))
