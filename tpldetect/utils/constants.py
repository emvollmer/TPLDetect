"""
--- UTILS ---
Constants used throughout the project
"""

from enum import IntEnum


class SkipLevel(IntEnum):
    NONE = 0  # recompute everything
    PREPROCESS = 1  # skip preprocessing and reuse preprocessing outputs
    INFER = 2  # skip preproc & models and reuse inference outputs
    ALL = 3  # skip everything


class ImageDictKeys:
    # Keys for images dict
    PATH = "path"
    TEMP_RAW = "temp_arr"
    TEMP_PROC = "temp_arr_proc"
    GEOREF = "georef_meta"
    TEMP_MASK = "mask_arr"
    BOOL_MASK = "bool_mask_arr"
    INP_TASEG = "taseg_inp"
    INP_TUFSEG = "tufseg_inp"
    OUT_TASEG = "taseg_out"
    OUT_TUFSEG = "tufseg_out"
    REGIONS_TASEG = "taseg_regions"

    SKIP = "skipped"
    SKIP_R = "skip_reason"

    # Keys that should never be removed
    always_keep = [PATH, SKIP, SKIP_R]
