"""
--- PREPROCESSING STEP FOR TASeg ---
Perform temperature-related calculations
"""

import numpy as np
from dataclasses import dataclass
from datetime import datetime
import logging
from tqdm import tqdm

from tpldetect.config.logger import log_status, log_runtime
from tpldetect.engine import get_context
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.preprocess.utils.FLIRdata import FlirImageExtractor

logger = logging.getLogger(__name__)


@dataclass
class TempStats:
    t_min_abs: float
    t_max_abs: float
    t_min_rel: float
    t_max_rel: float
    mean: float
    std: float
    t_nodata: float


class TempExtractor:
    """
    Temperature extractor class
    """

    def __init__(self, engine, acquisition_var: dict):
        """
        Initialise class

        :param engine: parallelisation engine
        :param acquisition_var: user-defined acquisition variables on flight
        """
        self.engine = engine
        self.t_extractor = FlirImageExtractor(user_flir_params=acquisition_var)
        log_status(logger, "METADATA", "FLIRImageExtractor loaded.")

    # -------------------------------------------------
    # Parallel entrypoint
    # -------------------------------------------------
    def run(self, images: dict) -> dict:
        """
        Parallel filling of images[idx][TEMP_RAW] with temperature arrays.

        :param images: images dict -> {PATH: Path}
        :returns: updated images dict -> {PATH: Path, TEMP_RAW: np}
        """
        log_status(logger, "TASeg", "Step 1/6: Extract temperature arrays")
        tic = datetime.now()

        items = list(images.items())  # (idx, img_dict)
        ctx = {"flir_extractor": self.t_extractor}

        results = self.engine.run(items, worker_extract_arr, context=ctx)

        with tqdm(total=len(items), desc="Extracting temperature arrays") as pbar:
            try:
                for idx, arr in results:
                    images[idx][Keys.TEMP_RAW] = np.asarray(arr, dtype=np.float32)
                    pbar.update(1)

            except Exception as e:
                logger.error(f"Critical error during temperature extraction: {e}")
                raise  # re-raise ValueError from Flirimageextractor

        log_runtime(logger, tic, f"Time to extract {len(images)} temp arrays")
        return images


class TempStatsComputer:
    """
    Temperature stats computer class
    """

    def __init__(self, dst_dir):
        self.dst_dir = dst_dir

    def compute(self, images: dict) -> TempStats:
        """
        Compute dataset temperature stats

        :param images: images dict -> {PATH: Path, TEMP_RAW: np}
        :return: temperature stats (TempStats)
        """
        from tpldetect.preprocess.utils.thermaldata import calculate_temp_limits

        log_status(logger, "TASeg", "Step 2/6: Compute temperature statistics")
        tic = datetime.now()

        t_min_a, t_max_a, t_min_r, t_max_r, mean, std = calculate_temp_limits(
            T_arrays=np.stack([images[i][Keys.TEMP_RAW] for i in images]),
            dst_dir=self.dst_dir,
        )

        stats = TempStats(
            t_min_abs=float(t_min_a),
            t_max_abs=float(t_max_a),
            t_min_rel=float(t_min_r),
            t_max_rel=float(t_max_r),
            mean=float(mean),
            std=float(std),
            t_nodata=float(t_min_r - 5),
        )
        log_status(logger, "STATUS", f"Got dataset temp stats as:\n{stats}")
        log_runtime(logger, tic, "Time to compute temperature statistics")
        return stats


class TempCorrector:
    """
    Temperature correction (clipping and vignetting removal) class
    """

    @staticmethod
    def run(images: dict, stats: TempStats) -> dict:
        """
        Perform temperature correction and fill images[key][TEMP_PROC] with
        corrected temperature arrays

        :param images: images dict -> {PATH: Path, TEMP_RAW: np}
        :param stats: temperature statistics
        :return: updated images dict -> {..., TEMP_PROC: np}
        """
        from tpldetect.preprocess.utils.thermaldata import calculate_vc_map

        log_status(logger, "TASeg", "Step 3/6: Correct temperature arrays")
        tic = datetime.now()

        # clip to temperature limits
        t_arrays = [images[i][Keys.TEMP_RAW] for i in images]
        t_arrays_clipped = [
            np.clip(a, stats.t_min_rel, stats.t_max_rel) for a in t_arrays
        ]

        # calculate and perform vignetting correction
        vc_map = calculate_vc_map(T_arrays_clipped=t_arrays_clipped)

        for idx, i in enumerate(tqdm(images)):
            images[i][Keys.TEMP_PROC] = np.asarray(
                t_arrays_clipped[idx] + vc_map, dtype=np.float32
            )

        log_runtime(logger, tic, f"Time to correct {len(images)} temp arrays")
        return images


# -------------------------------------------------
# Worker function for multiprocessing
# -------------------------------------------------
def worker_extract_arr(item: tuple[int, dict]) -> tuple:
    """
    Worker for temperature array extraction parallelisation

    :param item consisting (idx, img_dict)
    where img_dict -> {PATH: Path}
    """
    ctx = get_context()
    flir_extractor: FlirImageExtractor = ctx["flir_extractor"]

    idx, img_dict = item
    flir_extractor.process_image(str(img_dict[Keys.PATH]))
    arr = flir_extractor.get_thermal_np()
    return idx, arr
