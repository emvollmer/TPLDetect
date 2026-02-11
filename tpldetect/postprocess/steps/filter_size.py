"""
--- POSTPROCESSING STEP ---
Filter TASeg regions by size
"""

import logging

from tpldetect.postprocess.utils import RegionDictKeys as RKeys
from tpldetect.postprocess.utils import ThresholdCalculator, iter_active_regions

logger = logging.getLogger(__name__)


class SizeFilter:
    """
    Size filter class.
    """

    def __init__(
        self,
        t_calc: ThresholdCalculator,
    ):
        """
        Initialise class.

        :param t_calc: ThresholdCalculator class instance
        """
        self.t_size = t_calc.get_pxl_threshold(t_ref=15)  # filter threshold

    def run(self, regions: dict[int, dict]) -> dict[int, dict]:
        """
        Filter regions based on the calculated size threshold

        :param regions: Dict of image regions
        :return: updated regions dict
        """
        logger.debug("Running size filter...")

        for r_idx, r_dict in iter_active_regions(regions):
            if r_dict["area"] < self.t_size:
                r_dict[RKeys.KEEP] = False
                r_dict[RKeys.DROP_R] = f"size (area < {self.t_size}) pixels)"
                logger.debug(f"\tregion {r_idx} removed (size filter)!")

        return regions
