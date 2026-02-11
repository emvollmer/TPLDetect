"""
--- POSTPROCESSING STEP ---
Filter TASeg regions by temperature difference to surrounding ring
"""

import logging
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib import pyplot as plt

from tpldetect.postprocess.utils import RegionDictKeys as RKeys
from tpldetect.postprocess.utils import ThermalSeverity, iter_active_regions

logger = logging.getLogger(__name__)


class TemperatureFilter:
    """
    Temperature-based filter class
    """

    def __init__(self, cmap_image: Callable, dst_dir: Path):
        """
        Initialise class.

        :param cmap_image: Function for getting a cmap image.
        :param dst_dir: Path to destination directory.
        """
        self.dst_dir = dst_dir
        self.cmap_image = cmap_image
        self.t_relT = ThermalSeverity.UNCRITICAL.limit  # filter temp threshold

    def run(self, regions: dict[int, dict], inp: np.ndarray) -> dict[int, dict]:
        """
        Filter regions based on the defined temperature threshold.

        :param regions: Dict of image regions
        :param inp: Image array
        :return: updated regions dict
        """
        logger.debug("Running temperature filter...")

        T_array_f = inp[:, :, -1]  # full array
        T_array_m = inp[:, :, 0]  # masked array

        for r_idx, r_dict in iter_active_regions(regions):
            # get region temperature attributes
            r_temp_dict = self._get_region_thermal_attributes(r_dict, T_array_f)
            r_dict.update(r_temp_dict)

            # categorise and filter
            r_severity = ThermalSeverity.get(r_temp_dict["delta_T"])
            if not r_severity.keep:
                r_dict[RKeys.KEEP] = False
                r_dict[RKeys.DROP_R] = f"temperature (dT < {self.t_relT}°C)"
                logger.debug(f"\tregion {r_idx} removed (temperature filter)!")

            r_dict["severity"] = r_severity.label

            self._plot_patch(r_idx, r_dict, T_array_m)

        return regions

    @staticmethod
    def _get_region_thermal_attributes(r_dict: dict, T_array_f: np.ndarray) -> dict:
        """
        Get temperature attributes for a given region

        :param r_dict: Region dictionary
        :param T_array_f: Full (unmasked) temperature array
        :return: temperature attribute dictionary, patch plot
        """
        r0, c0, r1, c1 = r_dict["bbox_patch"]
        region_mask = r_dict["patch_region_mask"]
        ring_mask = r_dict["patch_ring_mask"]

        patch_T_array = T_array_f[r0:r1, c0:c1]
        T_arr_region = patch_T_array[region_mask]
        T_arr_ring = patch_T_array[ring_mask]

        mean_T_region = T_arr_region.mean()
        mean_T_ring = T_arr_ring.mean()

        mean_T_region_full = mean_T_region
        mean_T_region_50 = None
        mean_T_region_100 = None
        delta_T_50 = None
        delta_T_100 = None

        delta_T_full = mean_T_region_full - mean_T_ring
        delta_T = delta_T_full

        # Mean temperature of 50 hottest pixels in region
        if r_dict["area"] > 50:
            mean_T_region_50 = mean_topk(T_arr_region, k=50)
            delta_T_50 = mean_T_region_50 - mean_T_ring
            delta_T = delta_T_50
            mean_T_region = mean_T_region_50

        # Mean temperature of 100 hottest pixels in region
        if r_dict["area"] > 100:
            mean_T_region_100 = mean_topk(T_arr_region, k=100)
            delta_T_100 = mean_T_region_100 - mean_T_ring
            delta_T = delta_T_100
            mean_T_region = mean_T_region_100

        return {
            "mean_T_hotspot": mean_T_region,
            "mean_T_hotspot_50": mean_T_region_50,
            "mean_T_hotspot_100": mean_T_region_100,
            "mean_T_hotspot_full": mean_T_region_full,
            "mean_T_ring": mean_T_ring,
            "delta_T": delta_T,
            "delta_T_50": delta_T_50,
            "delta_T_100": delta_T_100,
            "delta_T_full": delta_T_full,
        }

    def _plot_patch(self, r_idx: int, r_dict: dict, T_array_m: np.ndarray) -> None:
        """
        Plot image patch.

        :param r_idx: Region index
        :param r_dict: Region dictionary
        :param T_array_m: Masked temperature array
        """
        image_name = r_dict["image_name"]
        region_filename_png = image_name + "_" + str(r_idx) + ".png"

        patch_plot_path = Path(self.dst_dir, region_filename_png)

        r0, c0, r1, c1 = r_dict["bbox_patch"]
        region_mask = r_dict["patch_region_mask"]
        ring_mask = r_dict["patch_ring_mask"]

        # get plottable region patch
        image = self.cmap_image(image=T_array_m, colour=False)
        image_patch = image.copy()[r0:r1, c0:c1]
        image_col = self.cmap_image(image=T_array_m, colour=True)
        image_patch_col = image_col.copy()[r0:r1, c0:c1]

        image_patch[ring_mask] = image_patch_col[ring_mask]  # colour ring
        image_patch[region_mask] = image_patch_col[region_mask]  # colour region

        fig, ax = plt.subplots(1, 1)
        ax.imshow(image_patch)
        celc = r" ^\circ C"
        title = (
            rf"$T_{{hs}}: {r_dict['mean_T_hotspot']:.3f} {celc} \quad "
            rf"T_{{ring}}: {r_dict['mean_T_ring']:.3f} {celc} \quad "
            rf"\Delta T: {r_dict['delta_T']:.3f} {celc}$"
        )

        ax.set_title(title)
        fig.tight_layout(pad=0.1)
        fig.savefig(patch_plot_path, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)


def mean_topk(x: np.ndarray, k: int) -> float:
    """
    Get the mean value of the top (highest) k elements in an array x

    :param x: Array of values
    :param k: threshold value of number of elements to include
    :return:
    """
    k = min(k, x.size)
    if k == 0:
        return np.nan

    # last k elements after partition are the k largest (unordered)
    topk = np.partition(x, x.size - k)[-k:]
    return float(topk.mean())
