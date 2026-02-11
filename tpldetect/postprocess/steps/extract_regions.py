"""
--- POSTPROCESSING STEP ---
Region extraction from TASeg output
"""

import logging

import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import binary_dilation, disk

from tpldetect.postprocess.utils import RegionDictKeys as RKeys
from tpldetect.postprocess.utils import ThresholdCalculator

logger = logging.getLogger(__name__)


class RegionExtractor:
    """
    Region Extractor
    """

    def __init__(
        self, t_calc: ThresholdCalculator, img_shape: tuple[int, int], tuf_classes: dict
    ):
        """
        Initialise class

        :param t_calc: instance of threshold calculator class
        :param img_shape: image shape (H, W)
        :param tuf_classes: Thermal Urban Feature classes
        """
        self.H = img_shape[0]
        self.W = img_shape[1]

        # thresholds for region definitions
        self.t_area = t_calc.get_pxl_threshold(t_ref=10)  # large region def
        self.r_dil = t_calc.get_pxl_threshold(t_ref=5)  # dilate expansion
        self.r_ring_in = t_calc.get_pxl_threshold(t_ref=10)  # inner ring delta
        self.r_ring_out = self.r_ring_in + t_calc.get_pxl_threshold(t_ref=8)
        self.pad = self.r_ring_out + t_calc.get_pxl_threshold(t_ref=20)

        # labels for categorisation
        self.cold_ids = [k for k, v in tuf_classes.items() if "cold" in v]
        self.building_id = next(k for k, v in tuf_classes.items() if v == "building")

    def extract(
        self,
        img_name: str,
        taseg: np.ndarray,
        tufseg: np.ndarray,
    ) -> dict:
        """
        Get dictionary with all information for regions in a given image.

        :param img_name: name of image
        :param taseg: TASeg array mask prediction output of image
        :param tufseg: TUFSeg array mask prediction output of image
        :return: Dict of all TA regions in the image and their attributes
        """
        logger.debug("Extracting regions...")

        # get out_labelled array where each unique region has own label
        taseg_label, num_labels = label(taseg, return_num=True)

        # merge regions
        taseg_label = self._merge_regions(taseg_label)
        regions = regionprops(taseg_label)

        # get dict for all merged regions in image
        taseg_regions_dict = {}
        for r in regions:
            r_dict = {"image_name": img_name}
            r_dict.update(self._get_region_attributes(r, taseg_label, tufseg))
            taseg_regions_dict[r.label] = r_dict

        return taseg_regions_dict

    def _merge_regions(self, taseg_label: np.ndarray) -> np.ndarray:
        """
        Merge smaller regions into larger ones if they lie within the
        larger's dilated area.

        :param taseg_label: Array TASeg mask with a unique label for each region
        :return: updated taseg_label with merged regions
        """
        regions = regionprops(taseg_label)

        s_regions = [r for r in regions if r.area <= self.t_area]
        l_regions = [r for r in regions if r.area > self.t_area]
        l_regions = sorted(l_regions, key=lambda r: r.area, reverse=True)

        footprint = disk(self.r_dil)
        merged_regions = set()

        small_centroids = {}
        for sr in s_regions:
            c_row, c_col = sr.centroid
            c_row = min(max(int(round(c_row)), 0), taseg_label.shape[0] - 1)
            c_col = min(max(int(round(c_col)), 0), taseg_label.shape[1] - 1)
            small_centroids[sr.label] = (c_row, c_col)

        for lr in l_regions:
            lr_label = lr.label
            lr_mask = taseg_label == lr_label

            # dilate footprint of large region
            lr_dil = binary_dilation(lr_mask, footprint)  # bool array

            # loop through all to see whether their centroid lies in the lr
            for sr_label, (c_row, c_col) in small_centroids.items():
                if sr_label == lr_label or sr_label in merged_regions:
                    continue

                if lr_dil[c_row, c_col]:
                    taseg_label[taseg_label == sr_label] = lr_label
                    merged_regions.add(sr_label)

        if merged_regions:
            logger.debug(f"Regions merged:\t{merged_regions}")
        return taseg_label

    def _get_region_attributes(
        self, r, taseg_label: np.ndarray, tufseg: np.ndarray
    ) -> dict:
        """
        Get all relevant attributes for current region.

        :param r: Region's regionprops object
        :param taseg_label: TASeg array mask with a unique label for each region
        :param tufseg: TUFSeg array mask
        :return: Region attribute dictionary
        """
        bbox = [
            max(0, r.bbox[0] - self.pad),
            max(0, r.bbox[1] - self.pad),
            min(self.H, r.bbox[2] + self.pad),
            min(self.W, r.bbox[3] + self.pad),
        ]

        # region patch of TASeg output
        patch_taseg_label = taseg_label[bbox[0] : bbox[2], bbox[1] : bbox[3]]
        patch_taseg_mask = patch_taseg_label == r.label

        # region patch of TUFSeg output
        patch_tufseg = tufseg[bbox[0] : bbox[2], bbox[1] : bbox[3]]

        patch_ring_mask = self._get_ring_mask(
            region_mask=patch_taseg_mask,
            taseg_label=patch_taseg_label,
            tufseg=patch_tufseg,
        )

        return {
            RKeys.KEEP: True if patch_ring_mask.size != 0 else False,
            RKeys.DROP_R: None if patch_ring_mask.size != 0 else "no ring",
            "area": r.area,
            "bbox": r.bbox,
            "centroid": r.centroid,
            "bbox_patch": bbox,
            "patch_region_mask": patch_taseg_mask,
            "patch_ring_mask": patch_ring_mask,
            "patch_tufseg": patch_tufseg,
        }

    def _get_ring_mask(
        self, region_mask: np.ndarray, taseg_label: np.ndarray, tufseg: np.ndarray
    ) -> np.ndarray:
        """
        Compute a ring band at (r_inner, r_outer] distance from region
        and return a bool array of that ring.
        Ignores pixels that come from other regions and cold objects in the
        ring and uses region-based windows (image patches) as inputs!

        :param region_mask: Bool array where region pixels are True
        :param taseg_label: Array TASeg mask with a unique label for each region
        :param tufseg: Array TUFSeg output
        :return: Bool array where ring pixels around region are True
        """
        dil_out = binary_dilation(region_mask, disk(self.r_ring_out))
        dil_in = binary_dilation(region_mask, disk(self.r_ring_in))
        ring_mask = dil_out & (~dil_in)

        # remove region pxl from inside the ring (current & close neighbours)
        ring_mask &= taseg_label == 0

        # remove "cold" pxl from inside the ring
        ring_mask &= ~np.isin(tufseg, self.cold_ids)

        # remove "building" pxl from inside the ring IF region is NOT a building
        region_is_building = np.any(tufseg[region_mask] == self.building_id)
        if not region_is_building:
            ring_mask &= tufseg != self.building_id

        return ring_mask
