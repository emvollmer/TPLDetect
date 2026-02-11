"""
--- UTILS ---
Postprocessing utilities
"""

from enum import Enum
from typing import Iterator, Tuple


class RegionDictKeys:
    KEEP = "keep"
    DROP_R = "drop_reason"


class ThresholdCalculator:
    def __init__(self, flight_height):
        self.flight_height = flight_height

    def get_pxl_threshold(self, t_ref: int):
        """
        Scales pixel thresholds based on camera distance aka height.
        Inverse relationship: the further away, the smaller the threshold

        :param t_ref: reference threshold
        :return: pixel threshold for the given ref threshold (at least = 1)
        """
        h_ref = 60
        h_given = self.flight_height
        t_given = int(round(t_ref * h_ref / h_given))
        return max(1, t_given)


class ThermalSeverity(Enum):
    UNCRITICAL = ("uncritical", 5, "lightgray", False)
    MODERATE = ("moderate", 10, "orange", True)
    PRONOUNCED = ("pronounced", 15, "darkorange", True)
    CRITICAL = ("critical", float("inf"), "darkred", True)

    def __init__(self, label, limit, color, keep):
        self.label = label
        self.limit = limit
        self.color = color
        self.keep = keep

    @classmethod
    def get(cls, delta):
        for stage in cls:
            if delta < stage.limit:
                return stage
        return cls.CRITICAL


def iter_active_regions(regions: dict) -> Iterator[Tuple[int, dict]]:
    """
    Iterate through regions dict, yielding (region_idx, region_dict) only for
    active regions (those that haven't been dropped).

    :param regions: regions dict
    :yield: (r_idx, r_dict) tuples
    """
    for r_idx, r_dict in regions.items():
        if r_dict.get(RegionDictKeys.KEEP, True):
            yield r_idx, r_dict
