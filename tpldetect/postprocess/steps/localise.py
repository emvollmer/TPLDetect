import logging

import pyproj
from affine import Affine
from rasterio import features
from shapely.ops import unary_union
from shapely.geometry import shape

from tpldetect.config.logger import log_warning
from tpldetect.postprocess.utils import iter_active_regions

logger = logging.getLogger(__name__)


class Locator:
    def __init__(self, epsg: int):
        self._to_wgs84 = pyproj.Transformer.from_crs(
            f"EPSG:{epsg}", "EPSG:4326", always_xy=True
        )

    def run(self, regions: dict, transform):
        logger.debug("Running locator...")

        for r_idx, r_dict in iter_active_regions(regions):
            utm_poly, utm_centre, gps_centre = self._get_region_location_data(
                r_dict, transform
            )
            r_dict["utm_centroid"] = utm_centre
            r_dict["gps_centroid"] = gps_centre
            r_dict["utm_polygon"] = utm_poly

        return regions

    def _get_region_location_data(self, r_dict, transform) -> tuple:

        # Polygon
        region_mask = r_dict["patch_region_mask"]
        r0, c0, _, _ = r_dict["bbox_patch"]  # (minr, minc, maxr, maxc)

        # --- map patch pixels coords -> image pixels coords -> UTM world coords
        patch_transform = transform * Affine.translation(c0, r0)

        polys = []
        for geom_mapping, val in features.shapes(
            region_mask.astype("uint8"), mask=region_mask, transform=patch_transform
        ):
            g = shape(geom_mapping)
            if not g.is_empty:
                polys.append(g)

        if not polys:
            log_warning(logger, f"Region without valid poly in {r_dict['image_name']}!")
            utm_poly = None
        else:
            utm_poly = unary_union(polys).buffer(0)  # clean self-intersections

        # Centroid
        py, px = r_dict["centroid"]
        x, y = transform * (px, py)  # (easting, northing)
        # --- UTM
        utm_centroid = (x, y)
        # --- GPS
        lon, lat = self._to_wgs84.transform(x, y)
        gps_centroid = (lat, lon)

        return utm_poly, utm_centroid, gps_centroid
