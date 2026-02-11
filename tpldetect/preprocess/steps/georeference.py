"""
--- PREPROCESSING STEP FOR TASeg ---
Georeference images

SOURCE:
{1} LOD1 Model of buildings, DTM (digital terrain model):
Governmental agencies, such as the agency for Surveying, Geoinformation,
etc (https://www.ldbv.bayern.de/englisch.html)
{2} FLIR camera parameters:
https://flir.custhelp.com/app/answers/detail/a_id/3395/
{3} Calculating GSD (metres):
https://support.pix4d.com/hc/en-us/articles/202560249-TOOLS-GSD-calculator
{4} Georeference using GCPs: "Geoprocessing with Python" - C. Garrard
{5} Rasterio and GeopPandas for working with vector and raster data:
https://rasterio.readthedocs.io/en/latest/topics/masking-by-shapefile.html
https://geopandas.org/reference.html#geopandas.GeoSeries.buffer
https://geopandas.org/set_operations.html
{6} cKDTree algorithm for finding closest neighbouring point:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html
"""

import math
from datetime import datetime
from pathlib import Path
import logging

from affine import Affine
import geopandas as gpd
from rasterio.crs import CRS
from osgeo import gdal
from shapely.geometry import Point
from tqdm import tqdm

from tpldetect.config.logger import log_status, log_runtime, log_warning
from tpldetect.engine import get_context
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.preprocess.utils.metadata import ImgMetaCollector
from tpldetect.preprocess.utils.shapedata import extract_build_shapes, extract_elevation

logging.getLogger("rasterio").setLevel(logging.WARNING)  # don't add to log
logger = logging.getLogger(__name__)


class Georeferencer:
    """
    Georeferencer class
    """

    build_shapes: gpd.GeoDataFrame = None
    build_height_tags: list = None
    ground_height_tag: str = None
    angle_threshold: int = None

    def __init__(
        self,
        engine,
        epsg: int,
        ua_model: str,
        initial_ground_elev: float,
        dtm_data,
        build_path: Path,
    ):
        """
        Initialise class

        :param engine: Engine for parallelisation
        :param epsg: EPSG code
        :param ua_model: UA model
        :param initial_ground_elev: initial ground elevation
        :param dtm_data: DTM data
        :param build_path: Path to building shapes data
        """
        self.engine = engine
        self.epsg = epsg
        self.elev_grd_initial = initial_ground_elev
        self.dtm_data = dtm_data

        self.build_shapes, self.h_build_tags, self.h_grd_tag = extract_build_shapes(
            build_path=build_path, epsg=self.epsg
        )
        log_status(
            logger,
            "AUX DATA",
            "Building LOD1 model shapes loaded.",
            extra_text=f"Tag(s) for building height:\t{self.h_build_tags}'"
            f"\nTag for ground height:\t{self.h_grd_tag}",
        )

        if ua_model == "DJI_M300":  # small -> less stable -> broad sorting
            self.angle_threshold = 20
        elif ua_model == "DJI_M600":  # large -> more stable -> narrow sorting
            self.angle_threshold = 8
        else:
            log_warning(
                logger,
                "User-defined UA model unknown - no tested threshold for the "
                "removal of images with false attitudes exists! Default: 180°",
            )
            self.angle_threshold = 180

    # -------------------------------------------------
    # Parallel entrypoint
    # -------------------------------------------------
    def run(self, images: dict) -> dict:
        """
        Parallel filling of images[idx][GEOREF] with georeferencing metadata

        :param images: dict mapping idx -> {PATH: Path, ..., TEMP_PROC: np}
        :returns: updated images dict -> {..., GEOREF: np, ...}
        """

        log_status(logger, "TASeg", "Step 4/6: Georeference thermal arrays")
        tic = datetime.now()

        items = list(images.items())  # (idx, img_dict)
        context = {"georef": self}

        pbar = tqdm(
            self.engine.run(items, worker_georef, context=context),
            total=len(items),
            desc="Georeferencing",
        )

        for idx, meta in pbar:
            images[idx][Keys.GEOREF] = meta
            if meta is None:
                images[idx][Keys.SKIP] = True
                images[idx][Keys.SKIP_R] = Keys.GEOREF
                logger.debug(f"Skipping {images[idx][Keys.PATH].stem}: {Keys.GEOREF}")

        log_runtime(logger, tic, f"Time to compute {len(images)} georef meta")
        return images

    # -------------------------------------------------
    # Single-image logic
    # -------------------------------------------------
    def georeference_img(self, img_dict: dict) -> dict | None:
        """
        Coordinate georeferencing of a given image

        :param img_dict: specific subdict for current image from images dict
        :return: georeferencing metadata for current image
        """
        img_path = img_dict[Keys.PATH]

        # --- 1. extract metadata
        img_meta = ImgMetaCollector(img_path=img_path, epsg=self.epsg)
        int_meta = img_meta.get_sensor_metadata()  # internal metadata
        ext_meta = img_meta.get_flight_metadata()  # external metadata

        # --- 2. assess image angles
        if not self.assess_angles(
            gimbal_yaw=ext_meta["gimbal_yaw"], platform_yaw=ext_meta["platform_yaw"]
        ):
            return None

        # define heading angle as gimbal yaw angle (python works with radians!)
        heading = math.radians(ext_meta["gimbal_yaw"])

        # --- 3. get corresponding ground control points to image corners
        H = self.calculate_flight_height(
            utm_e=img_meta.utm_e,
            utm_n=img_meta.utm_n,
            h_rec=round(ext_meta["ua_height"]),
        )

        # Calculate ground sample distance [cm/pxl], image footprint w / h [m]
        GSD = (int_meta["s_w"] * H * 100) / (int_meta["f"] * int_meta["img_w"])
        grd_w = (GSD * int_meta["img_w"]) / 100
        grd_h = (GSD * int_meta["img_h"]) / 100

        # coordinates on ground [m] of image center and all corners
        GCP_list = self.get_corner_gcp(
            utm_e=img_meta.utm_e,
            utm_n=img_meta.utm_n,
            grd_w=grd_w,
            grd_h=grd_h,
            kappa=heading,
        )

        # coordinates in image [pixels] of image center and all corners
        pix_list = [(640 / 2, 512 / 2), (0, 0), (640, 0), (0, 512), (640, 512)]

        # --- 4. calculate georeferencing meta (affine transformation matrix)
        georef_meta = self.get_georef_meta(
            img_shape=(int_meta["img_h"], int_meta["img_w"]),  # T_array,
            gcp_coords=GCP_list,
            gcp_pixels=pix_list,
        )
        if georef_meta["transform"] is None:
            return None

        return georef_meta

    def assess_angles(self, gimbal_yaw, platform_yaw) -> bool:
        """
        Assess whether recorded values are good enough for georeferencing by
        comparing the difference of camera gimbal and ua platform yaw angles
        with an experimentally determined threshold. If the difference is
        lower, the image is presumed to be good enough. Otherwise, the image
        will not be considered any further.

        :param gimbal_yaw: gimbal yaw angle from image exif
        :param platform_yaw: flight yaw angle from image exif
        :return: True if good enough, False if to be sorted out
        """
        delta = abs(gimbal_yaw - platform_yaw)

        # to ensure delta is correctly calculated in given range [-180°, 180°]
        # of two half circles
        if delta > 180:
            delta = 360 - delta

        # threshold for the delta value depends on the UA
        if delta > self.angle_threshold:
            logger.debug(
                f"...delta between gimbal and camera at {round(delta, 1)} "
                f"(> {self.angle_threshold}°)! Current image sorted out."
            )
            return False
        else:
            return True

    def calculate_flight_height(
        self, utm_e: float, utm_n: float, h_rec: float
    ) -> float:
        """
        Calculates the UA's true flight height (cam to surface) depending on
        terrain changes (DTM data) and building (3D LoD1 model) data.
        Extracts polygons from LoD1 model and compare them to image
        coordinate to see whether the image was taken above of a building -
        in which case the building and surrounding ground height are taken
        into account.
        Everything is calculated in UTM CRS, because all coordinates
        in shapefiles are given in that CRS.

        :param utm_e: Easting [meters] in UTM of image location coordinate
        :param utm_n: Northing [meters] in UTM of image location coordinate
        :param h_rec: recorded height of UA above ground (not sea level)
        :return: h_true = true UA height = true distance between camera and
        ground
        """
        coord = Point(utm_e, utm_n)

        matches = []
        # find out if image coordinate lies within a building
        for x in range(len(self.build_shapes)):
            # saves "False" = no intersect / "True" = intersect to list {15}
            matches.append(coord.within(self.build_shapes["geometry"].loc[x]))

        # if a match exists, assign each building a number according to
        # their shapefile list position and return that number
        pos_of_match = [y for y, x in enumerate(matches) if x]

        # Determine true UA height considering elevation changes & buildings
        # ----- Not above building
        if not pos_of_match:
            elev_grd = extract_elevation(utm_e, utm_n, self.dtm_data)

            if elev_grd == self.elev_grd_initial:
                h_true = h_rec
            elif elev_grd > self.elev_grd_initial:
                h_true = h_rec - round(elev_grd - self.elev_grd_initial, 3)
            else:
                h_true = h_rec + round(self.elev_grd_initial - elev_grd, 3)

        # ----- Above building
        else:
            # Extract height of matched building from building shapes
            elev_grd = float(
                self.build_shapes[self.h_grd_tag].loc[pos_of_match].values[0]
            )
            h_build_vals = [
                float(self.build_shapes[tag].loc[pos_of_match].values[0])
                for tag in self.h_build_tags
            ]
            h_build = sum(h_build_vals) / len(h_build_vals)

            # Make sure building height is relative (does not include elevation)
            if h_build > elev_grd:
                h_build = h_build - elev_grd

            # Determine true UA height
            if elev_grd == self.elev_grd_initial:
                h_true = h_rec - h_build
            elif elev_grd > self.elev_grd_initial:
                h_true = h_rec - round(elev_grd - self.elev_grd_initial, 3) - h_build
            else:
                h_true = h_rec + round(self.elev_grd_initial - elev_grd, 3) - h_build
            logger.debug(
                f"...image above building {pos_of_match} of height {h_build} m."
                f" Flight height changed to {h_true} m to reflect this."
            )
        return h_true

    @staticmethod
    def get_corner_gcp(
        utm_e: float, utm_n: float, grd_w: float, grd_h: float, kappa: float
    ) -> list:
        """
        Calculate ground points that should coincide with image corners using
        the general assumption that distance from camera to ground varies
        depending on the difference in elevation to the starting point
        (image 1 of respective set) and whether the image was taken
        above a building.

        :param utm_e: image center coordinate easting
        :param utm_n: image center coordinate northing
        :param grd_w: image width footprint on ground [m]
        :param grd_h: image height footprint on ground [m]
        :param kappa: heading angle
        :return: GCP = list of ground control points of corners
        """
        # ----- Define necessary angle alpha and length of diagonal from
        #       image center to corner
        d = math.sqrt((grd_w / 2) ** 2 + (grd_h / 2) ** 2)  # diagonal
        alpha = math.atan(grd_h / grd_w)

        # ----- Define list of gcps
        # Calculate corner points
        UTM = [  # 1. GCP = UL corner
            (utm_e - d * math.cos(alpha - kappa), utm_n + d * math.sin(alpha - kappa)),
            # 2. GCP = UR corner
            (utm_e + d * math.cos(alpha + kappa), utm_n + d * math.sin(alpha + kappa)),
            # 3. GCP = LL corner
            (utm_e - d * math.cos(alpha + kappa), utm_n - d * math.sin(alpha + kappa)),
            # 4. GCP = LR corner
            (utm_e + d * math.cos(alpha - kappa), utm_n - d * math.sin(alpha - kappa)),
        ]

        GCP = [(utm_e, utm_n)]  # GCP list: #0. GCP = Center Point
        for coord in UTM:
            GCP.append(coord)  # add to GCP list

        return GCP

    def get_georef_meta(
        self,
        img_shape: tuple[int, int],  # T_array: np.ndarray,
        gcp_coords: list,
        gcp_pixels: list,
    ) -> dict:
        """
        Georeferences an input .jpg image using given GCPs and their associated
        image pixel values. Saves output .tiff image to destination directory.

        :param img_shape: image shape (height, width)
        # :param T_array: temperature array of current image
        :param gcp_coords: List of UTM easting/northing coordinates of each GCP
        :param gcp_pixels: List of pixel values matching the GCPs
        :return: dict containing georeferencing metadata
        """
        # --- 1. compute GDAL GCPs
        gcp_list = [
            gdal.GCP(
                gcp_coords[x][0],
                gcp_coords[x][1],
                0,
                gcp_pixels[x][0],
                gcp_pixels[x][1],
            )
            for x in range(len(gcp_coords))
        ]

        # --- 2. compute GeoTransform from GCPs
        gdal_transform = gdal.GCPsToGeoTransform(gcp_list)
        rasterio_transform = Affine.from_gdal(*gdal_transform)

        # --- 3. construct raster metadata (to emulate what rasterio would save)
        georef_T_arr_meta = {
            "driver": "GTiff",
            "dtype": "float32",  # str(T_array.dtype),
            "nodata": None,
            "height": img_shape[0],  # T_array.shape[0],
            "width": img_shape[1],  # T_array.shape[1],
            "count": "1",
            "crs": CRS.from_epsg(self.epsg),
            "transform": rasterio_transform,
        }
        logger.debug(georef_T_arr_meta)
        return georef_T_arr_meta


# -------------------------------------------------
# Worker function for multiprocessing
# -------------------------------------------------
def worker_georef(item: tuple[int, dict]) -> tuple:
    """
    Worker for georeferencing parallelisation

    :param item consisting (idx, img_dict)
    where img_dict -> {PATH: Path, TEMP_PROC: np.ndarray, ...}
    """
    ctx = get_context()
    georef: Georeferencer = ctx["georef"]

    idx, img_dict = item
    meta = georef.georeference_img(img_dict=img_dict)
    return idx, meta
