"""
--- UTILS ---
Functions to read and extract relevant geodata from shapefiles
"""

import logging
from pathlib import Path
import geopandas as gpd
import re
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


def extract_build_shapes(build_path: Path, epsg: int) -> tuple:
    """
    Extract building shapes and get correct tags in dictionary

    Tags can differ, such as in munich and karlsruhe
    - MU: building height tag = "HOEHEGEB"; ground height tag = "HOEHEGRUND"
    - KA: building height tags = "GEBH_MIN, GEBH_MAX"; ground height tag = "GELH_MIN"

    :return: build_shapes, build_height_tags, ground_height_tag
    """
    shp = gpd.read_file(build_path).set_crs(epsg=epsg)
    build_tags = [
        k
        for k in shp
        if (re.search("GEB", k) and re.search("H", k)) or re.search("BUILD", k)
    ]
    ground_tags = [k for k in shp if re.search("(GRUND|GROUND|GEL|GRD)", k)]
    return shp, build_tags, ground_tags


def extract_dhs_shapes(dhs_path: Path, buffer: float = 3.5) -> tuple:
    """
    Extract geographical pipeline locations from network shapefile and apply
    buffer.
    CRS is read from the .prj

    :param dhs_path: district heating system shapefile path
    :param buffer: (optional) shapefile buffer [m] if not default
    :return: EPSG, shapes (list of LineString objects with coordinates)
    """
    if dhs_path.suffix != ".shp":
        raise Exception(f"DHS path {dhs_path} is not a .shp file!")

    # read shapefile
    shp = gpd.read_file(dhs_path)
    epsg = shp.crs.to_epsg()

    # check shapes are in a metre-based CRS (to match buffer unit!)
    if shp.crs.axis_info[0].unit_name.lower() not in (
        "metre",
        "meter",
        "metres",
        "meters",
    ):
        logger.warning(
            f"DHS shapefile provided EPSG:{epsg} which is not "
            f"metre-based! Changing to UTM-based one..."
        )
        latlon_centroid = shp.to_crs(4326).unary_union.centroid
        epsg = get_epsg_from_gps(lat=latlon_centroid.y, lon=latlon_centroid.x)
        shp = shp.to_crs(epsg=epsg)

    shp["geometry"] = shp.buffer(buffer)  # add buffer around shapes
    shapes = [feat["geometry"] for feat in shp.__geo_interface__["features"]]
    return epsg, shapes


def get_epsg_from_gps(lat: float, lon: float) -> int:
    """Returns the most regionally appropriate EPSG code for a UTM-based CRS,
    based on GPS latitude and longitude.

    :param lat: latitude of coordinate
    :param lon: longitude of coordinate
    :return: EPSG code
    """
    zone = int((lon + 180) / 6) + 1
    north = lat >= 0

    def log(region, datum, epsg):
        logger.info(
            f"{region}: {datum} UTM zone {zone}{'N' if north else 'S'} → EPSG:{epsg}"
        )

    # ----- Europe (ETRS89)
    if 34 <= lat <= 72 and -30 <= lon <= 60:
        epsg = 25800 + zone
        log("Europe", "ETRS89", epsg)
        return epsg

    # ----- North America (NAD83)
    elif 5 <= lat <= 85 and -170 <= lon <= -30:
        epsg = 26900 + zone
        log("North America", "NAD83", epsg)
        return epsg

    # ----- South America (SIRGAS2000)
    elif -60 <= lat <= 15 and -90 <= lon <= -30:
        epsg = 31900 + zone
        log("South America", "SIRGAS2000", epsg)
        return epsg

    # ----- Africa (WGS84)
    elif -35 <= lat <= 38 and -20 <= lon <= 55:
        epsg = (32600 if north else 32700) + zone
        log("Africa", "WGS84", epsg)
        return epsg

    # ----- Australia (GDA2020 MGA)
    elif -45 <= lat <= -10 and 110 <= lon <= 160:
        epsg = 7849 + (zone - 49)  # Correct formula
        log("Australia", "GDA2020", epsg)
        return epsg

    # ----- China (fallback to WGS84 UTM)
    elif 18 <= lat <= 54 and 73 <= lon <= 135:
        epsg = (32600 if north else 32700) + zone
        log("China", "WGS84 fallback", epsg)
        return epsg

    # ----- India, SE Asia, Japan, Russia east, etc.
    elif 5 <= lat <= 55 and 60 <= lon <= 150:
        epsg = (32600 if north else 32700) + zone
        log("Asia", "WGS84 fallback", epsg)
        return epsg

    # ----- Default fallback
    else:
        epsg = (32600 if north else 32700) + zone
        log("Default", "WGS84 fallback", epsg)
        return epsg


def extract_elevation(utm_e: float, utm_n: float, dtm_data) -> float:
    """
    Gets an image's elevation by finding the closest point to the image's
    coordinate and extracting its elevation value. Elevation data comes from
    the Digital Terrain Model.

    :param utm_e: UTM easting image coordinate
    :param utm_n: UTM northing image coordinate
    :param dtm_data: digital terrain data
    :return: coord_elev = terrain elevation at the given coordinate
    """
    # find the closest point to given coordinate using KD Tree
    tree = cKDTree(dtm_data[:, [0, 1]])
    dist, index = tree.query([utm_e, utm_n], k=1, p=2)

    # extract elevation value from row of the closest point in data
    coord_elev = dtm_data[index][2]

    return coord_elev
