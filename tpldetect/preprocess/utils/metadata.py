"""
--- UTILS ---
Functions to extract image metadata and perform basic calculations
"""

import logging
import re

from PIL import Image
from PIL.ExifTags import GPSTAGS
from PIL.ExifTags import TAGS
from pyproj import Transformer

logger = logging.getLogger(__name__)

XMP_FIELDS = {
    "ua_height": {"tag": "RelativeAltitude"},
    "platform_yaw": {"tag": "FlightYawDegree", "proc": lambda x: -x},
    "gimbal_yaw": {"tag": "GimbalYawDegree", "proc": lambda x: -x},
}


class ImgMetaCollector:
    utm_e: float = None
    utm_n: float = None

    def __init__(self, img_path, epsg: int = None):
        self.img_path = img_path
        self.exif = self.get_exif()
        self.lat, self.lon = self.get_gps_coordinates()
        if epsg is not None:
            self.utm_e, self.utm_n = self.get_utm_coordinates(epsg)

    def get_exif(self):
        """
        Extract EXIF metadata from an image
        :return: image EXIF metadata
        """
        with Image.open(self.img_path) as img:
            exif = {TAGS[k]: v for k, v in img._getexif().items() if k in TAGS}
        return exif

    def get_sensor_metadata(self) -> dict:
        """Get sensor-based metadata from image exif
        :return: sensor-based metadata
        """
        sensor_properties = {
            "img_w": self.exif["ExifImageWidth"],
            "img_h": self.exif["ExifImageHeight"],
            "f": self.exif["FocalLength"],
            "s_w": self.exif["FocalPlaneXResolution"],
        }
        return sensor_properties

    def get_flight_metadata(self) -> dict:
        """
        Extract relevant attitude / ua_height information from XML packet in
        image
        :return: flight metadata
        """
        xmp = self.exif["XMLPacket"].decode("utf-8")

        flight_properties = {}
        for key, field in XMP_FIELDS.items():
            t = field["tag"]
            try:
                val = float(
                    re.search(rf"<drone-dji:{t}>(.*)</drone-dji:{t}>", xmp).group(1)
                )
            except AttributeError:
                raise ValueError(f"Missing XMP tag: {t}")

            # DJI/navigation yaw given in clockwise-positive, math yaw requires
            # counter-clockwise-positive, so processing included to negate!
            proc = field.get("proc", lambda x: x)
            flight_properties[key] = proc(val)

        return flight_properties

    def get_gps_coordinates(self) -> tuple:
        """
        Get GPS coordinate in DMS and convert to decimal degrees lat and lon.
        :return: longitude, latitude = GPS image coordinate
        """
        # ------------- get specific geographic attributes stored in "GPSInfo"
        geotagging = {}
        for key, val in GPSTAGS.items():
            if key in self.exif["GPSInfo"]:
                geotagging[val] = self.exif["GPSInfo"][key]

        # ------------- call function deci_from_dms to convert GPS lat/lon from
        #               degrees, minutes, seconds to decimal degrees
        latitude = deci_from_dms(
            geotagging["GPSLatitude"], geotagging["GPSLatitudeRef"]
        )
        longitude = deci_from_dms(
            geotagging["GPSLongitude"], geotagging["GPSLongitudeRef"]
        )
        return latitude, longitude

    def get_utm_coordinates(self, epsg: int) -> tuple:
        """
        Convert coordinate from EPSG 4326 to fitting UTM EPSG

        :param epsg: EPSG of CRS
        :return: coordinate in UTM format
        """
        transformer = Transformer.from_crs("epsg:4326", f"epsg:{epsg}")
        UTM_easting, UTM_northing = transformer.transform(self.lat, self.lon)
        return UTM_easting, UTM_northing


def deci_from_dms(dms, ref: str) -> float:
    """
    Converts DMS (degrees, minutes, seconds) to decimal degrees

    :param dms: single GPS value in DMS format
    :param ref: hemisphere ('N' or 'S' / 'E' or 'W') => here: 'N', 'E'
    :return: decimal_degrees = single GPS value in decimal degrees
    """

    degrees = float(dms[0])
    minutes = float(dms[1]) / 60
    seconds = float(dms[2]) / 3600

    if ref in ["S", "W"]:
        degrees = -degrees
        minutes = -minutes
        seconds = -seconds

    decimal_degrees = round(degrees + minutes + seconds, 9)
    return decimal_degrees
