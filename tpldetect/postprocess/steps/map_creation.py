"""
--- POSTPROCESSING STEP ---
Map creator for understandable outputs
"""

import base64
import logging
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import geopandas as gpd
from shapely.geometry import shape

from tpldetect.config.logger import log_status
from tpldetect.postprocess.utils import ThermalSeverity

logger = logging.getLogger(__name__)

ICON_MAP = {
    "building": "fa-home",
    "car (cold)": "fa-light fa-car",
    "car (warm)": "fa-solid fa-car",
    "manhole (cold)": "fa-light fa-circle",
    "manhole (warm)": "fa-solid fa-circle",
    "person": "fa-user",
    "street lamp (cold)": "fa-regular fa-lightbulb",  # Outline version
    "street lamp (warm)": "fa-solid fa-lightbulb",  # Solid/Filled version
    None: "fa-fire-flame-simple",
}


class MapCreator:
    """
    Map creator class.
    """

    def __init__(
        self,
        plots_bbox_dir: Path,
        plots_patch_dir: Path,
        dst_dir: Path,
        epsg: int,
        dhs_shapes: list,
    ):
        """
        Initialise class.

        :param plots_bbox_dir: Path to images folder to plot in map icons.
        :param dst_dir: Path to destination folder to save map to.
        :param epsg: EPSG code of source projection.
        :param dhs_shapes: List of LineString DHS shapes
        """
        self.plots_bbox_dir = plots_bbox_dir
        self.plots_patch_dir = plots_patch_dir
        self.dst_dir = dst_dir
        self.map_path = Path(dst_dir, "map.html")

        self.m = folium.Map(tiles="OpenStreetMap", max_zoom=22)
        self.m.get_root().header.add_child(
            folium.Element(
                '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/'
                'libs/font-awesome/6.4.2/css/all.min.css">'
            )
        )

        # Add dhs shapes
        dhs_gdf = gpd.GeoDataFrame(geometry=[shape(s) for s in dhs_shapes], crs=epsg)
        self.dhs_gdf_gps = dhs_gdf.to_crs(epsg=4326)
        folium.GeoJson(
            self.dhs_gdf_gps, name="District heating network", style_function=dhs_style
        ).add_to(self.m)

        # Map bounds
        b = self.dhs_gdf_gps.total_bounds
        self.m.fit_bounds([[b[1], b[0]], [b[3], b[2]]], padding=(20, 20))

    def run(self, df: pd.DataFrame):
        """
        Run map creation.

        :param df: DataFrame of leak candidates.
        :return: Layered map stored to "map.html".
        """
        df["desc"] = (
            "ID "
            + df["region_id"].astype(str)
            + " (Image "
            + df["image_name"].astype(str)
            + ", Region "
            + df["image_region_idx"].astype(str)
            + ")"
        )

        fg_hotspots = folium.FeatureGroup(name="All candidates (incl. TUF)")
        fg_hotspots_unique = folium.FeatureGroup(
            name="All unique candidates (incl. TUF)"
        )
        fg_anomalies = folium.FeatureGroup(name="Leak candidates")
        fg_anomalies_unique = folium.FeatureGroup(name="Unique leak candidates")

        for idx, row in df.iterrows():
            img_name = f"{row['image_name']}_{row['image_region_idx']}.png"
            img_bbox_src = img_to_data_uri(Path(self.plots_bbox_dir, img_name))
            img_patc_src = img_to_data_uri(Path(self.plots_patch_dir, img_name))

            lat, lon = row["gps_centroid"]
            category = row["final_category"]
            severity = row["severity"]
            dup_group = row["duplicate_group"]
            icon = ICON_MAP.get(category, ICON_MAP[None])
            colour = ThermalSeverity.UNCRITICAL.color

            # --- only anomalies are coloured by severity
            if category not in ICON_MAP.keys():
                category = "anomaly"
                colour = ThermalSeverity[severity.upper()].color

            # --- LAYER 1: define markers for "hotspots" map
            base_tag = f"""
                <b>Image:</b> {row["image_name"]}<br>
                <b>Region ID:</b> {row["image_region_idx"]}<br>
                <b>UTM coordinate:</b> {row["utm_centroid"]}<br>
                <b>GPS coordinate:</b> {row["gps_centroid"]}<br>
                <b>Area [pixels]:</b> {row["area"]}<br>
                <b>Delta T [°C]:</b> {row["delta_T"]:.2f}<br>
            """
            img_tag = f"""
            <hr>
                <div style="display: flex; gap: 10px; height: 200px;
                width: 100%;">
                    <img src="{img_bbox_src}" alt="No image"
                         style="height: 100%; width: auto; border-radius: 5px;">
                    <img src="{img_patc_src}" alt="No image"
                         style="height: 100%; width: auto; border-radius: 5px;">
                </div>
            """
            html = f"""
            <div style="font-family: sans-serif; width: 500px;">
                <h4><b style="color: {colour};">{severity.upper()}</b>
                {category}
                </h4>
                {base_tag}
                {img_tag}
            </div>
            """
            popup = folium.Popup(folium.Html(html, script=True), max_width=600)

            marker = folium.Marker(
                location=[lat, lon],
                popup=popup,
                icon=folium.Icon(icon=icon, prefix="fa", color=colour),
            )
            marker.add_to(fg_hotspots)

            # --- LAYER 2: define markers for"unique hotspots" map
            if isinstance(dup_group, int):
                unique_html = html
                marker_unique = folium.Marker(
                    location=[lat, lon],
                    popup=folium.Popup(folium.Html(html, script=True), max_width=600),
                    icon=folium.Icon(icon=icon, prefix="fa", color=colour),
                )
                marker_unique.add_to(fg_hotspots_unique)

            elif isinstance(dup_group, list):
                desc_list = [
                    df.loc[df["region_id"] == r_id, "desc"].values[0]
                    for r_id in dup_group
                    if r_id != row["region_id"]
                ]
                desc_str = "<br>".join(desc_list)

                unique_html = f"""
                    <div style="font-family: sans-serif; min-width: 200px;">
                        <h4><b style="color: {colour};">{severity.upper()}</b>
                        {category}
                        </h4>
                        {base_tag}
                        <b>Duplicates:</b> {desc_str}<br>
                        {img_tag}
                    </div>
                    """
                marker_unique = folium.Marker(
                    location=[lat, lon],
                    popup=folium.Popup(
                        folium.Html(unique_html, script=True), max_width=600
                    ),
                    icon=folium.Icon(icon=icon, prefix="fa", color=colour),
                )
                marker_unique.add_to(fg_hotspots_unique)
            else:
                unique_html = None

            # --- LAYER 3: define markers for "anomaly" map
            if colour != ThermalSeverity.UNCRITICAL.color:
                marker_anom = folium.Marker(
                    location=[lat, lon],
                    popup=folium.Popup(folium.Html(html, script=True), max_width=600),
                    icon=folium.Icon(icon=icon, prefix="fa", color=colour),
                )
                marker_anom.add_to(fg_anomalies)

                # --- LAYER 4: define markers for "unique anomalies" map
                if unique_html:
                    marker_anom_unique = folium.Marker(
                        location=[lat, lon],
                        popup=folium.Popup(
                            folium.Html(unique_html, script=True), max_width=600
                        ),
                        icon=folium.Icon(icon=icon, prefix="fa", color=colour),
                    )
                    marker_anom_unique.add_to(fg_anomalies_unique)

        # add feature groups to map
        fg_hotspots.add_to(self.m)
        fg_hotspots_unique.add_to(self.m)
        fg_anomalies.add_to(self.m)
        fg_anomalies_unique.add_to(self.m)
        folium.LayerControl().add_to(self.m)

        # save map
        self.m.save(self.map_path)
        log_status(logger, "STATUS", f"Saved map to {self.map_path}")


def img_to_data_uri(img_path: Path) -> str:
    """
    Embed a local image into HTML as a data URI.

    :param img_path: Path to the image
    :return: encoded data URI
    """
    if img_path.is_file():
        with open(img_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    else:
        return ""  # fallback if image is missing


def dhs_style(_feature: dict[str, Any]) -> dict:
    """
    Style function for Folium GeoJson layers.

    :param _feature: GeoJSON feature dictionary provided by Folium.
    :return: dhs style dictionary
    """
    return {
        "fillColor": "#3186cc",
        "color": "#3186cc",
        "weight": 1,
        "fillOpacity": 0.5,
    }
