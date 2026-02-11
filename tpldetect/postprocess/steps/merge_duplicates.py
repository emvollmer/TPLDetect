"""
--- POSTPROCESSING STEP ---
Duplicate merger for identified regions
"""

import pandas as pd
import geopandas as gpd

from tpldetect.postprocess.utils import ThermalSeverity
from tpldetect.postprocess.utils import RegionDictKeys as RKeys


class DuplicateMerger:
    """
    Duplicate merger class.
    """

    def __init__(self, epsg: int):
        """
        Initialise class instance.

        :param epsg: EPSG code.
        """
        self.epsg = epsg
        self.tolerance_m: float = 2  # tolerance between regions in meters
        self.overlap_min: float = 0.1  # 10 % overlap of smaller polygon
        self.sev_rank = {stage.label: i for i, stage in enumerate(ThermalSeverity)}

    def run(self, candidates_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge geographically close duplicate regions.

        Logic: Only consider two regions duplicates if the following are true:
        1. Geographically close -> buffered polygon intersection for candidates
        2. Different images
        3. Same final_category
        4. Geographically close -> stricter tests of distance and overlap
        Merge together to one region by selecting a "winner" candidate using
        the priorities: severity (higher better), then delta_T, then area.

        :param candidates_df: Dataframe of leak candidate regions
        :return: updated candidates_df with merged regions
        """

        gdf = gpd.GeoDataFrame(
            candidates_df.copy(),
            geometry="utm_polygon",
            crs=f"EPSG:{self.epsg}",
        )

        # add buffer around region polygon
        gdf["utm_polygon_buff"] = gdf.geometry.buffer(self.tolerance_m)
        left = gdf.set_geometry("utm_polygon_buff")

        # --- LOGIC STEP 1
        pairs = gpd.sjoin(left, left, predicate="intersects", how="inner")
        pairs = pairs[pairs.index != pairs["index_right"]]  # remove self-pairs

        # --- LOGIC STEP 2
        if "image_name" in gdf.columns:
            pairs = pairs[pairs["image_name_left"] != pairs["image_name_right"]]

        # --- LOGIC STEP 3
        if "final_category" in gdf.columns:
            pairs = pairs[pairs["final_category_left"] == pairs["final_category_right"]]

        if pairs.empty:
            out = gdf.drop(columns=["utm_polygon_buff"]).set_geometry("utm_polygon")
            out["dup_group"] = out["region_id"]
            out["dup_of_region_id"] = out["region_id"]
            out["keep_after_dedup"] = True
            return pd.DataFrame(out)

        # --- LOGIC STEP 4
        close_pairs = self._get_true_close_pairs(gdf, pairs)
        if not close_pairs:
            out = gdf.drop(columns=["utm_polygon_buff"]).set_geometry("utm_polygon")
            out["dup_group"] = out["region_id"]
            out["dup_of_region_id"] = out["region_id"]
            out["keep_after_dedup"] = True
            return pd.DataFrame(out)

        edges = pd.DataFrame(close_pairs, columns=["a", "b"]).drop_duplicates()

        # union-find for connected components
        ids = gdf["region_id"].tolist()
        parent = {i: i for i in ids}

        def find(A):
            while parent[A] != A:
                parent[A] = parent[parent[A]]
                A = parent[A]
            return A

        def union(A, B):
            ra, rb = find(A), find(B)
            if ra != rb:
                parent[rb] = ra

        for A, B in edges.itertuples(index=False):
            union(A, B)

        gdf["dup_group"] = gdf["region_id"].map(find)

        # pick winner using priorities: severity, then delta_T, then area.
        winner_rows = []
        for _, grp in gdf.groupby("dup_group"):
            scores = grp.apply(self._score_row, axis=1).astype(float)
            best_idx = scores.idxmax()
            winner_rows.append(best_idx)

        winners = (
            gdf.loc[winner_rows, ["dup_group", "region_id"]]
            .set_index("dup_group")["region_id"]
            .to_dict()
        )
        gdf["dup_of_region_id"] = gdf["dup_group"].map(winners)

        # define column with group information for later map plotting
        group_lists = gdf.groupby("dup_group")["region_id"].apply(list)
        gdf["duplicate_group"] = gdf["dup_group"].map(group_lists)

        group_size = gdf["dup_group"].map(group_lists.apply(len))
        is_unique = group_size == 1
        is_winner = gdf["region_id"] == gdf["dup_of_region_id"]

        # --- Case A: unique -> store scalar id
        # --- Case B: winners of non-unique groups -> keep list (already set)
        # --- Case C: non-winners -> None
        gdf.loc[is_unique, "duplicate_group"] = gdf.loc[is_unique, "region_id"]
        gdf.loc[~is_winner, "duplicate_group"] = None

        # amend drop reason
        is_duplicate = gdf[RKeys.KEEP].astype(bool) & (~is_winner) & (~is_unique)
        gdf.loc[is_duplicate, RKeys.KEEP] = False
        gdf.loc[is_duplicate, RKeys.DROP_R] = "duplicate"

        gdf = gdf.set_geometry("utm_polygon").drop(
            columns=["utm_polygon_buff", "dup_group", "dup_of_region_id", "dup"],
            errors="ignore",
        )
        return pd.DataFrame(gdf)

    def _get_true_close_pairs(
        self, gdf: gpd.GeoDataFrame, pairs: gpd.GeoDataFrame
    ) -> list:
        """
        Get truly close pairs defined by stricter guidelines.

        Logic checks for:
        - centroid distance ≤ self.tolerance_m, and
        - overlap ratio ≥ self.overlap_min (of the candidate polygon).

        :param gdf: GeoDataFrame original
        :param pairs: GeoDataFrame of pair candidates to iterate through
        :return: list of close pairs that fulfill logic
        """
        close_pairs = []
        for idx_left, row in pairs.iterrows():
            idx_right = row["index_right"]

            A = gdf.loc[idx_left, "utm_polygon_buff"]
            B = gdf.loc[idx_right, "utm_polygon_buff"]

            # centroid distance threshold
            d = A.centroid.distance(B.centroid)

            if d > self.tolerance_m:
                continue

            # overlap ratio threshold
            overlap = A.intersection(B).area
            denominator = min(A.area, B.area)
            ov = 0.0 if denominator == 0 else overlap / denominator

            if ov < self.overlap_min:
                continue

            close_pairs.append(
                (
                    gdf.loc[idx_left, "region_id"],
                    gdf.loc[idx_right, "region_id"],
                )
            )
        return close_pairs

    def _score_row(self, row: pd.Series) -> float:
        """
        Score a row by performing weighted prioritisation (first severity,
        then delta_T, then area).

        :param row: Dataframe row
        :return: score float for row
        """
        sev = self.sev_rank.get(row.get("severity"), -1)
        dT = row.get("delta_T")
        area = row.get("area")
        dT = float(dT) if pd.notnull(dT) else float("-inf")
        area = float(area) if pd.notnull(area) else 0.0
        return sev * 1e9 + dT * 1e6 + area  # weights for prioritisation
