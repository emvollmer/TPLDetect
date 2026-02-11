"""
--- POSTPROCESSING ---
Orchestrating image postprocessing and result storage
"""

import logging
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from tpldetect.config.logger import log_status, log_runtime, color
from tpldetect.engine import get_context
from tpldetect.postprocess.steps.categorisation import Categorisor
from tpldetect.postprocess.steps.extract_regions import RegionExtractor
from tpldetect.postprocess.steps.filter_size import SizeFilter
from tpldetect.postprocess.steps.filter_temperature import TemperatureFilter
from tpldetect.postprocess.steps.localise import Locator
from tpldetect.postprocess.steps.map_creation import MapCreator
from tpldetect.postprocess.steps.merge_duplicates import DuplicateMerger
from tpldetect.postprocess.utils import ThresholdCalculator
from tpldetect.postprocess.utils import RegionDictKeys as RKeys
from tpldetect.utils.helpers import iter_active, load_npy_lz4_file
from tpldetect.utils.constants import ImageDictKeys as Keys, SkipLevel
from tpldetect.utils.plotting import get_cmap_image

logger = logging.getLogger(__name__)


class PostProcessor:
    """
    Postprocessor class for combining TASeg (Thermal Anomaly Segmentation)
    and TUFSeg (Thermal Urban Feature Segmentation) outputs
    """

    def __init__(self, engine, ds, tufseg_cfg: dict):
        """
        Initialise post-processing class

        :param ds: Dataset class instance
        :param tufseg_cfg: Thermal Urban Feature Segmentation model config
        """
        self.engine = engine
        self.ds = ds
        self.image_shape = ds.dst_image_shape
        self.tuf_classes = dict(enumerate(tufseg_cfg["data"]["masks"]["labels"]))

        # directories
        self.inp_dir = ds.prep_taseg_dir  # content array is TASeg input
        self.taseg_out_dir = ds.taseg_npy_dir
        self.tufseg_out_dir = ds.tufseg_npy_dir

        self.all_df_path = Path(self.ds.post_dir, "all_regions.pickle")
        self.candidates_df_path = Path(self.ds.results_dir, "candidates.pickle")
        self.candidates_dup_df_path = Path(self.ds.results_dir, "candidates_dup.pickle")

        # check all files exist
        if not self.ds.check_files_in_folder(self.taseg_out_dir):
            raise FileNotFoundError(f"Missing files in {self.taseg_out_dir}!")

        if not self.ds.check_files_in_folder(self.tufseg_out_dir):
            raise FileNotFoundError(f"Missing files in {self.tufseg_out_dir}!")

        if not self.ds.geotransforms_path.is_file():
            raise FileNotFoundError(f"Missing {self.ds.geotransforms_path}!")

        self.ds.ensure_keys_exist({Keys.GEOREF})

        # --- create required helpers
        self.tc = ThresholdCalculator(ds.height)
        self.cmap_image = partial(
            get_cmap_image,
            norm_min=ds.thermal_stats.t_nodata,
            norm_max=ds.thermal_stats.t_max_rel,
        )

        # --- initialise postprocessors (without running anything)
        self.re = RegionExtractor(
            t_calc=self.tc, img_shape=self.image_shape, tuf_classes=self.tuf_classes
        )
        self.sf = SizeFilter(
            t_calc=self.tc,
        )
        self.tf = TemperatureFilter(
            cmap_image=self.cmap_image, dst_dir=self.ds.patches_thermal_dir
        )
        self.cat = Categorisor(
            tuf_classes=self.tuf_classes,
            tuf_colours=tufseg_cfg["data"]["masks"]["custom_colors"],
            cmap_image=self.cmap_image,
            dst_patch_dir=self.ds.patches_overlap_dir,
            dst_bbox_dir=self.ds.plots_dir,
        )
        self.loc = Locator(epsg=self.ds.epsg)

        self.dm = DuplicateMerger(epsg=self.ds.epsg)
        self.mc = MapCreator(
            plots_bbox_dir=self.ds.plots_dir,
            plots_patch_dir=self.ds.patches_thermal_dir,
            dst_dir=self.ds.results_dir,
            epsg=self.ds.epsg,
            dhs_shapes=self.ds.dhs_shapes,
        )

        # other important attributes
        self.region_keys_to_keep = [
            "image_name",
            RKeys.KEEP,
            RKeys.DROP_R,
            "area",
            "centroid",
            "bbox",
            "bbox_patch",
            "mean_T_hotspot",
            "mean_T_hotspot_full",
            "mean_T_ring",
            "delta_T",
            "delta_T_50",
            "delta_T_100",
            "utm_centroid",
            "gps_centroid",
            "utm_polygon",
            "severity",
            "major_category",
            "major_overlap",
            "final_category",
            "leak_candidate",
        ]

    def run(self):
        """
        Run postprocessing.
        """
        if (
            self.ds.skip >= SkipLevel.INFER
            and self.all_df_path.is_file()
            and self.candidates_df_path.is_file()
            and self.candidates_dup_df_path.is_file()
        ):
            log_status(logger, "Postprocessing", "Results exists. Mapping.")
            all_df = pd.read_pickle(self.all_df_path)
            candidates_df_dup = pd.read_pickle(self.candidates_dup_df_path)

        else:
            log_status(logger, "Postprocessing", "Postprocessing results.")
            all_df, candidates_df_dup = self.postprocess_images()
            self.mc.run(df=candidates_df_dup)

        log_status(logger, "Postprocessing", "Postprocessing completed")
        self.log_summary(all_df, candidates_df_dup)

    # -------------------------------------------------
    # Parallel entrypoint
    # -------------------------------------------------
    def postprocess_images(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Parallel image postprocessing to create region dataframes.

        :return: Dataframe of unique candidates the fulfill feature criteria
        """
        log_status(logger, "Postprocessing", "Postprocess images...")
        tic = datetime.now()

        items = list(iter_active(self.ds.images))  # (idx, img_dict)
        context = {"postproc": self}

        pbar = tqdm(
            self.engine.run(items, worker_postproc, context=context),
            total=len(items),
            desc="Postprocessing",
        )
        all_regions = {}
        for idx, region_dict in pbar:
            all_regions[idx] = region_dict

        log_runtime(logger, tic, f"Time to postprocess {len(items)} images")

        # --- all regions
        all_df = self.build_df(all_regions)
        save_df(df=all_df, pickle_path=self.all_df_path)

        # --- candidates (incl thermal urban features)
        candidates_df = all_df[all_df.final_category.notnull()].reset_index(drop=True)
        save_df(df=candidates_df, pickle_path=self.candidates_df_path)

        # --- candidates with duplicates merged
        candidates_df_dup = self.dm.run(candidates_df)
        save_df(df=candidates_df_dup, pickle_path=self.candidates_dup_df_path)

        log_status(logger, "Postprocessing", "Saved results to excel files.")
        return all_df, candidates_df_dup

    # -------------------------------------------------
    # Single-image logic
    # -------------------------------------------------
    def postprocess_image(self, img_dict: dict) -> dict:
        """
        Postprocess an individual image.

        :param img_dict: specific subdict for current image from images dict.
        :return: dict for all regions in the image.
        """
        img_name = img_dict[Keys.PATH].stem
        transform = img_dict[Keys.GEOREF]["transform"]
        logger.debug(f"Image {img_name}...")

        # load image data
        image_path = Path(self.inp_dir, img_name + ".npy.lz4")
        image = load_npy_lz4_file(image_path)

        # load TASeg and TUFSeg segmentation masks
        taseg_out_path = Path(self.taseg_out_dir, img_name + ".npy.lz4")
        taseg_out = load_npy_lz4_file(taseg_out_path)
        tufseg_out_path = Path(self.tufseg_out_dir, img_name + ".npy.lz4")
        tufseg_out = load_npy_lz4_file(tufseg_out_path)

        # get anomaly regions
        taseg_regions = self.re.extract(
            img_name=img_name, taseg=taseg_out, tufseg=tufseg_out
        )

        # filter
        taseg_regions = self.sf.run(regions=taseg_regions)
        taseg_regions = self.tf.run(regions=taseg_regions, inp=image)

        taseg_regions = self.loc.run(regions=taseg_regions, transform=transform)
        taseg_regions = self.cat.run(regions=taseg_regions, inp=image)

        # prune regions dict
        taseg_regions = self.prune_region_keys(taseg_regions)
        return taseg_regions

    # -------------------------------------------------
    # Helper methods
    # -------------------------------------------------
    def prune_region_keys(self, regions: dict[int, dict]):
        """
        Prune all keys from region dict except those defined to be kept, where
        regions is a nested dict, i.e. {1: {r_dict}, 2: {r_dict}, ...}

        :param regions: Nested dict of regions in an image
        :return: updated region dict
        """
        return {
            reg_idx: {
                k: v for k, v in attr_dict.items() if k in self.region_keys_to_keep
            }
            for reg_idx, attr_dict in regions.items()
        }

    def build_df(self, all_regions: dict[int, dict]) -> pd.DataFrame:
        """
        Build a dataframe from all image region dicts, where all_regions is a
        nested dict of image indices and their region labels, i.e.
        {0: {1: {attr_dict}, 2: {attr_dict}, ...}, 1: ...}

        :param all_regions: Nested dict of all image regions
        :return: dataframe
        """
        # flatten nested structure
        flattened_data = [
            {**region_data, "image_region_idx": reg_idx}
            for img_idx, regions in all_regions.items()
            for reg_idx, region_data in regions.items()
        ]

        # use the columns argument to ensure order and presence of all keys
        starter_cols = ["image_name", "image_region_idx"]
        ordered_cols = starter_cols + [
            k for k in self.region_keys_to_keep if k != "image_name"
        ]
        df = pd.DataFrame(flattened_data, columns=ordered_cols)
        df = df.sort_values(by=starter_cols).reset_index(drop=True)

        # insert a global region ID
        df.insert(0, "region_id", np.arange(len(df)))
        return df

    def log_summary(self, all_df: pd.DataFrame, candidates_df: pd.DataFrame) -> None:
        """
        Log summary of postprocessing.

        :param all_df: Dataframe of all regions
        :param candidates_df: Dataframe of candidate regions
        """
        no_size = all_df["drop_reason"].str.contains("size", na=False).sum()
        no_temp = all_df["drop_reason"].str.contains("temper", na=False).sum()
        no_cat = all_df["drop_reason"].str.contains("categor", na=False).sum()
        no_none = all_df["drop_reason"].isna().sum()
        no_unique = candidates_df["drop_reason"].isna().sum()

        logger.info(
            color(
                f"\n-------\nSET {self.ds.set_name} SUMMARY\n-------\n"
                f"# images:\t{self.ds.image_count}\n"
                f"# regions:\t{len(all_df.index)}\n"
                f"# regions removed - size:\t\t{no_size}\n"
                f"# regions removed - temperature:\t{no_temp}\n"
                f"# regions removed - classification:\t{no_cat}\n"
                f"# leak candidates:\t\t{no_none}\n"
                f"# unique leak candidates:\t{no_unique}\n",
                c="g",
            )
        )


def save_df(df: pd.DataFrame, pickle_path: Path) -> None:
    """
    Save dataframe to pickle and Excel files.

    :param df: Dataframe to save.
    :param pickle_path: Path to pickle file.
    """
    xlsx_path = pickle_path.with_suffix(".xlsx")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    df.to_pickle(pickle_path)


# -------------------------------------------------
# Worker function for multiprocessing
# -------------------------------------------------
def worker_postproc(item: tuple[int, dict]) -> tuple:
    """
    Worker for postprocessing parallelisation.

    :param item: tuple consisting (idx, img_dict) where img_dict -> {PATH: Path}
    :return image index and region dict
    """
    ctx = get_context()
    postprocessor: PostProcessor = ctx["postproc"]

    idx, img_dict = item
    region_dict = postprocessor.postprocess_image(img_dict=img_dict)
    return idx, region_dict
