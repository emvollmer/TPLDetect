"""
--- PREPROCESSING ---
Building the set dataset for TASeg model use
"""

from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
from affine import Affine
from skimage.transform import resize
from tqdm import tqdm

from tpldetect.config.logger import log_status, log_runtime
from tpldetect.engine import ParallelEngine
from tpldetect.dataset import Dataset
from tpldetect.utils.helpers import iter_active
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.utils.constants import SkipLevel
from tpldetect.preprocess.steps.temperature_calcs import (
    TempExtractor,
    TempStatsComputer,
    TempCorrector,
    TempStats,
)
from tpldetect.preprocess.steps.georeference import Georeferencer
from tpldetect.preprocess.steps.mask import Masker

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

logger = logging.getLogger(__name__)


class TASegInputProcessor:
    """
    High-level orchestrator for preparing TASeg inputs.
    """

    stats: TempStats = None

    def __init__(self, ds: Dataset, engine: ParallelEngine):
        """
        Initialise TASeg dataset
        :param ds: Dataset class instance
        :param engine: parallelisation engine
        """
        self.ds = ds
        self.engine = engine

        # --- define paths
        self.gt_path = self.ds.geotransforms_path
        # self.mask_bool_path = Path(ds.prep_dir, "bool_mask_arrays.npz")
        self.dst_dir = self.ds.prep_taseg_dir

        # --- initialise preprocessors (without running anything)
        self.te = TempExtractor(
            engine=engine, acquisition_var=ds.cfg.acquisition.model_dump(exclude="uav")
        )
        self.tsc = TempStatsComputer(dst_dir=self.dst_dir)
        self.tc = TempCorrector()
        self.gr = Georeferencer(
            engine=self.engine,
            epsg=self.ds.epsg,
            ua_model=self.ds.cfg.acquisition.uav,
            initial_ground_elev=self.ds.init_elevation,
            dtm_data=self.ds.dtm_data,
            build_path=self.ds.cfg.paths.lod1_path,
        )
        self.mk = Masker(engine=self.engine, dhs_shapes=self.ds.dhs_shapes)
        self.taseg = TASegBuilder(
            dst_dir=self.dst_dir,
            dst_image_shape=ds.dst_image_shape,
        )

    # -----------------------------------------------------
    # MAIN ENTRYPOINT
    # -----------------------------------------------------
    def run(self) -> dict:
        """
        Run TASeg image preprocessing

        :return: updated images dict
        """
        if (
            self.ds.skip >= SkipLevel.PREPROCESS
            and self.ds.check_files_in_folder(self.dst_dir)
            and self.ds.thermal_stats_path.is_file()
            and self.gt_path.is_file()
        ):
            log_status(logger, "TASeg", "Inputs already exist. Continuing.")

            thermal_stats = self.ds.load_json_stats(self.ds.thermal_stats_path)
            self.ds.thermal_stats = TempStats(**thermal_stats)
            self._load_geotransforms()

        else:
            self.ds.skip = SkipLevel.PREPROCESS
            log_status(logger, "TASeg", "Processing TASeg inputs...")

            self._step_extract_temp()
            self._step_compute_stats()
            self._step_correct_temp()
            self._step_georef()
            self._step_mask()
            self._step_build_inputs()

        log_status(logger, "TASeg", "Preprocessing completed.")
        return self.ds.images

    # -----------------------------------------------------
    # METHODS (PROCESSING STEPS)
    # -----------------------------------------------------
    def _step_extract_temp(self) -> None:
        """Extract temperature arrays"""
        self.ds.images = self.te.run(self.ds.images)

    def _step_compute_stats(self) -> None:
        """Compute temperature statistics"""
        self.ds.ensure_keys_exist({Keys.TEMP_RAW})
        self.ds.thermal_stats = self.tsc.compute(self.ds.images)
        self.ds.save_json_stats(
            self.ds.thermal_stats_path, self.ds.thermal_stats.__dict__
        )

    def _step_correct_temp(self) -> None:
        """Correct temperature arrays (clipping + vignetting)"""
        self.ds.ensure_keys_exist({Keys.TEMP_RAW})
        self.ds.images = self.tc.run(self.ds.images, self.ds.thermal_stats)
        self.ds.prune(keep=[Keys.TEMP_PROC])

    def _step_georef(self) -> None:
        """Georeference"""
        self.ds.images = self.gr.run(self.ds.images)
        self.ds.save_skip_state()
        self._save_geotransforms()

    def _step_mask(self) -> None:
        """Mask"""
        self.ds.ensure_keys_exist({Keys.TEMP_PROC, Keys.GEOREF})
        self.ds.images = self.mk.run(self.ds.images, self.ds.thermal_stats.t_nodata)
        self.ds.save_skip_state()
        self.ds.prune(keep=[Keys.TEMP_PROC, Keys.TEMP_MASK, Keys.GEOREF])

    def _step_build_inputs(self) -> None:
        """Create model inputs"""
        self.ds.ensure_keys_exist({Keys.TEMP_PROC, Keys.TEMP_MASK})
        self.taseg.run(self.ds.images)
        self.ds.prune(keep=[Keys.GEOREF])

    # -----------------------------------------------------
    # UTILS
    # -----------------------------------------------------
    def _save_geotransforms(self) -> None:
        """
        Save affine transforms in images[idx][Keys.GEOREF]["transform"] to JSON
        """
        self.ds.ensure_keys_exist({Keys.GEOREF})

        transforms = {
            i_d[Keys.PATH].stem: list(i_d[Keys.GEOREF]["transform"].to_gdal())
            for _, i_d in iter_active(self.ds.images)
        }

        with open(self.gt_path, "w", encoding="utf-8") as f:
            json.dump(transforms, f)
        log_status(logger, "STATUS", f"Saved geotransforms to '{self.gt_path}'")

    def _load_geotransforms(self) -> None:
        """
        Load affine transforms into images[idx][Keys.GEOREF]["transform"]
        """
        with open(self.gt_path, "rt", encoding="utf-8") as f:
            transforms = json.load(f)

        for idx, img_dict in iter_active(self.ds.images):
            t = transforms.get(img_dict[Keys.PATH].stem)
            if t is None:
                img_dict.setdefault(Keys.GEOREF, None)
                continue

            img_dict.setdefault(Keys.GEOREF, {})
            img_dict[Keys.GEOREF]["transform"] = Affine.from_gdal(*t)

        log_status(logger, "STATUS", "Loaded geotransforms into images dict.")


class TASegBuilder:
    """
    Supporting class for building the TASeg dataset from previous processing
    """

    def __init__(self, dst_dir: Path, dst_image_shape: float) -> None:
        """
        Initialise class

        :param dst_dir: destination directory for TASeg inputs
        :param dst_image_shape: destination image shape for input resizing
        """
        self.dst_dir = dst_dir
        self.dst_image_shape = dst_image_shape

    def run(self, images: dict):
        """
        Run TASeg image builder to save INP_TASEG (TASeg model inputs).

        :param images: images dict -> {PATH: Path, TEMP_PROC: np, MASK: np}
        """
        from tpldetect.utils.helpers import save_npy_lz4_file

        log_status(logger, "TASeg", "Step 6/6: Build TASeg model inputs")

        tic = datetime.now()

        for idx, img_dict in tqdm(iter_active(images), desc="Build TASeg inputs"):
            m = img_dict[Keys.TEMP_MASK]  # masked temp array
            f = img_dict[Keys.TEMP_PROC]  # full unmasked temp array
            arr = np.dstack([m, m, f]).astype(np.float32)

            if not arr.shape[:2] == self.dst_image_shape:
                arr = resize(
                    arr,
                    self.dst_image_shape,
                    order=0,
                    anti_aliasing=False,
                    preserve_range=True,
                ).astype(np.float32)

            # save to numpy file
            arr_path = Path(self.dst_dir, f"{img_dict[Keys.PATH].stem}.npy.lz4")
            save_npy_lz4_file(arr, arr_path)

        log_runtime(logger, tic, text=f"Time to create '{Keys.INP_TASEG}'")
