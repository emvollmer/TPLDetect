"""
--- PREPROCESSING ---
Building the set dataset for TUFSeg model use

Prepare data to work with SELECTED BEST MODEL
Channel:    3
Filter:     general enhancement (GE) = retinex_unsharp
Only TIR:   TRUE
Image size: 640x512
Seed no:    1000

REASONS FOR SELECTION:
3+GE+TRUE:  Best results in avg over all seeds and image sizes
640x512:    Best results on avg over all seeds for 3+GE+TRUE
1000:       Best result in comparing scores to avgs over seeds &
            Best result in comparison to avg over all experiments
"""

from datetime import datetime
import logging
import os

import cv2
import numpy as np
from pathlib import Path
from skimage.transform import resize
from tqdm import tqdm

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tpldetect.engine import ParallelEngine, get_context
from tpldetect.dataset import Dataset
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.utils.constants import SkipLevel
from tpldetect.utils.helpers import save_npy_lz4_file, iter_active
from tpldetect.config.logger import log_status, log_runtime

logger = logging.getLogger(__name__)


class TUFSegInputProcessor:
    """
    High-level orchestrator for preparing TUFSeg inputs.
    """

    def __init__(self, ds: Dataset, engine: ParallelEngine, img_processor):
        """
        Initialise TUFSeg dataset
        :param ds: Dataset class instance
        :param engine: parallelisation engine
        :param img_processor: TUFSeg image processor
        """
        self.ds = ds
        self.engine = engine
        self.img_processor = img_processor
        self.dst_image_shape = ds.dst_image_shape
        self.dst_dir = ds.prep_tufseg_dir

    # -------------------------------------------------
    # Main entrypoint
    # -------------------------------------------------
    def run(self) -> dict:
        """
        Run TUFSeg image preprocessing

        :return: updated images dict
        """
        self.ds.ensure_keys_exist(keys={Keys.PATH})

        if self.ds.skip >= SkipLevel.PREPROCESS and self.ds.check_files_in_folder(
            self.dst_dir
        ):
            log_status(logger, "TUFSeg", "Inputs already exist. Continuing.")

        else:
            log_status(logger, "TUFSeg", "Processing TUFSeg inputs...")
            self._build_inputs()

        log_status(logger, "TUFSeg", "Preprocessing completed.")
        return self.ds.images

    # -------------------------------------------------
    # Parallel entrypoint
    # -------------------------------------------------
    def _build_inputs(self):
        """
        Parallel saving of INP_TUFSEG (TUFSeg model inputs)
        """
        log_status(logger, "TUFSeg", "Build TUFSeg model inputs")
        tic = datetime.now()

        images = self.ds.images
        items = list(iter_active(images))  # (idx, img_dict) of non-skipped imgs
        context = {"tufseg_builder": self}

        pbar = tqdm(
            self.engine.run(items, worker_tufseg, context=context),
            total=len(items),
            desc="Build TUFSeg inputs",
        )

        for idx, arr in pbar:
            # save to numpy file
            arr_path = Path(self.dst_dir, f"{images[idx][Keys.PATH].stem}.npy.lz4")
            save_npy_lz4_file(arr, arr_path)

        log_runtime(logger, tic, f"Time to build {len(images)} TUFSeg inputs")

    # -------------------------------------------------
    # Single-image logic
    # -------------------------------------------------
    def build_inp(self, img_dict: dict) -> np.ndarray:
        """
        Build TUFSeg model inputs.

        :param img_dict: specific subdict for current image from images dict
        :return: TUFSeg input of current image
        """
        tir_path = img_dict[Keys.PATH]

        tir_3ch = cv2.imread(str(tir_path))  # 3dim/3ch array
        tir = tir_3ch[:, :, 0]  # convert to 2dim array

        if tir.shape == self.dst_image_shape:
            tir = tir.astype(np.uint8)
        else:
            tir = np.clip(
                resize(
                    tir,
                    self.dst_image_shape,
                    order=0,
                    anti_aliasing=False,
                    preserve_range=True,
                ),
                0,
                255,
            ).astype(np.uint8)

        # stack to 4 ch to emulate RGBT (model set to "only_t" -> only 4th used)
        tir_4ch = np.dstack([tir, tir, tir, tir])

        inp = self.img_processor.proc_method(tir_4ch)
        return inp


# -------------------------------------------------
# Worker function for multiprocessing
# -------------------------------------------------
def worker_tufseg(item: tuple[int, dict]) -> tuple:
    """
    Worker for TUFSeg image build parallelisation

    :param item consisting (idx, img_dict)
    where img_dict -> {PATH: Path}
    """
    ctx = get_context()
    builder: TUFSegInputProcessor = ctx["tufseg_builder"]

    idx, img_dict = item
    arr = builder.build_inp(img_dict=img_dict)
    return idx, arr
