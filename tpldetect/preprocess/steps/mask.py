"""
--- PREPROCESSING STEP FOR TASeg ---
Mask temperature arrays
"""

from datetime import datetime
import logging

import numpy as np
from rasterio.io import MemoryFile
from rasterio.mask import mask as rasterio_mask
from tqdm import tqdm

from tpldetect.engine import get_context
from tpldetect.utils.helpers import iter_active
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.config.logger import log_status, log_runtime, log_warning

logger = logging.getLogger(__name__)


class Masker:
    """Masking"""

    def __init__(self, engine, dhs_shapes):
        """
        Initialise class

        :param engine: Engine for parallelisation
        :param dhs_shapes: shapes of DHS
        """
        self.engine = engine
        self.nodata = None

        if dhs_shapes is None:
            raise ValueError("DHS were not properly loaded!")

        self.dhs_shapes = dhs_shapes

    # -------------------------------------------------
    # Parallel entrypoint
    # -------------------------------------------------
    def run(self, images: dict, nodata: float) -> dict:
        """
        Parallel filling of images[idx][TEMP_MASK] with masked temperature array

        :param images: dict mapping idx -> {PATH: Path, TEMP_PROC: np, ...}
        :param nodata: nodata value for masked pixels
        :returns: updated images dict -> {PATH: Path, TEMP_MASK: np, ...}
        """
        log_status(logger, "TASeg", "Step 5/6: Mask temperature arrays")
        tic = datetime.now()

        self.nodata = nodata
        items = list(iter_active(images))  # (idx, img_dict)
        context = {"masking": self}

        pbar = tqdm(
            self.engine.run(items, worker_masker, context=context),
            total=len(items),
            desc="Masking with DHS",
        )

        for idx, img_mask in pbar:
            images[idx][Keys.TEMP_MASK] = img_mask
            if img_mask is None:
                images[idx][Keys.SKIP] = True
                images[idx][Keys.SKIP_R] = Keys.TEMP_MASK
                logger.debug(
                    f"Skipping {images[idx][Keys.PATH].stem}: {Keys.TEMP_MASK}"
                )

        log_runtime(logger, tic, f"Time to mask {len(images)} temp arrays")
        return images

    # -------------------------------------------------
    # Single-image logic
    # -------------------------------------------------
    def mask_img(self, img_dict: dict) -> np.ndarray | None:
        """
        Coordinate masking of a given image

        :param img_dict: specific subdict for current image from images dict
        :return: masked array of current image
        """
        img_path = img_dict[Keys.PATH]
        T_array = img_dict[Keys.TEMP_PROC][np.newaxis, :, :]
        georef_meta = img_dict[Keys.GEOREF]

        # --- Mask the raster in memory
        with MemoryFile() as mem_file:
            with mem_file.open(**georef_meta) as dataset:
                dataset.write(T_array)

                try:
                    mask_image, mask_transform = rasterio_mask(
                        dataset,
                        self.dhs_shapes,
                        all_touched=True,
                        crop=False,  # this prevents changes in image shape
                        nodata=self.nodata,
                    )

                except ValueError:
                    logger.warning(
                        f"Image '{img_path.stem}' and DHS do not overlap. Skipping."
                    )
                    return None  # , None

        if mask_transform != georef_meta["transform"]:
            log_warning(
                logger,
                f"Geotransform of '{img_path.stem}' was unaccountably "
                f"shifted during masking! Skipping.",
            )
            return None  # , None

        mask_image = mask_image[0]
        # bool_mask = (mask_image == self.nodata)

        return mask_image  # , bool_mask


# -------------------------------------------------
# Worker function for multiprocessing
# -------------------------------------------------
def worker_masker(item: tuple[int, dict]) -> tuple:
    """
    Worker for masking parallelisation

    :param item consisting (idx, img_dict)
    where img_dict -> {PATH: Path, TEMP_PROC: np.ndarray, TEMP_MASK: np, ...}
    """
    ctx = get_context()
    masker: Masker = ctx["masking"]

    idx, img_dict = item
    mask = masker.mask_img(img_dict=img_dict)
    return idx, mask  # , bool_mask
