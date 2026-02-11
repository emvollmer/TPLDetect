"""
--- AI MODEL USAGE ---
Infer with trained TUFSeg (UNet) model
"""

import logging
import os
from datetime import datetime
from pathlib import Path

import cv2
from matplotlib.colors import ListedColormap
import numpy as np
from tqdm import tqdm
from tufseg.scripts.segm_models._utils import Base
from tufseg.scripts.configuration import read_conf

from tpldetect.config.logger import log_status, log_runtime
from tpldetect.models.utils import get_batch_size, iter_batches
from tpldetect.utils.helpers import (
    get_filestem,
    save_npy_lz4_file,
    iter_active,
    load_npy_lz4_file,
)
from tpldetect.utils.plotting import plot_inference_overview
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.utils.constants import SkipLevel

import keras
from keras.models import load_model
import tensorflow_addons as tfa  # noqa: F401    # required for config call

os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm  # noqa: F401   # required for config loading

logger = logging.getLogger(__name__)
config: dict


class TUFSegModel(Base):
    """
    TUFSeg model class
    """

    def __init__(self, model_dir):
        """
        Initialise TUFSegModel class for model loading

        :param model_dir: Path to model directory containing run_config.json
        :raises FileNotFoundError: If model config or model itself are missing
        :raises AssertionError: If model directory doesn't exist
        """
        # define model config path
        config_path = Path(model_dir, "run_config.json")
        if not config_path.is_file():
            raise FileNotFoundError(f"No config found at '{config_path}'.")

        # load model config
        self.config = read_conf(config_path)
        if self.config["model"]["type"] != "UNet":
            raise ValueError(f"Unknown model: {self.config['model']['type']}")

        super().__init__(self.config)

        # get model hdf5 path
        try:
            self.model_path = list(Path(model_dir).glob("**/*.hdf5"))[0]
        except IndexError:
            raise FileNotFoundError(f"No '.hdf5' model found in '{model_dir}'.")

        # load model
        self.model = self.load_model()
        self.confirm_model_expected_input()

        # amend "labels" in model config to include background
        labels = self.config["data"]["masks"]["labels"]
        if labels[:1] != ["building"]:
            raise ValueError(
                f"Error in TUFSeg config! Labels '{labels}' not as expected."
            )
        if labels[:1] != ["background"]:
            labels.insert(0, "background")

    def load_model(self):
        """
        Load model from provided path with user defined metrics

        :return: loaded model
        """
        # define evaluation metrics used in training from config
        METRICS_DICT = {
            eval(v).__name__: eval(v)
            for v in self.config["eval"]["SM_METRICS"].values()
        }
        METRICS_DICT[self.config["train"]["loss"]["name"]] = eval(
            self.config["train"]["loss"]["function"]
        )

        # load model (sm Library needs to be imported already)
        tic = datetime.now()

        with keras.utils.custom_object_scope(METRICS_DICT):
            model = load_model(self.model_path)

        log_runtime(logger, tic, text=f"Time to load TUFSeg from '{self.model_path}'")
        return model

    def confirm_model_expected_input(self):
        """
        Check what the model expects the shape of the input data to be
        and compare to value in defined in configuration file.

        :raises ValueError: If expected input shape deviates from config;
                            if input doesn't have 3 or 4 channels
        """
        _, size_h, size_w, channels = self.model.layers[0].input_shape[0]

        if size_h != self.SIZE_H or size_w != self.SIZE_W or channels != self.CHANNELS:
            raise ValueError(
                f"Model expects input images of shape ({size_h}, {size_w},"
                f" {channels}), but configuration defines shape "
                f"({self.SIZE_H}, {self.SIZE_W}, {self.CHANNELS}). Mismatch!"
            )

        if channels not in {3, 4}:
            raise ValueError(
                f"Model expects input to have {channels} channels, "
                f"but that isn't in the list of viable options [3, 4]."
            )


class TUFSegRunner:
    def __init__(self, model, model_cfg, ds):
        """
        Initialise TUFSegRunner class

        :param model: loaded TUFSeg model
        :param model_cfg: config of loaded TUFSeg model
        :param ds: Dataset class instance
        """
        self.model = model
        self.ds = ds

        self.src_dir = self.ds.prep_tufseg_dir
        self.dst_npy_dir = self.ds.tufseg_npy_dir
        self.dst_png_dir = self.ds.tufseg_png_dir

        # define relevant parameters for inference
        self.batch_size = get_batch_size()
        self.infer_threshold = self.ds.cfg.models.infer_threshold

        # define plotting related parameters
        self.plot_colors = model_cfg["data"]["masks"]["custom_colors"]
        self.plot_labels = model_cfg["data"]["masks"]["labels"]

    # -------------------------------------------------
    # Main entrypoint
    # -------------------------------------------------
    def run(self):
        """
        Run TUFSeg model usage
        """
        if self.ds.skip >= SkipLevel.INFER and self.ds.check_files_in_folder(
            self.dst_npy_dir
        ):
            log_status(logger, "TUFSeg", "Inference outputs already exist. Continuing.")

        else:
            log_status(
                logger,
                "TUFSeg",
                f"Inferring with:\n  batch size:\t{self.batch_size}\n  "
                f"threshold:\t{self.infer_threshold}",
            )
            self.ds.images = self.batch_infer(self.ds.images)
            logger.info("Inference with TUFSeg completed.")

        return self.ds.images

    def run_inference(self, inp):
        """
        Infer on image provided by user

        :param inp: numpy array of processed image to be inferred on by model
        :return predicted output (3 channel)
        """
        # predict on processed image -> shape: (1, SIZE_H, SIZE_W, NUM_CLASSES)
        prediction = self.model.predict(np.expand_dims(inp, axis=0), verbose=1)
        # class predictions are the max across NUM_CLASSES channels
        class_predictions = np.argmax(prediction, axis=-1)  # (1, H, W)
        class_predictions = np.squeeze(class_predictions)  # -> (H, W)
        return class_predictions

    def batch_infer(self, images: dict):
        """
        Infer on images in batches, filling images[idx][OUT_TUFSEG] with
        TUFSeg prediction outputs (argmax segmentations)

        :param images: dict mapping idx -> {PATH: Path, IN_TUFSEG: np, ...}
        :returns: updated images dict -> {PATH: Path, OUT_TUFSEG: np, ...}
        """
        items = list(iter_active(images))  # [(idx, img_dict), ...]
        if not items:
            return images

        tic = datetime.now()

        with tqdm(total=len(items), desc="TUFSeg", unit="img") as pbar:
            for batch in iter_batches(items, self.batch_size):
                pbar.set_description("TUFSeg inference (inferring)")
                idxs = [idx for idx, _ in batch]
                inp_paths = [
                    Path(self.src_dir, i_d[Keys.PATH].stem + ".npy.lz4")
                    for _, i_d in batch
                ]

                # build batch (B, H, W, C) from (H, W, C) TUFSeg inp
                batch_inp_list = [load_npy_lz4_file(p) for p in inp_paths]
                batch_inp = np.array(batch_inp_list)

                # forward pass to get predictions (v=0 prevents tf pbar)
                batch_outs = self.model.predict(batch_inp, verbose=0)

                # calculate the winning class per pixel and its confidence
                batch_out_classes = np.argmax(batch_outs, axis=-1)  # -> (B,H,W)
                batch_out_max_probs = np.max(batch_outs, axis=-1)

                # threshold -> force low-confidence pixels to the background
                batch_out_classes = np.where(
                    batch_out_max_probs >= self.infer_threshold, batch_out_classes, 0
                )

                pbar.set_description("TUFSeg inference (saving)")
                # save results
                for j, idx in enumerate(idxs):
                    path = images[idx][Keys.PATH]
                    inp = batch_inp_list[j]
                    out = batch_out_classes[j].astype(np.uint8)

                    # # save to images dict and directory
                    # images[idx][Keys.OUT_TUFSEG] = out
                    self._save_output(img_path=path, inp=inp, out=out)

                    pbar.update(1)

        log_runtime(logger, tic, f"Time to infer with TUFSeg on {len(items)} images")
        return images

    def _save_output(self, img_path: Path, inp: np.ndarray, out: np.ndarray) -> None:
        """
        Save inference output to files (as png to preview and pickled numpy)

        :param img_path: Path to raw image
        :param inp: Array used as input for model inference
        :param out: Array received as output from model inference
        """
        filename = get_filestem(img_path)

        # save as pickled numpy
        filepath_npy = Path(self.dst_npy_dir, filename + ".npy.lz4")
        save_npy_lz4_file(out, filepath_npy)

        # save as png
        filepath_png = str(Path(self.dst_png_dir, filename + ".png"))
        colormap = ListedColormap(self.plot_colors)  # noqa: E501,F821
        out_rgb = (colormap(out)[:, :, :3] * 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filepath_png, out_bgr)

        # save as overview png
        plot_inference_overview(
            img_path=img_path,
            inp=inp,
            out=out,
            dst_path=Path(self.dst_png_dir, filename + "_overview.png"),
            colors=self.plot_colors,
            labels=self.plot_labels,
        )
