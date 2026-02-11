"""
--- AI MODEL USAGE ---
Script for coordinating inference with a trained segmentation model.
"""

from datetime import datetime
from pathlib import Path
import logging

import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation
from torchvision.transforms import transforms
from tufseg.scripts.configuration import read_conf

from tpldetect.models.utils import get_device, get_batch_size, iter_batches
from tpldetect.utils.helpers import (
    get_filestem,
    load_npy_lz4_file,
    save_npy_lz4_file,
    iter_active,
    check_pytorch_model_complete,
)
from tpldetect.utils.plotting import plot_inference_overview
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.utils.constants import SkipLevel
from tpldetect.config.logger import log_status, log_runtime, log_warning

logger = logging.getLogger(__name__)

DEVICE = get_device()


class TASegModel:
    """
    TASeg model class
    """

    def __init__(self, model_dir):
        """
        Initialise TASegModel class for model loading

        :param model_dir: Path to model directory containing train_config.json
        """
        self.model_dir = model_dir

        # define model config path
        config_path = Path(model_dir, "train_config.json")
        if not config_path.is_file():
            raise FileNotFoundError(f"No config found at '{config_path}'.")

        # load model config
        self.config = read_conf(config_path)
        if self.config["model"] != "segformer":
            raise ValueError(f"Unknown model type: {self.config['model']}")

        # get model checkpoint path
        try:
            self.ckpt_path = sorted(model_dir.rglob("epoch=*.ckpt"))[0]
        except IndexError:
            raise FileNotFoundError(f"No checkpoint in: '{model_dir}'")

        # get model dir path
        self.model_dir_path = str(self.ckpt_path) + ".dir"
        if not check_pytorch_model_complete(Path(self.model_dir_path)):
            raise FileNotFoundError(f"No model in: '{self.model_dir_path}'")

        # load model
        self.model = self.load_model()

    def load_model(self):
        """
        Load model from checkpoint
        This is required because the SegformerForSemanticSegmentation
        model from the transformers library does not save correctly with
        default PyTorch Lightning checkpointing.

        :return: loaded model
        """
        tic = datetime.now()

        # Check if cuda is available and set map_location accordingly
        map_location = None
        if DEVICE == "cpu":
            map_location = torch.device("cpu")

        # if base model does not exist, load from nvidia (requires internet)
        base_model_dir_path = Path(self.model_dir, "base_segformer")
        if not check_pytorch_model_complete(base_model_dir_path):
            log_warning(
                logger,
                f"No base model found at '{base_model_dir_path}'. "
                f"Loading from nvidia directly...",
            )
            base_model_dir_path = "nvidia/segformer-b2-finetuned-ade-512-512"

        model = SegFormer.load_from_checkpoint(
            str(self.ckpt_path),
            map_location=map_location,
            pretrained_model=base_model_dir_path,
        )
        model.model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_dir_path,
            return_dict=True,
            num_labels=model.num_classes,
            id2label=model.id2label,
            label2id=model.label2id,
            ignore_mismatched_sizes=True,
            semantic_loss_ignore_index=0,
        )
        model.to(DEVICE).eval()
        log_runtime(logger, tic, text=f"Time to load TASeg from '{self.ckpt_path}'")
        return model


class SegFormer(pl.LightningModule):
    """
    Defines the SegFormer binary semantic segmentation model
    """

    def __init__(
        self,
        id2label,
        mean,
        std,
        pretrained_model: Path | str,
    ):
        """
        Initialize SegFormer model

        :param id2label: dictionary mapping class ids to class names
        :param mean: mean to use for normalization
        :param std: std to use for normalisation
        :param pretrained_model: Path to stored base model or nvidia str for
        download
        """
        super().__init__()

        # Initialize important variables
        self.mean = mean
        self.std = std

        self.id2label = id2label
        self.background_label = 0

        self.num_classes = len(id2label.keys())
        self.label2id = {v: k for k, v in self.id2label.items()}

        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model,
            return_dict=True,
            num_labels=self.num_classes,
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
            semantic_loss_ignore_index=0,
        )

    def forward(self, images, masks=None):
        """
        Forward pass for inference

        :param images: batch of images ([batch_size, channels, height, width])
        :param masks: batch of masks (optional)
        :return: prediction outputs
        """
        if masks is not None:
            masks = masks.squeeze(1)
            masks = masks.long()  # convert masks to long format

        outputs = self.model(pixel_values=images, labels=masks)
        return outputs


class TASegRunner:
    def __init__(self, model, ds):
        """
        Initialise TASegRunner class

        :param model: loaded TASeg model
        :param ds: Dataset class instance
        """
        self.model = model
        self.ds = ds
        self.ds.ensure_thermal_stats_exist()  # check required stats exist

        self.src_dir = self.ds.prep_taseg_dir
        self.dst_npy_dir = self.ds.taseg_npy_dir
        self.dst_png_dir = self.ds.taseg_png_dir

        # define relevant parameters for inference
        self.batch_size = get_batch_size(DEVICE)
        self.infer_threshold = self.ds.cfg.models.infer_threshold

        # define relevant model-related functions
        self.tensorise = transforms.Compose([transforms.ToTensor()])
        self.normalise = transforms.Normalize(mean=self.model.mean, std=self.model.std)

    # -------------------------------------------------
    # Main entrypoint
    # -------------------------------------------------
    def run(self):
        """
        Run TASeg model
        """
        if self.ds.skip >= SkipLevel.INFER and self.ds.check_files_in_folder(
            self.dst_npy_dir
        ):
            log_status(logger, "TASeg", "Inference outputs already exist. Continuing.")

        else:
            log_status(
                logger,
                "TASeg",
                f"Inferring with:\n  batch size:\t{self.batch_size}\n  "
                f"threshold:\t{self.infer_threshold}",
            )
            self.ds.images = self.batch_infer(self.ds.images)
            self.ds.save_skip_state()
            logger.info("Inference with TASeg completed.")

        # self.ds.prune(keep=[Keys.OUT_TASEG])
        return self.ds.images

    def batch_infer(self, images: dict):
        """
        Infer on images in batches, filling images[idx][OUT_TASEG] with
        TASeg prediction outputs

        :param images: dict mapping idx -> {PATH: Path, ...}
        :returns: updated images dict -> {PATH: Path, OUT_TASEG: np, ...}
        """
        items = list(iter_active(images))  # [(idx, img_dict), ...]
        if not items:
            return images

        # ensure model in eval mode
        self.model.eval()

        tic = datetime.now()
        with tqdm(total=len(items), desc="TASeg", unit="img") as pbar:
            with torch.inference_mode():
                for batch in iter_batches(items, self.batch_size):
                    pbar.set_description("TASeg inference (inferring)")
                    idxs = [idx for idx, _ in batch]
                    inp_paths = [
                        Path(self.src_dir, i_d[Keys.PATH].stem + ".npy.lz4")
                        for _, i_d in batch
                    ]

                    # build batch (B, C, H, W)
                    batch_inp_raw_list = []
                    batch_inp_list = []
                    for inp_path in inp_paths:
                        inp = load_npy_lz4_file(inp_path)
                        batch_inp_raw_list.append(inp)
                        inp_tens = self.tensorise(inp)  # (C,H,W)
                        inp_norm = self.normalise(inp_tens)
                        batch_inp_list.append(inp_norm)

                    batch_inp = torch.stack(batch_inp_list, dim=0).to(DEVICE)

                    try:
                        # forward pass to get logits (B,1,h,w)
                        batch_logits = self.model(batch_inp).logits
                    except AttributeError:
                        raise Exception("Model not capable of inference!")

                    # resize (B,1,H,W)
                    batch_upsamp_logits = torch.nn.functional.interpolate(
                        batch_logits,
                        size=batch_inp.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    # get probabilities with sigmoid
                    batch_out_prob = batch_upsamp_logits.sigmoid()

                    # threshold -> (B,H,W) uint8
                    batch_out_binary = (batch_out_prob > self.infer_threshold).to(
                        torch.uint8
                    )
                    batch_out_binary = batch_out_binary.squeeze(1).cpu().numpy()

                    pbar.set_description("TASeg inference (saving)")
                    # save results
                    for j, idx in enumerate(idxs):
                        path = images[idx][Keys.PATH]
                        inp = batch_inp_raw_list[j]
                        out = batch_out_binary[j]

                        # mask with dhs
                        out = np.ma.masked_where(self._get_bool_mask(inp), out)

                        # # save to images dict and directory
                        # images[idx][Keys.OUT_TASEG_PATH] = out_path
                        # images[idx][Keys.OUT_TASEG] = out_binary_masked
                        self._save_output(img_path=path, inp=inp, out=out)

                        if not np.any(out):
                            images[idx][Keys.SKIP] = True
                            images[idx][Keys.SKIP_R] = Keys.OUT_TASEG
                            logger.debug(
                                f"Skipping {images[idx][Keys.PATH].stem}: "
                                f"{Keys.OUT_TASEG}"
                            )

                        pbar.update(1)

        log_runtime(logger, tic, f"Time to infer with TASeg on {len(items)} images")
        return images

    def _get_bool_mask(self, inp: np.ndarray) -> np.ndarray:
        """
        Get boolean mask from masked array

        :param inp: 3ch TASeg inputs of shape (masked, masked, full)
        :return: bool mask
        """
        return inp[:, :, 0] == self.ds.thermal_stats.t_nodata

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
        out = out.filled(0) if isinstance(out, np.ma.MaskedArray) else out
        out_greyscale = (out * 255).astype(np.uint8)
        cv2.imwrite(filepath_png, out_greyscale)

        # save as overview png
        plot_inference_overview(
            img_path=img_path,
            inp=inp,
            out=out,
            dst_path=Path(self.dst_png_dir, filename + "_overview.png"),
            colors=["black", "white"],
            labels=["background", "anomaly"],
        )
