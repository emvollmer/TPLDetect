"""
--- POSTPROCESSING STEP ---
Categorisation with TUFSeg outputs
"""

import logging
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

from tpldetect.config.logger import log_warning
from tpldetect.postprocess.utils import RegionDictKeys as RKeys
from tpldetect.postprocess.utils import iter_active_regions

logger = logging.getLogger(__name__)


class Categorisor:
    """
    Categorisor class.
    """

    def __init__(
        self,
        tuf_classes: dict,
        tuf_colours: list,
        cmap_image: Callable,
        dst_patch_dir: Path,
        dst_bbox_dir: Path,
    ):
        """
        Initialise class.

        :param tuf_classes: Dict of TUF classes.
        :param tuf_colours: List of colours for plotting TUF classes.
        :param cmap_image: Function for getting a cmap image.
        :param dst_patch_dir: Path to destination patch directory.
        :param dst_bbox_dir: Path to destination bbox directory.
        """
        self.dst_patch_dir = dst_patch_dir
        self.dst_bbox_dir = dst_bbox_dir
        self.cmap_image = cmap_image
        self.tuf_classes = tuf_classes
        self.tuf_colours = tuf_colours

        self.anomaly_labels = [
            v for k, v in tuf_classes.items() if v in ["background", "miscellaneous"]
        ]
        self.t_overlap = 0.6

    def run(self, regions: dict[int, dict], inp: np.ndarray) -> dict[int, dict]:
        """
        Categorise regions based on the Thermal Urban Feature Segmentation.

        :param regions: Dict of image regions
        :param inp: Input image
        :return: updated regions dict
        """
        logger.debug("Running categorisation...")

        for r_idx, r_dict in iter_active_regions(regions):
            cat_major, cat_final, overlap = self._get_region_category(r_dict)
            r_dict["major_category"] = cat_major
            r_dict["major_overlap"] = overlap * 100
            r_dict["final_category"] = cat_final
            r_dict["leak_candidate"] = True

            if cat_final not in self.anomaly_labels:
                r_dict["leak_candidate"] = False
                r_dict[RKeys.KEEP] = False
                r_dict[RKeys.DROP_R] = f"categorisation ({cat_final})"
                logger.debug(f"\tregion {r_idx} removed (categorisation)!")

            self._plot_patch(r_idx, r_dict)
            self._plot_bbox_on_image(r_idx, r_dict, inp[:, :, 0])

        return regions

    def _get_region_category(self, r_dict: dict) -> tuple[str, str, float]:
        """
        Get region category.

        :param r_dict: Dict of region attributes.
        :return: Str of major_category, str of final_category, float of overlap
        """
        patch_region = r_dict["patch_region_mask"]
        patch_tufseg = r_dict["patch_tufseg"]

        # extract values from tufseg where the mask is True
        features_in_region = patch_tufseg[patch_region]

        # count category occurrences and identify the most frequent
        counts = np.bincount(features_in_region)
        major_category = np.argmax(counts)
        overlap = round(counts[major_category] / features_in_region.size, 4)
        major_category_class = self.tuf_classes[major_category]

        # check overlap percentage with major category
        if overlap >= self.t_overlap:
            return major_category_class, major_category_class, overlap
        else:
            # fallback to background
            log_warning(
                logger,
                f"No majority TUF category found for anomaly! Largest "
                f"category is '{self.tuf_classes[major_category]}' with "
                f"{overlap}, which is below the threshold {self.t_overlap}.",
            )
            return major_category_class, self.tuf_classes[0], overlap

    def _plot_patch(self, r_idx: int, r_dict: dict) -> None:
        """
        Plot image patch.

        :param r_idx: Region index
        :param r_dict: Region dictionary
        """
        plot_name = r_dict["image_name"] + "_" + str(r_idx) + ".png"
        plot_path = Path(self.dst_patch_dir, plot_name)

        patch_ta_mask = r_dict["patch_region_mask"]
        patch_tuf = r_dict["patch_tufseg"]

        # turn bool region_mask and tuf array into plottable images
        colormap = ListedColormap(self.tuf_colours)  # noqa: E501,F821
        tuf_img = (colormap(patch_tuf)[:, :, :3] * 255).astype(np.uint8)
        ta_img = np.where(patch_ta_mask[..., None], 255, 0).astype(np.uint8)

        alpha = 0.4
        img_patch = (alpha * ta_img + (1 - alpha) * tuf_img).astype(np.uint8)

        # plot
        fig, ax = plt.subplots(1, 1)
        ax.imshow(img_patch)

        legend_patches = [
            mpatches.Patch(color=colormap(i), label=self.tuf_classes[i])
            for i in range(len(self.tuf_classes))
        ]
        ax.legend(
            handles=legend_patches, loc="upper left", bbox_to_anchor=(1, 1), fontsize=14
        )

        title = (
            rf"$\mathrm{{class}}_{{maj}}: {r_dict['major_category']} "
            rf"\quad \mathrm{{ with }} \quad {r_dict['major_overlap']:.1f}\%, "
            rf"\quad \mathrm{{class}}_{{final}}: {r_dict['final_category']}$"
        )
        ax.set_title(title)
        fig.tight_layout(pad=0.1)
        fig.savefig(plot_path, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

    def _plot_bbox_on_image(
        self, r_idx: int, r_dict: dict, t_arr_m: np.ndarray
    ) -> None:
        """
        Plot bbox on image.

        :param r_idx: Region index
        :param r_dict: Region dictionary
        :param t_arr_m: Temperature array masked
        """
        plot_name = r_dict["image_name"] + "_" + str(r_idx) + ".png"
        plot_path = Path(self.dst_bbox_dir, plot_name)

        image, norm, cmap = self.cmap_image(t_arr_m, return_mappable=True)

        r0, c0, r1, c1 = r_dict["bbox_patch"]
        width = c1 - c0
        height = r1 - r0

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(image)
        ax.add_patch(
            mpatches.Rectangle(
                (c0, r0),
                width,
                height,
                edgecolor="cyan",
                linewidth=3,
                facecolor="none",
            )
        )
        ax.axis("off")

        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Temperature (°C)", fontsize=16)
        cbar.ax.tick_params(labelsize=14)

        fig.savefig(plot_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
