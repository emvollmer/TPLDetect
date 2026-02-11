"""
--- UTILS ---
Plotting helpers
"""

import logging
import math
from pathlib import Path

import numpy as np
import scipy.stats

logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)  # prevent logging
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib import colormaps  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402

logger = logging.getLogger(__name__)


def plot_pdf(
    dst_dir,
    bins,
    prob_hist,
    mean,
    std,
    T_min_abs,
    T_max_abs,
    T_min_rel,
    T_max_rel,
) -> None:
    """
    Save the probability histogram and probability density function
    """
    x = np.linspace(
        math.floor(T_min_abs),
        math.ceil(T_max_abs),
        math.ceil(T_max_abs) - math.floor(T_min_abs),  # number of bins
    )
    try:
        pdf = scipy.stats.norm.pdf(x, mean, std)
        plt.plot(x, pdf, "k")
    except RuntimeWarning:
        logger.info(
            "Skipping plot of PDF over histogram of temperature distribution "
            "due to RuntimeWarning"
        )
    plt.bar(bins[:-1], prob_hist, color="tab:blue", width=1, align="edge")

    title = (
        "Histogram ("
        + str(len(bins) - 1)
        + " bins, 1°C width) & PDF ("
        + r"$\mu = $"
        + str(round(mean, 2))
        + "°C, "
        + r"$\sigma = $"
        + str(round(std, 2))
        + "°C)\nrelative limits: "
        + r"$T_{min_{rel}} = $"
        + r"$\mu - 3\sigma = $"
        + str(round(T_min_rel, 3))
        + "°C, "
        + r"$T_{max_{rel}} = $"
        + r"$\mu + 9\sigma = $"
        + str(round(T_max_rel, 3))
        + "°C"
    )
    plt.title(title)
    plt.xlabel("T [°C]")
    plt.ylabel("Probability Density")
    plt.axvline(x=T_min_rel, linestyle="dashed", color="silver", linewidth=0.5)
    plt.axvline(x=T_max_rel, linestyle="dashed", color="silver", linewidth=0.5)
    plt.axvline(x=T_min_abs, linestyle="dotted", color="silver", linewidth=0.5)
    if T_max_rel == T_max_abs:
        plt.xticks(
            [T_min_rel, T_max_rel, T_min_abs, mean],
            [
                r"$T_{min_{rel}} = $" + str(round(T_min_rel, 2)),
                r"$T_{max_{abs}} = T_{max_{rel}} = $" + str(round(T_max_abs, 2)),
                r"$T_{min_{abs}} = $" + str(round(T_min_abs, 2)),
                r"$\mu = $" + str(round(mean, 2)),
            ],
            rotation=50,
        )
    else:
        plt.axvline(x=T_max_abs, linestyle="dotted", color="silver", linewidth=0.5)
        plt.xticks(
            [T_min_rel, T_max_rel, T_min_abs, T_max_abs, mean],
            [
                r"$T_{min_{rel}} = $" + str(round(T_min_rel, 2)),
                r"$T_{max_{rel}} = $" + str(round(T_max_rel, 2)),
                r"$T_{min_{abs}} = $" + str(round(T_min_abs, 2)),
                r"$T_{max_{abs}} = $" + str(round(T_max_abs, 2)),
                r"$\mu = $" + str(round(mean, 2)),
            ],
            rotation=50,
        )
    plt.tight_layout()
    plt.savefig(Path(dst_dir, "dataset_histogram_pdf.png"))
    plt.close()


def plot_inference_overview(
    img_path: Path,
    inp: np.ndarray,
    out: np.ndarray,
    dst_path: Path,
    colors: list,
    labels: list,
):
    """
    Plot original image input and model predictions side-by-side for viewing.

    :param img_path: Path to raw image
    :param inp: Array used as input for model inference
    :param out: Array received as output from model inference
    :param dst_path: Path (.png) to which figure will be saved
    :param colors: list of colors
    :param labels: list of labels
    """
    image = plt.imread(img_path)[:, :, 0]

    if len(colors) < len(labels):
        raise ValueError(
            f"Mismatch: Only {len(colors)} colors provided for labels {labels}!"
        )

    # create coloured mask of predictions
    colormap = ListedColormap(colors)  # noqa: E501,F821
    out = (colormap(out)[:, :, :3] * 255).astype(np.uint8)

    # create 3x1 subfigures
    num_channels = inp.shape[-1]
    row_headings = [
        "Original thermal image",
        "Processed image channels used as model input",
        "Segmentation output",
    ]

    fig = plt.figure(constrained_layout=True, figsize=(num_channels * 6, 18))
    subfigs = fig.subfigures(nrows=3, ncols=1)
    for row, subfig in enumerate(subfigs):
        subfig.suptitle(row_headings[row], fontsize=18, weight="bold")

        # 1. row: original image data
        if row == 0:
            axs = subfig.subplots(nrows=1, ncols=1)
            axs.imshow(image, cmap="gray")

        # 2. row: preprocessed image channels
        elif row == 1:
            axs = subfig.subplots(nrows=1, ncols=num_channels)
            for i in range(num_channels):
                axs[i].imshow(inp[:, :, i], cmap="gray")
                axs[i].set_title(f"Channel {i + 1}", fontsize=15)

        # 3. row: prediction output with color legend
        elif row == 2:
            legend_patches = [
                mpatches.Patch(color=colormap(i), label=labels[i])
                for i in range(len(labels))
            ]
            axs = subfig.subplots(nrows=1, ncols=1)
            axs.imshow(out)
            axs.legend(
                handles=legend_patches,
                loc="upper left",
                bbox_to_anchor=(1, 1),
                fontsize=14,
            )

    fig.savefig(dst_path)
    plt.close(fig)


def get_cmap_image(
    image: np.ndarray,
    colour: bool = True,
    norm_min: float = None,
    norm_max: float = None,
    return_mappable: bool = False,
) -> tuple | np.ndarray:
    """
    Get cmap image by applying a colormap to the given temperature array.

    :param image: Image to colourise.
    :param colour: Whether to plot in colour (True) or grayscale (False).
    :param norm_min: Min value to use for normalisation.
    :param norm_max: Max value to use for normalisation.
    :param return_mappable: Whether to return norm and cmap for colourbar
        plotting (True) or not (False). Defaults to False.
    :return: coloured image, norm, cmap
    """
    cmap = colormaps.get_cmap("inferno" if colour else "gray")

    norm_min = norm_min if norm_min is not None else np.min(image)
    norm_max = norm_max if norm_max is not None else np.max(image)

    # prevent division by zero if image is flat
    if norm_max == norm_min:
        norm = Normalize(vmin=norm_min, vmax=norm_min + 1e-6)
        norm_image = np.zeros_like(image)
    else:
        norm = Normalize(vmin=norm_min, vmax=norm_max)
        norm_image = np.clip((image - norm_min) / (norm_max - norm_min), 0, 1)

    rgb = cmap(norm_image)[:, :, :3]

    if return_mappable:
        return rgb, norm, cmap

    return rgb
