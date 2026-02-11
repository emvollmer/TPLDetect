"""
--- ORCHESTRATION ---
Dataset creation and coordination:
- extracts and calculates dataset parameters required for analysis pipeline
- coordinates image handling, i.e. temperature array extraction
- stores interim image results in per-dataset .npz files
"""

from collections import Counter
import json
from pathlib import Path
import logging
from typing import Generator, Any, Optional

import numpy as np

from tpldetect.config.logger import log_status, log_warning, color
from tpldetect.config.schema import RunConfig
from tpldetect.utils.constants import ImageDictKeys as Keys
from tpldetect.utils.constants import SkipLevel as SkipLevel
from tpldetect.utils.helpers import make_directories, get_filestem, iter_active
from tpldetect.preprocess.steps.temperature_calcs import TempStats
from tpldetect.preprocess.utils.shapedata import extract_dhs_shapes

logger = logging.getLogger(__name__)

SKIP_KEY = "skip"
SKIP_R_KEY = "skip_reason"


class Dataset:
    """
    Fundamental Dataset creation class
    """

    def __init__(self, cfg, set_name: str | int):
        """
        Initialise class

        :param cfg: user-defined configuration values
        :param set_name: dataset name
        """
        # --- define instance attributes
        self.set_name = set_name
        self.cfg = cfg

        self.image_count = None
        self.image_shape = (512, 640)
        self.dst_image_shape = (512, 640)
        self.height = None
        self.init_elevation = None
        self.buffer = None
        self.epsg = None
        self.dhs_shapes = None
        self.dtm_data = None

        self.thermal_stats: Optional[TempStats] = None

        # --- set up directories
        logger.info(color(f"\n\n----------\nSET {set_name}\n----------", c="g"))
        self.dst_set_dir = Path(cfg.paths.output_dir, set_name)
        self.cfg_path = Path(self.dst_set_dir, "pipeline_run_config.json")
        self.skip_state_path = Path(self.dst_set_dir, "skip_state.json")

        self.prep_dir = Path(self.dst_set_dir, "1_preprocessing")
        self.stats_path = Path(self.prep_dir, "dataset_stats.json")
        self.thermal_stats_path = Path(self.prep_dir, "thermal_stats.json")
        self.geotransforms_path = Path(self.prep_dir, "geotransforms.json")
        self.prep_taseg_dir = Path(self.prep_dir, "TASeg_inputs")
        self.prep_tufseg_dir = Path(self.prep_dir, "TUFSeg_inputs")

        self.ad_dir = Path(self.dst_set_dir, "2_anomaly_detection")
        self.taseg_dir = Path(self.ad_dir, "TASeg_outputs")
        self.taseg_png_dir = Path(self.taseg_dir, "preview")
        self.taseg_npy_dir = Path(self.taseg_dir, "pickled")

        self.far_dir = Path(self.dst_set_dir, "3_false_alarm_removal")
        self.tufseg_dir = Path(self.far_dir, "TUFSeg_outputs")
        self.tufseg_png_dir = Path(self.tufseg_dir, "preview")
        self.tufseg_npy_dir = Path(self.tufseg_dir, "pickled")

        self.post_dir = Path(self.dst_set_dir, "4_postprocessing")
        self.plots_dir = Path(self.post_dir, "images_with_bbox")
        self.patch_dir = Path(self.post_dir, "patches")
        self.patches_thermal_dir = Path(self.patch_dir, "temperature_rings")
        self.patches_overlap_dir = Path(self.patch_dir, "categorisation")

        self.results_dir = Path(self.dst_set_dir, "5_results")

        make_directories(
            [
                self.dst_set_dir,
                self.prep_dir,
                self.prep_taseg_dir,
                self.prep_tufseg_dir,
                self.ad_dir,
                self.taseg_npy_dir,
                self.taseg_png_dir,
                self.far_dir,
                self.tufseg_npy_dir,
                self.tufseg_png_dir,
                self.post_dir,
                self.plots_dir,
                self.patches_thermal_dir,
                self.patches_overlap_dir,
                self.results_dir,
            ]
        )

        # --- define skip state
        if cfg.run.skip_completed_steps:
            self.skip = SkipLevel.ALL
        else:
            self.skip = SkipLevel.NONE
            self._clear_skip_state()
        log_status(logger, "STATUS", f"Skip level set to {self.skip!r}.")

        self._compare_configs()

        # --- create RAM storage for (iterim) outputs
        self.src_set_dir = Path(cfg.paths.images_dir, set_name)
        self.img_paths = sorted(list(Path(self.src_set_dir).glob("*R.JPG")))
        self.image_count = len(self.img_paths)

        self.images = {idx: {Keys.PATH: p} for idx, p in enumerate(self.img_paths)}

        # --- load prerequisite data
        self.dtm_data = np.loadtxt(cfg.paths.dtm_path)
        log_status(logger, "AUX DATA", "Digital Terrain Model (DTM) loaded.")

        # --- get dataset parameters and statistics
        if self.stats_path.is_file() and self.skip >= SkipLevel.PREPROCESS:
            data = self.load_json_stats(self.stats_path)

            # validate other stats to see if loaded and existing data matches
            if not self._match_static_stats(data):
                log_warning(logger, "Image stats have changed.", mismatch=True)
                self._get_general_parameters()

            else:
                # define loaded parameters as class attributes
                for key, val in data.items():
                    if key not in self.static_general_stats.keys():
                        setattr(self, key, val)

                # reload DHS shapes for later masking
                _, self.dhs_shapes = extract_dhs_shapes(
                    dhs_path=cfg.paths.network_path, buffer=data["buffer"]
                )
                logger.info("Loaded dataset stats successfully.")

        else:
            self._get_general_parameters()

        self.load_skip_state()

    # ---------------------------------------------------
    # GENERAL ATTRIBUTES & METHODS
    # ---------------------------------------------------
    @property
    def general_stats(self) -> dict:
        """
        Overview of general dataset statistics.
        :return: dict of general dataset statistics.
        """
        return {
            "set_name": self.set_name,
            "image_count": self.image_count,
            "image_shape": self.image_shape,
            "dst_image_shape": self.dst_image_shape,
            "epsg": self.epsg,
            "height": self.height,
            "init_elevation": self.init_elevation,
            "buffer": self.buffer,
            "img_paths": [str(p) for p in self.img_paths],
        }

    @property
    def skip_stats(self) -> dict:
        """
        Overview of dataset skip statistics.
        :return: dict of skip stats.
        """
        return {
            "set_name": self.set_name,
            "image_count": self.image_count,
            "img_paths": [str(p) for p in self.img_paths],
            SKIP_KEY: [False] * self.image_count,
            SKIP_R_KEY: [None] * self.image_count,
        }

    @property
    def static_general_stats(self) -> dict:
        """
        Get static dataset statistics.
        :return: dict of static general dataset statistics.
        """
        static_keys = {"set_name", "image_count", "img_paths"}
        stats = self.general_stats
        stats["img_paths"] = set(stats["img_paths"])
        return {k: stats[k] for k in static_keys}

    def _match_static_stats(self, data: dict) -> bool:
        """
        Match static stats fields.

        :param data: dict of loaded data from previous run
        :return: bool that is True if data fields match the stats file
        """
        expected = self.static_general_stats
        try:
            received = dict(data)
            received["img_paths"] = set(received.get("img_paths", []))
        except TypeError:
            return False

        return all(received.get(k) == v for k, v in expected.items())

    def _compare_configs(self):
        """
        Match provided config with config from previous run (if existing) and
        change attributes like 'skip' to ensure recomputation where necessary.
        """
        if self.skip > SkipLevel.NONE and self.cfg_path.exists():
            logger.info(color("Config from previous run detected.", c="y"))
            old_cfg = RunConfig.model_validate_json(self.cfg_path.read_text())

            # check differences that require model recomputation = SkipLevel 1
            d_model = self._match_cfgs(old_cfg, keys={"models"})
            if d_model:
                self.skip = SkipLevel.PREPROCESS
                log_warning(
                    logger,
                    f"Config changed:\n{d_model}.\nRecomputing "
                    f"inference (new skip level {self.skip!r})!",
                )

            # check differences that require total recomputation = SkipLevel 0
            d_all = self._match_cfgs(old_cfg, keys={"paths", "acquisition"})
            if d_all:
                self.skip = SkipLevel.NONE
                log_warning(
                    logger,
                    f"Config changed:\n{d_all}.\nRecomputing "
                    f"everything (new skip level {self.skip!r})!",
                )
                self._clear_skip_state()

        # save current config for the next run
        self.cfg_path.write_text(self.cfg.model_dump_json(indent=4))
        log_status(logger, "STATUS", f"Saved run config to: '{self.cfg_path}'")

    def _match_cfgs(self, cfg: RunConfig, keys: set) -> dict:
        """
        Match config fields.

        :param cfg: RunConfig of loaded config from previous run
        :param keys: keys to include in config
        :return: dict of defining what config definitions have changed
        """
        expected = _get_cfg_schema(cfg, keys)
        received = _get_cfg_schema(self.cfg, keys)

        all_keys = set(expected) | set(received)
        return {
            k: (expected[k], received[k])
            for k in all_keys
            if expected[k] != received[k]
        }

    def ensure_thermal_stats_exist(self):
        """
        Ensure thermal statistics are given.
        :raises: ValueError if no thermal statistics are provided.
        """
        if self.thermal_stats is None:
            raise ValueError("Thermal stats have not been computed/loaded!")

    # ---------------------------------------------------
    # DATASET STATISTIC CALCULATION
    # ---------------------------------------------------
    def _get_general_parameters(self) -> None:
        """
        Get general parameters and save to json
        """
        from tpldetect.preprocess.utils.metadata import ImgMetaCollector
        from tpldetect.preprocess.utils.shapedata import extract_elevation

        # --- get metadata of example image
        meta = ImgMetaCollector(img_path=self.img_paths[0])
        flight_props = meta.get_flight_metadata()
        sensor_props = meta.get_sensor_metadata()

        # --- ensure aspect ratio fits for AI model inputs
        self.image_shape = (sensor_props["img_h"], sensor_props["img_w"])
        height_factor = self.dst_image_shape[0] / self.image_shape[0]
        width_factor = self.dst_image_shape[1] / self.image_shape[1]

        if not np.isclose(width_factor, height_factor):
            raise ValueError(
                f"Images do not have the correct aspect ration to match the "
                f"inputs expected by the TUFSeg and TASeg models "
                f"({self.dst_image_shape} vs {self.image_shape})!"
            )

        log_status(logger, "STATS", f"Image shape: {self.image_shape}")
        log_status(logger, "STATS", f"Dst image shape: {self.dst_image_shape}")

        # --- calculate buffer based on general UA flight height
        self.height = round(float(flight_props.get("ua_height", 60.0)), 0)
        log_status(logger, "STATS", f"UA flight height: {self.height} m.")
        self.buffer = round(3.5 / 60 * self.height, 1)
        log_status(logger, "STATS", f"Buffer: {self.buffer} m.")

        # --- extract DHS shapes
        self.epsg, self.dhs_shapes = extract_dhs_shapes(
            dhs_path=self.cfg.paths.network_path, buffer=self.buffer
        )
        log_status(logger, "AUX DATA", "DHS shapes loaded with buffer.")

        # --- calculate initial ground elevation for flight
        utm_e, utm_n = meta.get_utm_coordinates(self.epsg)
        self.init_elevation = extract_elevation(
            utm_e=utm_e, utm_n=utm_n, dtm_data=self.dtm_data
        )
        log_status(
            logger, "STATS", f"Initial ground elevation: {self.init_elevation} m."
        )

        # --- save dataset stats
        self.save_json_stats(self.stats_path, self.general_stats)

    # ---------------------------------------------------
    # IMAGES DICT AND PATH-RELATED MANIPULATION
    # ---------------------------------------------------
    def prune(self, keep: list = ()) -> None:
        """
        Prune images dict by removing all unrequired keys.
        :param keep: list of images dict keys to keep. Default: ()
        """
        for img_dict in self.images.values():
            for k in list(img_dict.keys()):
                if k not in keep and k not in Keys.always_keep:
                    try:
                        img_dict.pop(k)
                    except KeyError:
                        continue

    def ensure_keys_exist(self, keys: set) -> None:
        """
        Ensure images dict has required keys.
        :param keys: set of required keys for further processing
        """
        if not all(keys <= i_d.keys() for _, i_d in iter_active(self.images)):
            raise ValueError(f"Dataset images missing one of the required keys: {keys}")

    def check_files_in_folder(
        self, folder_path: Path, suffix: str = ".npy.lz4"
    ) -> bool:
        """
        Check if files in given folder match the active dataset image paths

        :param folder_path: folder path to check
        :param suffix: file suffix to check
        :return: Whether the files are present (True) or not (False)
        """
        if not folder_path.is_dir():
            return False

        if not self.check_paths(folder_path.glob("*" + suffix)):
            return False

        return True

    def check_paths(self, img_paths: Generator) -> bool:
        """
        Compare a provided list of image paths to the dataset image paths.

        :param img_paths: generator of paths to compare (got with .glob() f.e.)
        :return: bool that is True if identical, else False
        """
        expected = set(i_d[Keys.PATH].stem for _, i_d in iter_active(self.images))
        received = set(get_filestem(p) for p in img_paths)

        if not received:  # return if there's nothing to compare to
            return False

        diff = sorted(set.difference(expected, received))

        if not diff:
            return True
        else:
            log_warning(logger, f"Paths differ for: {diff}.", mismatch=True)
            return False

    # ---------------------------------------------------
    # I/O METHODS
    # ---------------------------------------------------
    @staticmethod
    def _log_dump(stats: dict) -> str:
        """
        Adapt stats for improved readability to dump to log

        :param stats: dict of statistics to be logged
        :return: JSON-serialized string for logging
        """
        skips = stats.get(SKIP_KEY, [])
        reasons = stats.get(SKIP_R_KEY, [])

        # counts for each reason, e.g. {Keys.GEOREF: 50, Keys.TEMP_MASK: 20, ..}
        reason_counts = Counter(r for s, r in zip(skips, reasons) if s is True)
        dict_to_log = {
            k: (
                [v[0], "...", v[-1]]
                if k == "img_paths"
                else list(reason_counts.values())
                if k == SKIP_KEY
                else list(reason_counts.keys())
                if k == SKIP_R_KEY
                else v
            )
            for k, v in stats.items()
        }
        return json.dumps(dict_to_log, indent=2, default=_json_default)

    def save_json_stats(self, path: Path | str, stats: dict) -> None:
        """
        Saving statistical data to JSON file

        :param path: path to JSON file
        :param stats: statistics to save
        """
        log_status(logger, "STATUS", "Saving stats:", self._log_dump(stats))

        with open(str(path), "w") as f:
            json.dump(stats, f, indent=2, default=_json_default)

        log_status(logger, "SAVE", f"Saving stats to '{path}'")

    def load_json_stats(self, path: Path | str) -> dict:
        """
        Loading statistical data from JSON file

        :param path: path to JSON file
        :return: loaded JSON stats
        """
        log_status(logger, "LOAD", f"Stats from '{path}'")

        with open(str(path), "r") as f:
            stats = json.load(f)

        log_status(logger, "STATUS", "Loaded stats:", self._log_dump(stats))
        return stats

    def load_skip_state(self) -> None:
        """Load skip state (if it exists) and apply to self.images."""
        # create file if it doesn't yet exist
        if not self.skip_state_path.is_file():
            self.save_json_stats(self.skip_state_path, self.skip_stats)
            return

        data = self.load_json_stats(self.skip_state_path)

        # check that the skip file paths matches the current dataset paths
        expected_paths = [str(p) for p in self.img_paths]
        received_paths = data.get("img_paths", [])
        if received_paths != expected_paths:
            log_warning(
                logger, "Skip-state paths do not match dataset paths!", mismatch=True
            )
            return

        # check that the skip state data elements have the right shape
        skip = data.get(SKIP_KEY, [])
        skip_r = data.get(SKIP_R_KEY, [])
        if len(skip) != self.image_count or len(skip_r) != self.image_count:
            log_warning(logger, "Skip-state length mismatch!", mismatch=True)
            return

        for idx, img_dict in self.images.items():
            if skip[idx]:
                img_dict[Keys.SKIP] = True
                img_dict[Keys.SKIP_R] = skip_r[idx]

    def save_skip_state(self) -> None:
        """Save / update image skipping state to skip_state.json."""
        state = self.skip_stats
        for idx in range(self.image_count):
            state[SKIP_KEY][idx] = self.images[idx].get(Keys.SKIP, False)
            state[SKIP_R_KEY][idx] = self.images[idx].get(Keys.SKIP_R, None)

        self.save_json_stats(self.skip_state_path, state)

    def _clear_skip_state(self) -> None:
        """Reset skip state by removing the skip_state json file."""
        if self.skip_state_path.is_file():
            self.skip_state_path.unlink()


def _get_cfg_schema(cfg, include: set) -> dict:
    """
    Get specific schema from RunConfig cfg.

    :param cfg: pydantic config
    :param include: set of schema(s) to include, i.e. {"models"}
    :return: loaded cfg schema
    """
    if not include.issubset(set(cfg.model_fields.keys())):
        raise KeyError(f"Provided key(s) are invalid (not in cfg): {include}")

    return cfg.model_dump(mode="json", include=include)


def _json_default(obj: Any) -> Any:
    """
    Function to provide as default to json.dumps usage to serialize
    existing, non-serializable (mainly numpy) data objects

    :param obj: non-serializable object
    :return: serializable object
    """
    if isinstance(obj, np.generic):  # np.float32, np.int64, etc.
        return obj.item()  # convert to Python scalar
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)  # last-resort fallback (Paths etc.)
