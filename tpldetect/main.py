"""
--- ORCHESTRATION ---
Main analysis pipeline coordination
"""

from datetime import datetime
import logging
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tpldetect.config.logger import color, log_runtime, shutdown_logging
from tpldetect.engine import ParallelEngine
from tpldetect.dataset import Dataset
from tpldetect.preprocess.dataset_taseg import TASegInputProcessor
from tpldetect.preprocess.dataset_tufseg import TUFSegInputProcessor
from tpldetect.preprocess.steps.filter import get_tufseg_data_processor
from tpldetect.models.taseg import TASegModel, TASegRunner
from tpldetect.models.tufseg import TUFSegModel, TUFSegRunner
from tpldetect.postprocess.processor import PostProcessor

logger = logging.getLogger(__name__)


def main(cfg, log_queue):
    """
    Main orchestration function for pipeline runs.

    :param cfg: RunConfig instance for current run.
    :param log_queue: Logging queue to provide to parallelisation engine.
    """
    logger.info(color("----------------------------------", c="g"))
    logger.info(color("Welcome to the TPLDetect software!", c="g"))
    logger.info(color("----------------------------------", c="g"))
    tic = datetime.now()

    # --- Define global parallelisation engine
    engine = ParallelEngine(
        n_jobs=cfg.run.n_jobs,
        log_queue=log_queue,
        log_level=cfg.run.log_level,
    )

    # --- Load TASeg and TUFSeg models
    logger.info(color("------- LOADING TASeg MODEL -------", c="C"))
    TASeg = TASegModel(model_dir=cfg.models.taseg_dir)
    logger.info(color("------- LOADING TUFSeg MODEL -------", c="C"))
    TUFSeg = TUFSegModel(model_dir=cfg.models.tufseg_dir)

    # prepare for TUFSeg model use by readying data preprocessor
    tufseg_img_processor = get_tufseg_data_processor(model_dir=cfg.models.tufseg_dir)

    # --- Run through the datasets
    set_nums = [p.stem for p in cfg.paths.images_dir.iterdir() if p.is_dir()]
    logger.info(color(f"Number of datasets detected: {len(set_nums)}", c="y"))

    for set_num in set_nums:
        # --- 1. Dataset setup
        logger.info(color("------- STEP 1: DATASET SETUP -------", c="g"))
        logger.info(color("SETTING UP the base Dataset", c="g"))
        ds = Dataset(cfg=cfg, set_name=set_num)

        logger.info(color("SETTING UP the TASeg Dataset", c="g"))
        TASeg_ds = TASegInputProcessor(ds=ds, engine=engine)
        TASeg_ds.run()

        logger.info(color("SETTING UP the TUFSeg Dataset", c="g"))
        TUFSeg_ds = TUFSegInputProcessor(
            ds=ds, engine=engine, img_processor=tufseg_img_processor
        )
        TUFSeg_ds.run()

        # --- 2. Anomaly detection (with TASeg)
        logger.info(color("------- STEP 2: ANOMALY DETECTION -------", c="g"))
        logger.info(color("INFERENCE with the TASeg Model", c="g"))
        TASeg_runner = TASegRunner(model=TASeg.model, ds=ds)
        TASeg_runner.run()

        # --- 3. False alarm removal (with TUFSeg)
        logger.info(color("------- STEP 3: FALSE ALARM REMOVAL ------", c="g"))
        logger.info(color("INFERENCE with the TUFSeg Model", c="g"))
        TUFSeg_runner = TUFSegRunner(model=TUFSeg.model, ds=ds, model_cfg=TUFSeg.config)
        TUFSeg_runner.run()

        # --- 4. Postprocessing
        logger.info(color("------- STEP 4: POSTPROCESSING ------", c="g"))
        pp = PostProcessor(engine=engine, ds=ds, tufseg_cfg=TUFSeg.config)
        pp.run()

    log_runtime(logger, tic, "TOTAL TIME TO RUN TPLDetect SOFTWARE")
    shutdown_logging()


if __name__ == "__main__":
    # This section allows for debugging with user-defined parameters.
    # Include your own config path and/or values!

    from pathlib import Path
    from tpldetect.config.loader import load_config

    config_path = Path("/path/to/your/configs/config.yaml")
    CFG = load_config(config_path=config_path)

    # --- set up global logging
    from tpldetect.config.logger import configure_main_logging

    LOG_Q = configure_main_logging(
        output_dir=CFG.paths.output_dir, log_level=CFG.run.log_level
    )
    logger = logging.getLogger(__name__)
    logger.info(color(f"Config loaded from '{config_path}'", c="y"))
    logger.info(f"Config options:\n{CFG.model_dump_json(indent=2)}")

    main(CFG, LOG_Q)
