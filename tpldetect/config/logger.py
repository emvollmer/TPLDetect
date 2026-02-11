"""
--- UTILS ---
Functions for information and progress logging
"""

from datetime import datetime
import logging
from logging.handlers import QueueHandler, QueueListener
import multiprocessing
from pathlib import Path
import sys
from typing import Optional

LOG_QUEUE: Optional[multiprocessing.Queue] = None
QUEUE_LISTENER: Optional[QueueListener] = None


# colour ANSI definitions for logging
COLOR = {
    "off": "\033[0m",
    "r": "\033[91m",  # red
    "g": "\033[92m",  # green
    "y": "\033[93m",  # yellow
    "b": "\033[94m",  # blue
    "m": "\033[35m",  # normal magenta
    "c": "\033[36m",  # normal cyan
    "C": "\033[96m",  # bright cyan
    "gy": "\033[90m",  # gray
}


def color(message, c) -> str:
    """Color a message"""
    return COLOR[c] + message + COLOR["off"]


def configure_main_logging(output_dir: Path, log_level: str) -> multiprocessing.Queue:
    """
    Configure global logging for the main process. Logs both to the console
    and a logging file with a Queuehandler to enable workers.

    :param output_dir: output directory
    :param log_level: user-defined logging level
    :return: multiprocessing.Queue to share with workers
    """
    global LOG_QUEUE, QUEUE_LISTENER

    if LOG_QUEUE is not None:  # just reuse the queue
        return LOG_QUEUE

    # --- ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- define params
    log_file = output_dir / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_run.log"
    level = getattr(logging, log_level.upper(), logging.INFO)
    log_format = (
        "%(asctime)s - %(processName)s - %(name)s - %(levelname)s - %(message)s"
    )

    # --- create queue
    LOG_QUEUE = multiprocessing.Queue()

    # --- file handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(log_format))

    # --- console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(log_format))

    # --- queue listener (in main process)
    QUEUE_LISTENER = QueueListener(
        LOG_QUEUE,
        file_handler,
        console_handler,
        respect_handler_level=True,
    )
    QUEUE_LISTENER.start()

    # --- root logger sends everything into the queue
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [QueueHandler(LOG_QUEUE)]

    # --- include global exception hook to log failures to file
    def handle_exceptions(exc_type, exc_value, exc_traceback):

        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        root.error("Caught exception", exc_info=(exc_type, exc_value, exc_traceback))

    sys.excepthook = handle_exceptions
    return LOG_QUEUE


def configure_worker_logging(log_queue: multiprocessing.Queue, log_level: str) -> None:
    """
    Configure logging inside a worker process.
    Worker logs go into the shared queue, not directly to file/console.

    :param log_queue: multiprocessing.Queue shared by main process and workers
    :param log_level: logging level
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [QueueHandler(log_queue)]
    root.propagate = False  # don't bubble up to any default handlers


def shutdown_logging() -> None:
    """
    Stop the queue listener and clean up the queue (to call at the end)
    """
    global QUEUE_LISTENER, LOG_QUEUE

    if QUEUE_LISTENER is not None:
        QUEUE_LISTENER.stop()
        QUEUE_LISTENER = None

    if LOG_QUEUE is not None:
        LOG_QUEUE.close()
        LOG_QUEUE.join_thread()
        LOG_QUEUE = None


def log_runtime(logger, start_time, text: str, in_hours=False) -> None:
    """
    Save runtime information to logging file

    :param logger: current logger
    :param start_time: (datetime.datetime object) starting time
    :param text: (str) text to be printed
    :param in_hours: (Optional) if hour time info should be saved as well
    """
    from datetime import datetime

    diff = (datetime.now() - start_time).total_seconds()
    if in_hours:
        logger.info(
            f"{COLOR['b']}"
            f"{text}: {diff:.2f}s = {diff / 60:.2f}min = {diff / 3600:.2f}h"
            f"{COLOR['off']}"
        )
    else:
        logger.info(
            f"{COLOR['b']}{text}: {diff:.2f}s = {diff / 60:.2f}min{COLOR['off']}"
        )


def log_status(
    logger, topic: str, text: str, extra_text: str = None, c: str = "gy"
) -> None:
    """
    Log a status update in the following format:
    ---<topic>--- <text>
    <extra_text>

    :param logger: current logger
    :param topic: string to indicate topic
    :param text: informative text
    :param extra_text: additional text in gray
    :param c: color
    :return: logged message
    """
    if topic == "STATUS":
        c = "y"
    if topic == "TASeg" or topic == "TUFSeg":
        c = "c"

    if not extra_text:
        logger.info(f"{COLOR[c]}---{topic}---{COLOR['off']} {text}")
    else:
        logger.info(
            f"{COLOR[c]}---{topic}---{COLOR['off']} {text}\n"
            f"{COLOR['gy']}{extra_text}{COLOR['off']}"
        )


def log_warning(logger, text: str, mismatch: bool = False) -> None:
    """
    Log a warning in red.

    :param logger: current logger
    :param text: informative text
    :param mismatch: (Optional) if data mismatch is reason for warning
    :return: logged message
    """
    if mismatch:
        text = text + (
            " Dataset has changed - discarding loaded data and recalculating!"
        )

    logger.warning(color(text, c="r"))
