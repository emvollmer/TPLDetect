"""
--- PARALLELISATION ---

Universal multiprocessing backend for parallelisation
"""

from multiprocessing import Pool
from typing import Callable, Any, Iterable, Dict

from tpldetect.config.logger import configure_worker_logging

_GLOBAL_CONTEXT: Dict[str, Any] = {}


def init_worker(context: Dict[str, Any], log_queue, log_level: str):
    """
    Run once inside each worker process.
    """
    # configure logging in worker (queue-based)
    if log_queue is not None:
        configure_worker_logging(log_queue=log_queue, log_level=log_level)

    # set shared context
    global _GLOBAL_CONTEXT
    _GLOBAL_CONTEXT = context


def get_context() -> Dict[str, Any]:
    return _GLOBAL_CONTEXT


class ParallelEngine:
    """Reusable parallel executor for any class/method."""

    def __init__(self, n_jobs: int, log_queue=None, log_level: str = "INFO"):
        self.n_jobs = n_jobs
        self.log_queue = log_queue
        self.log_level = log_level

    def run(
        self,
        items: Iterable[Any],
        worker_fn: Callable[[Any], Any],
        context: Dict[str, Any],
    ):
        """
        items: iterable of arguments (e.g. [(k, img_dict), ...])
        worker_fn: top-level function (e.g. worker_georef)
        context: dict of shared objects (e.g. {'georef': self})
        """
        with Pool(
            processes=self.n_jobs,
            initializer=init_worker,
            initargs=(context, self.log_queue, self.log_level),
        ) as pool:
            for result in pool.imap_unordered(worker_fn, items):
                yield result
