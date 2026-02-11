"""
--- UTILS ---
Helper functions for pytorch and tensorflow-based model inference
"""

from torch.cuda import is_available
import subprocess  # nosec B404


def get_batch_size(device: str | None = None) -> int:
    """Returns the batch size depending on given device."""
    if device is None:
        device = get_device()

    if device.startswith("cuda"):
        return 16  # GPU default
    return 4  # CPU default


def get_device() -> str:
    """Returns the given device for computation."""
    if is_available():
        freest_gpu = get_freest_gpu()
        DEVICE = f"cuda:{freest_gpu}" if freest_gpu is not None else "cuda:0"
    else:
        DEVICE = "cpu"
    return DEVICE


def get_freest_gpu() -> int | None:
    """Returns the GPU ID with the most available memory."""
    try:
        # Run nvidia-smi and parse memory usage
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            text=True,
        )
        free_memory = [int(x) for x in result.stdout.strip().split("\n")]

        if not free_memory:
            return None  # No GPUs detected
        # Return GPU with max free memory
        return free_memory.index(max(free_memory))

    except Exception as e:
        print(f"Could not determine free GPU: {e}")
        return None  # Fail gracefully


def iter_batches(items: list, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
