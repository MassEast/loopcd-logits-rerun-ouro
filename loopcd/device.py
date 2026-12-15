import torch


def best_device() -> str:
    """cuda > mps > cpu. Cluster (CUDA) numbers are authoritative; MPS only for local iteration."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
