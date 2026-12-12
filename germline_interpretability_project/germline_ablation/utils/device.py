"""Resolve and activate a concrete CUDA device, or keep CPU execution unchanged."""


def resolve_device(requested="auto"):
    import torch

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        # torch.device('cuda') has index=None and cannot be passed to set_device.
        index = torch.cuda.current_device() if device.index is None else device.index
        device = torch.device("cuda", index)
        torch.cuda.set_device(index)
    return device
