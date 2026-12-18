"""Training utilities for the DMT pretraining project."""


def __getattr__(name):
    if name in {"CausalLMCollator", "PackedTokenDataset", "build_packed_dataloader"}:
        from . import data
        return getattr(data, name)
    raise AttributeError(name)


__all__ = [
    "CausalLMCollator",
    "PackedTokenDataset",
    "build_packed_dataloader",
]
