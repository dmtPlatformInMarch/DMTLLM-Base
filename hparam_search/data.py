"""Deterministic random batches from raw or DMT packed token streams."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from training.data import PackedTokenDataset


class TokenStream:
    """Memory-map a token file and sample deterministic train/validation windows."""

    def __init__(self, path: Path, *, validation_fraction: float = 0.01) -> None:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"token stream does not exist: {path}")
        if path.stat().st_size % np.dtype("<u4").itemsize:
            raise ValueError("token stream size must be divisible by four bytes")
        if not 0.0 < validation_fraction < 0.5:
            raise ValueError("validation_fraction must be in (0, 0.5)")

        self.path = path
        self.tokens = np.memmap(path, mode="r", dtype="<u4")
        self.split_index = int(len(self.tokens) * (1.0 - validation_fraction))

    def _bounds(self, split: str) -> tuple[int, int]:
        if split == "train":
            return 0, self.split_index
        if split == "validation":
            return self.split_index, len(self.tokens)
        raise ValueError("split must be train or validation")

    def sample_batch(
        self,
        *,
        split: str,
        batch_size: int,
        sequence_length: int,
        generator: np.random.Generator,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        start, end = self._bounds(split)
        max_start = end - sequence_length - 1
        if max_start < start:
            raise ValueError(
                f"{split} split has too few tokens for sequence_length={sequence_length}"
            )
        offsets = generator.integers(start, max_start + 1, size=batch_size)
        batch = np.stack(
            [self.tokens[offset : offset + sequence_length + 1] for offset in offsets]
        ).astype(np.int64, copy=False)
        token_batch = torch.from_numpy(batch).to(device=device, non_blocking=True)
        return token_batch[:, :-1], token_batch[:, 1:]

    def validate_token_range(self, vocab_size: int, *, chunk_tokens: int = 10_000_000) -> None:
        """Scan the stream before a long run and reject invalid token IDs."""

        for start in range(0, len(self.tokens), chunk_tokens):
            chunk = self.tokens[start : start + chunk_tokens]
            if chunk.size and int(chunk.max()) >= vocab_size:
                raise ValueError(
                    f"token ID {int(chunk.max())} is outside vocabulary size {vocab_size}"
                )


class PackedTokenStream:
    """Sample a small, repeatable window subset without copying packed tokens.

    Uniform sampling over the packed dataset's logical windows preserves the
    token-proportional group mixture. Sampling is with replacement and reads only
    the selected mmap ranges, so a search trial never scans the full corpus.
    """

    def __init__(
        self,
        root: Path,
        *,
        sequence_length: int,
        groups: list[str] | tuple[str, ...] | None = None,
        require_complete: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.sequence_length = int(sequence_length)
        self.manifest_sha256 = hashlib.sha256(
            (self.root / "manifest.json").read_bytes()
        ).hexdigest()
        self.datasets = {
            split: PackedTokenDataset(
                self.root,
                split=split,
                sequence_length=self.sequence_length,
                groups=groups,
                require_complete=require_complete,
            )
            for split in ("train", "validation")
        }

    def sample_batch(
        self,
        *,
        split: str,
        batch_size: int,
        sequence_length: int,
        generator: np.random.Generator,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if split not in self.datasets:
            raise ValueError("split must be train or validation")
        if sequence_length != self.sequence_length:
            raise ValueError(
                f"packed sampler was built for sequence_length={self.sequence_length}, "
                f"not {sequence_length}"
            )
        dataset = self.datasets[split]
        indices = generator.integers(0, len(dataset), size=batch_size)
        windows = torch.stack([dataset[int(index)] for index in indices], dim=0)
        windows = windows.to(device=device, non_blocking=True)
        return windows[:, :-1], windows[:, 1:]

    def validate_token_range(self, vocab_size: int, *, chunk_tokens: int = 0) -> None:
        """Validate manifest vocabulary; sampled windows are checked on every read."""

        del chunk_tokens
        observed = {dataset.vocab_size for dataset in self.datasets.values()}
        if observed != {vocab_size}:
            raise ValueError(
                f"packed vocabulary {sorted(observed)} does not match model size {vocab_size}"
            )

    def summary(self) -> dict[str, object]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "splits": {
                split: dataset.summary() for split, dataset in self.datasets.items()
            },
        }
