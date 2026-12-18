"""Memory-mapped reader and causal-LM collator for DMT packed datasets."""

from __future__ import annotations

import bisect
import hashlib
import json
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, DistributedSampler


FORMAT_NAME = "dmt-token-stream"
FORMAT_VERSION = 1
TOKEN_DTYPE = np.dtype("<u4")
INDEX_RECORD_BYTES = struct.calcsize("<QII")
DEFAULT_TOKENIZER_SHA256 = (
    "d3c4484862884d96e886d1b2805261df349e5934f0605118f7f126f2bf3736de"
)


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _safe_dataset_path(root: Path, value: object, label: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"unsafe {label} path in manifest: {value!r}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} path escapes dataset root: {value!r}") from error
    return path


def _sha256(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PackedShard:
    group: str
    index: int
    token_path: Path
    index_path: Path
    tokens: int
    documents: int
    token_sha256: str | None
    index_sha256: str | None
    windows: int


class PackedTokenDataset(Dataset[Tensor]):
    """Expose fixed-length windows from a Packed Dataset Format v1 split.

    A sample contains ``sequence_length + 1`` tokens. Adjacent logical samples
    use a stride of ``sequence_length``, so the collator can create next-token
    inputs and labels without losing the transition at a window boundary.
    Samples may cross document boundaries marked by EOT, but never shard
    boundaries.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        split: str,
        sequence_length: int,
        groups: Sequence[str] | None = None,
        require_complete: bool = True,
        expected_tokenizer_sha256: str | None = DEFAULT_TOKENIZER_SHA256,
        validate_tokens_on_read: bool = True,
        mmap_cache_size: int = 32,
    ) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than zero")
        if mmap_cache_size <= 0:
            raise ValueError("mmap_cache_size must be greater than zero")

        self.root = Path(dataset_root).expanduser().resolve()
        self.split = split
        self.sequence_length = int(sequence_length)
        self.validate_tokens_on_read = bool(validate_tokens_on_read)
        self.mmap_cache_size = int(mmap_cache_size)
        self._memmaps: OrderedDict[int, np.memmap] = OrderedDict()

        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"packed manifest does not exist: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read packed manifest: {manifest_path}") from error
        self.manifest = dict(_require_mapping(manifest, "packed manifest"))
        self._validate_manifest_header(
            require_complete=require_complete,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
        )

        split_value = _require_mapping(
            _require_mapping(self.manifest.get("splits"), "manifest.splits").get(split),
            f"manifest.splits.{split}",
        )
        manifest_groups = _require_mapping(
            split_value.get("groups"), f"manifest.splits.{split}.groups"
        )
        split_tokens = sum(
            int(_require_mapping(value, f"manifest group {name!r}").get("tokens", -1))
            for name, value in manifest_groups.items()
        )
        split_documents = sum(
            int(_require_mapping(value, f"manifest group {name!r}").get("documents", -1))
            for name, value in manifest_groups.items()
        )
        if split_tokens != int(split_value.get("tokens", -1)):
            raise ValueError(f"manifest {split} token total does not match its groups")
        if split_documents != int(split_value.get("documents", -1)):
            raise ValueError(f"manifest {split} document total does not match its groups")
        selected_groups = self._resolve_groups(manifest_groups, groups)
        self.vocab_size = int(
            _require_mapping(self.manifest["tokenizer"], "manifest.tokenizer")[
                "vocab_size"
            ]
        )
        self.end_of_text_id = int(self.manifest["tokenizer"]["end_of_text_id"])
        self.all_shards = self._load_shards(manifest_groups, selected_groups)
        self.shards = [shard for shard in self.all_shards if shard.windows]
        if not self.shards:
            raise ValueError(
                f"no {split} shard has at least {self.sequence_length + 1:,} tokens"
            )

        self.groups = tuple(selected_groups)
        self._window_ends: list[int] = []
        total_windows = 0
        for shard in self.shards:
            total_windows += shard.windows
            self._window_ends.append(total_windows)
        self.total_windows = total_windows
        self.total_tokens = sum(shard.tokens for shard in self.all_shards)

    def _validate_manifest_header(
        self,
        *,
        require_complete: bool,
        expected_tokenizer_sha256: str | None,
    ) -> None:
        if self.manifest.get("format") != FORMAT_NAME:
            raise ValueError(
                f"unsupported packed format: {self.manifest.get('format')!r}"
            )
        if int(self.manifest.get("version", -1)) != FORMAT_VERSION:
            raise ValueError(
                f"unsupported packed format version: {self.manifest.get('version')!r}"
            )
        if self.manifest.get("dtype") != "uint32":
            raise ValueError("packed token dtype must be uint32")
        if self.manifest.get("byte_order") != "little":
            raise ValueError("packed token byte order must be little")
        if require_complete and not self.manifest.get("completed"):
            raise ValueError("packed dataset manifest is not complete")

        tokenizer = _require_mapping(
            self.manifest.get("tokenizer"), "manifest.tokenizer"
        )
        try:
            vocab_size = int(tokenizer["vocab_size"])
            end_of_text_id = int(tokenizer["end_of_text_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("manifest tokenizer metadata is incomplete") from error
        if vocab_size <= 0 or not 0 <= end_of_text_id < vocab_size:
            raise ValueError("manifest tokenizer vocabulary or EOT ID is invalid")
        if (
            expected_tokenizer_sha256 is not None
            and tokenizer.get("sha256") != expected_tokenizer_sha256
        ):
            raise ValueError(
                "packed dataset tokenizer SHA-256 does not match the expected tokenizer"
            )

    def _resolve_groups(
        self,
        manifest_groups: Mapping[str, Any],
        requested: Sequence[str] | None,
    ) -> list[str]:
        available = list(manifest_groups)
        if requested is None:
            return available
        selected = list(dict.fromkeys(requested))
        if len(selected) != len(requested):
            raise ValueError("groups must not contain duplicates")
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ValueError(
                f"groups are missing from the {self.split} manifest: {', '.join(missing)}"
            )
        if not selected:
            raise ValueError("groups must not be empty")
        return selected

    def _load_shards(
        self,
        manifest_groups: Mapping[str, Any],
        groups: Sequence[str],
    ) -> list[PackedShard]:
        result: list[PackedShard] = []
        for group in groups:
            group_value = _require_mapping(
                manifest_groups[group], f"manifest group {group!r}"
            )
            raw_shards = group_value.get("shards")
            if not isinstance(raw_shards, list):
                raise ValueError(f"manifest group {group!r} has no shard list")
            group_tokens = 0
            group_documents = 0
            for expected_index, raw_shard in enumerate(raw_shards):
                shard = _require_mapping(
                    raw_shard, f"manifest group {group!r} shard {expected_index}"
                )
                try:
                    index = int(shard["index"])
                    tokens = int(shard["tokens"])
                    documents = int(shard["documents"])
                    manifest_bin_bytes = int(shard["bin_bytes"])
                    manifest_idx_bytes = int(shard["idx_bytes"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"manifest group {group!r} has invalid shard metadata"
                    ) from error
                if index != expected_index:
                    raise ValueError(f"manifest group {group!r} shard indexes are not contiguous")
                if tokens <= 0 or documents <= 0:
                    raise ValueError(f"manifest group {group!r} contains an empty shard")
                token_path = _safe_dataset_path(self.root, shard.get("bin"), "token shard")
                index_path = _safe_dataset_path(self.root, shard.get("idx"), "index shard")
                if not token_path.is_file() or not index_path.is_file():
                    raise FileNotFoundError(
                        f"packed shard is missing: {token_path} or {index_path}"
                    )
                expected_bin_bytes = tokens * TOKEN_DTYPE.itemsize
                expected_idx_bytes = documents * INDEX_RECORD_BYTES
                if (
                    manifest_bin_bytes != expected_bin_bytes
                    or token_path.stat().st_size != expected_bin_bytes
                ):
                    raise ValueError(f"packed token shard size is invalid: {token_path}")
                if (
                    manifest_idx_bytes != expected_idx_bytes
                    or index_path.stat().st_size != expected_idx_bytes
                ):
                    raise ValueError(f"packed index shard size is invalid: {index_path}")
                windows = max(0, (tokens - 1) // self.sequence_length)
                result.append(
                    PackedShard(
                        group=group,
                        index=index,
                        token_path=token_path,
                        index_path=index_path,
                        tokens=tokens,
                        documents=documents,
                        token_sha256=(
                            str(shard["bin_sha256"])
                            if shard.get("bin_sha256") is not None
                            else None
                        ),
                        index_sha256=(
                            str(shard["idx_sha256"])
                            if shard.get("idx_sha256") is not None
                            else None
                        ),
                        windows=windows,
                    )
                )
                group_tokens += tokens
                group_documents += documents
            if group_tokens != int(group_value.get("tokens", -1)):
                raise ValueError(f"manifest group {group!r} token total does not match shards")
            if group_documents != int(group_value.get("documents", -1)):
                raise ValueError(
                    f"manifest group {group!r} document total does not match shards"
                )
        return result

    def __len__(self) -> int:
        return self.total_windows

    def _memmap(self, shard_index: int) -> np.memmap:
        tokens = self._memmaps.pop(shard_index, None)
        if tokens is None:
            shard = self.shards[shard_index]
            tokens = np.memmap(shard.token_path, mode="r", dtype=TOKEN_DTYPE)
        self._memmaps[shard_index] = tokens
        while len(self._memmaps) > self.mmap_cache_size:
            self._memmaps.popitem(last=False)
        return tokens

    def __getitem__(self, index: int) -> Tensor:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self._window_ends, index)
        previous_end = self._window_ends[shard_index - 1] if shard_index else 0
        local_window = index - previous_end
        start = local_window * self.sequence_length
        stop = start + self.sequence_length + 1
        values = np.array(
            self._memmap(shard_index)[start:stop], dtype=np.int64, copy=True
        )
        if values.size != self.sequence_length + 1:
            raise RuntimeError("packed window unexpectedly crosses a shard boundary")
        if self.validate_tokens_on_read and values.size:
            maximum = int(values.max())
            if maximum >= self.vocab_size:
                raise ValueError(
                    f"token ID {maximum} is outside vocabulary size {self.vocab_size}"
                )
        return torch.from_numpy(values)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_memmaps"] = OrderedDict()
        return state

    def summary(self) -> dict[str, object]:
        group_windows: dict[str, int] = {group: 0 for group in self.groups}
        group_tokens: dict[str, int] = {group: 0 for group in self.groups}
        for shard in self.all_shards:
            group_windows[shard.group] += shard.windows
            group_tokens[shard.group] += shard.tokens
        return {
            "root": str(self.root),
            "split": self.split,
            "sequence_length": self.sequence_length,
            "samples": len(self),
            "usable_training_tokens": len(self) * self.sequence_length,
            "source_tokens": self.total_tokens,
            "groups": {
                group: {
                    "tokens": group_tokens[group],
                    "samples": group_windows[group],
                }
                for group in self.groups
            },
        }

    def verify_checksums(self) -> None:
        """Perform the expensive full-file checksum verification on all shards."""

        for shard in self.all_shards:
            if shard.token_sha256 and _sha256(shard.token_path) != shard.token_sha256:
                raise ValueError(f"packed token checksum mismatch: {shard.token_path}")
            if shard.index_sha256 and _sha256(shard.index_path) != shard.index_sha256:
                raise ValueError(f"packed index checksum mismatch: {shard.index_path}")

    def validate_all_token_ids(self, *, chunk_tokens: int = 10_000_000) -> None:
        """Scan every selected token shard and reject IDs outside the vocabulary."""

        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be greater than zero")
        for shard in self.all_shards:
            tokens = np.memmap(shard.token_path, mode="r", dtype=TOKEN_DTYPE)
            for start in range(0, shard.tokens, chunk_tokens):
                chunk = tokens[start : start + chunk_tokens]
                if chunk.size and int(chunk.max()) >= self.vocab_size:
                    raise ValueError(
                        f"token ID {int(chunk.max())} is outside vocabulary size "
                        f"{self.vocab_size}: {shard.token_path}"
                    )


class CausalLMCollator:
    """Stack ``S+1`` token windows and make shifted causal-LM tensors."""

    def __call__(self, examples: Iterable[Tensor]) -> dict[str, Tensor]:
        values = list(examples)
        if not values:
            raise ValueError("cannot collate an empty batch")
        lengths = {int(value.numel()) for value in values}
        if len(lengths) != 1 or next(iter(lengths)) < 2:
            raise ValueError("packed examples must have one common length of at least two")
        tokens = torch.stack(values, dim=0)
        return {
            "input_ids": tokens[:, :-1].contiguous(),
            "labels": tokens[:, 1:].contiguous(),
        }


def build_packed_dataloader(
    dataset: PackedTokenDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
    num_workers: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = True,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> DataLoader[dict[str, Tensor]]:
    """Create a deterministic single-process or distributed packed DataLoader."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if prefetch_factor <= 0:
        raise ValueError("prefetch_factor must be greater than zero")

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if world_size is None:
        world_size = torch.distributed.get_world_size() if distributed else 1
    if rank is None:
        rank = torch.distributed.get_rank() if distributed else 0
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("rank/world_size are invalid")

    # Use DistributedSampler even with one process so every run can reconstruct
    # an epoch's order from only ``seed`` and ``epoch``.
    sampler: DistributedSampler[Tensor] = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, object] = {}
    if num_workers:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=CausalLMCollator(),
        drop_last=drop_last,
        pin_memory=pin_memory,
        generator=generator,
        **kwargs,
    )
