"""Read-only, resumable document-length audit of DMT packed dataset indexes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = PROJECT_ROOT / "training/pretraining_64b_32k_plan.json"
DEFAULT_LENGTHS = (4096, 8192, 16384, 32768)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _path(root: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError("manifest shard paths must be strings")
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"unsafe shard path: {value!r}")
    resolved = (root / relative).resolve()
    if root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"missing or unsafe shard path: {value!r}")
    return resolved


def _fingerprint(token_path: Path, index_path: Path) -> dict:
    def stat(path):
        info = path.stat()
        return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}

    return {"bin": stat(token_path), "idx": stat(index_path)}


def _empty_stats(lengths: tuple[int, ...]) -> dict:
    return {
        "documents": 0, "source_tokens": 0, "max_document_tokens": 0,
        "contexts": {
            str(length): {"eligible_documents": 0, "eligible_tokens": 0,
                          "document_windows": 0, "document_target_tokens": 0,
                          "stream_windows": 0}
            for length in lengths
        },
    }


def _add_stats(destination: dict, value: dict) -> None:
    for key in ("documents", "source_tokens"):
        destination[key] += value[key]
    destination["max_document_tokens"] = max(destination["max_document_tokens"], value["max_document_tokens"])
    for length, fields in destination["contexts"].items():
        for key in fields:
            fields[key] += value["contexts"][length][key]


def _scan_index(
    path: Path, *, documents: int, tokens: int, lengths: tuple[int, ...],
    chunk_records: int, progress: Callable[[dict], None] | None,
) -> dict:
    import numpy as np

    dtype = np.dtype([("offset", "<u8"), ("length", "<u4"), ("flags", "<u4")])
    result = _empty_stats(lengths)
    digest = hashlib.sha256()
    previous_end = 0
    started = time.monotonic()
    last_log = started
    with path.open("rb") as source:
        for start in range(0, documents, chunk_records):
            count = min(chunk_records, documents - start)
            block = source.read(count * 16)
            if len(block) != count * 16:
                raise ValueError(f"truncated document index: {path}")
            digest.update(block)
            records = np.frombuffer(block, dtype=dtype)
            offsets = records["offset"]
            sizes = records["length"].astype(np.uint64)
            if np.any(sizes == 0) or np.any(records["flags"] != 0):
                raise ValueError(f"zero-length document or unsupported flags in {path}")
            # Check bounds before addition/subtraction to reject corrupt uint64 offsets.
            if np.any(offsets > tokens) or np.any(sizes > tokens - offsets):
                raise ValueError(f"document extends past the token shard in {path}")
            ends = offsets + sizes
            if int(offsets[0]) != previous_end or np.any(offsets[1:] != ends[:-1]):
                raise ValueError(f"document index has a gap or overlap in {path}")
            previous_end = int(ends[-1])
            result["documents"] += count
            result["source_tokens"] += int(sizes.sum(dtype=np.uint64))
            result["max_document_tokens"] = max(result["max_document_tokens"], int(sizes.max()))
            for length in lengths:
                eligible = sizes >= length + 1
                windows = int(((sizes - 1) // length).sum(dtype=np.uint64))
                stats = result["contexts"][str(length)]
                stats["eligible_documents"] += int(np.count_nonzero(eligible))
                stats["eligible_tokens"] += int(sizes[eligible].sum(dtype=np.uint64))
                stats["document_windows"] += windows
                stats["document_target_tokens"] += windows * length
            now = time.monotonic()
            if progress and now - last_log >= 10:
                progress({"event": "audit_progress", "idx": str(path),
                          "documents_done": start + count, "documents_total": documents,
                          "elapsed_seconds": now - started})
                last_log = now
        if source.read(1):
            raise ValueError(f"extra records in document index: {path}")
    if previous_end != tokens or result["source_tokens"] != tokens:
        raise ValueError(f"document index does not cover the token shard in {path}")
    for length in lengths:
        result["contexts"][str(length)]["stream_windows"] = max(0, (tokens - 1) // length)
    result["index_sha256"] = digest.hexdigest()
    result["scan_seconds"] = time.monotonic() - started
    return result


def _audit_dataset(
    dataset_root: Path, output_dir: Path, *, lengths=DEFAULT_LENGTHS,
    splits=("train", "validation"), groups=None, resume=False, chunk_records=250_000,
    expected_manifest_sha256=None, expected_tokenizer_sha256=None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Validate indexes and count non-overlapping windows within real documents.

    Token files are stat'ed, never scanned. Complete shard receipts are reused on
    resume only with the same manifest/settings and unchanged file size/mtime.
    """
    lengths = tuple(sorted(set(lengths)))
    if not lengths or any(type(x) is not int or x <= 0 for x in lengths):
        raise ValueError("context lengths must be positive integers")
    _integer(chunk_records, "chunk_records", minimum=1)
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits) or set(splits) - {"train", "validation"}:
        raise ValueError("splits must be distinct train/validation names")
    root, output = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("audit output must be separate from the packed dataset")
    manifest_path = root / "manifest.json"
    manifest_sha = file_hash(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("format"), manifest.get("version"), manifest.get("dtype"),
        manifest.get("byte_order"), manifest.get("completed")) != (
            "dmt-token-stream", 1, "uint32", "little", True):
        raise ValueError("expected a complete DMT packed dataset v1")
    if expected_manifest_sha256 and expected_manifest_sha256 != manifest_sha:
        raise ValueError("dataset manifest does not match the frozen design")
    tokenizer = manifest.get("tokenizer", {})
    vocab = _integer(tokenizer.get("vocab_size"), "tokenizer vocabulary", minimum=1)
    eot = _integer(tokenizer.get("end_of_text_id"), "tokenizer EOT")
    if eot >= vocab or (expected_tokenizer_sha256 and tokenizer.get("sha256") != expected_tokenizer_sha256):
        raise ValueError("dataset tokenizer does not match the expected tokenizer")
    requested = None if groups is None else tuple(groups)
    if requested is not None and (not requested or len(set(requested)) != len(requested)):
        raise ValueError("groups must be nonempty and distinct")
    identity = {
        "manifest_sha256": manifest_sha, "tokenizer": tokenizer,
        "lengths": list(lengths), "splits": list(splits),
        "groups": None if requested is None else list(requested),
        "algorithm": "document-contained-nonoverlapping-v1",
    }
    output.mkdir(parents=True, exist_ok=True)
    state_path, report_path = output / "audit-state.json", output / "long_documents.json"
    if (state_path.exists() or report_path.exists()) and not resume:
        raise FileExistsError("audit output exists; use --resume or a new output directory")
    state = {"format": "dmt-document-audit-state", "version": 1, "identity": identity, "shards": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if (state.get("format"), state.get("version"), state.get("identity")) != (
            "dmt-document-audit-state", 1, identity):
            raise ValueError("audit resume settings/manifest do not match")
    started = time.monotonic()
    report = {
        "format": "dmt-long-document-audit", "version": 1, "status": "complete",
        "dataset_root": str(root), "identity": identity, "splits": {},
        "verification": {"token_file_sizes": True, "index_structure": True,
                         "index_checksums_verified": 0, "indexes_without_manifest_checksum": 0,
                         "bin_content_scanned": False, "eot_tokens_checked": False},
        "shards_scanned": 0, "shards_reused": 0,
    }
    if progress:
        progress({"event": "audit_start", "dataset_root": str(root), "lengths": list(lengths)})
    for split in splits:
        split_meta = manifest.get("splits", {}).get(split, {})
        available = split_meta.get("groups", {})
        if not isinstance(available, dict) or not available:
            raise ValueError(f"missing manifest groups for {split}")
        if sum(_integer(g.get("tokens"), "group tokens") for g in available.values()) != split_meta.get("tokens"):
            raise ValueError(f"manifest {split} token totals do not match")
        if sum(_integer(g.get("documents"), "group documents") for g in available.values()) != split_meta.get("documents"):
            raise ValueError(f"manifest {split} document totals do not match")
        selected = list(available) if requested is None else list(requested)
        missing = set(selected) - set(available)
        if missing:
            raise ValueError(f"unknown {split} groups: {sorted(missing)}")
        split_stats = _empty_stats(lengths)
        split_stats["groups"] = {}
        for group in selected:
            meta = available[group]
            shards = meta.get("shards", [])
            if not isinstance(shards, list) or not shards:
                raise ValueError(f"missing shards for {split}/{group}")
            group_stats = _empty_stats(lengths)
            for number, shard in enumerate(shards):
                if shard.get("index") != number:
                    raise ValueError(f"non-contiguous shard indexes for {split}/{group}")
                tokens = _integer(shard.get("tokens"), "shard tokens", minimum=1)
                documents = _integer(shard.get("documents"), "shard documents", minimum=1)
                token_path, index_path = _path(root, shard.get("bin")), _path(root, shard.get("idx"))
                fingerprint = _fingerprint(token_path, index_path)
                if (shard.get("bin_bytes") != tokens * 4 or fingerprint["bin"]["bytes"] != tokens * 4
                    or shard.get("idx_bytes") != documents * 16 or fingerprint["idx"]["bytes"] != documents * 16):
                    raise ValueError(f"invalid shard byte sizes for {index_path}")
                key = f"{split}/{group}/{number}"
                cached = state["shards"].get(key)
                if cached:
                    if cached["files"] != fingerprint:
                        raise ValueError(f"audited shard changed; use a new output directory: {index_path}")
                    stats = cached["stats"]
                    report["shards_reused"] += 1
                else:
                    if progress:
                        progress({"event": "audit_shard_start", "split": split, "group": group,
                                  "shard": number, "shards_in_group": len(shards), "documents": documents})
                    stats = _scan_index(index_path, documents=documents, tokens=tokens,
                                        lengths=lengths, chunk_records=chunk_records, progress=progress)
                    if _fingerprint(token_path, index_path) != fingerprint:
                        raise ValueError(f"shard changed while auditing: {index_path}")
                    expected_sha = shard.get("idx_sha256")
                    if expected_sha and stats["index_sha256"] != expected_sha:
                        raise ValueError(f"index checksum mismatch: {index_path}")
                    state["shards"][key] = {"files": fingerprint, "stats": stats}
                    write_json(state_path, state)
                    report["shards_scanned"] += 1
                if shard.get("idx_sha256"):
                    report["verification"]["index_checksums_verified"] += 1
                else:
                    report["verification"]["indexes_without_manifest_checksum"] += 1
                _add_stats(group_stats, stats)
                if progress:
                    progress({"event": "audit_shard_done", "split": split, "group": group,
                              "shard": number, "reused": bool(cached), "documents": stats["documents"],
                              "max_document_tokens": stats["max_document_tokens"]})
            if group_stats["documents"] != meta.get("documents") or group_stats["source_tokens"] != meta.get("tokens"):
                raise ValueError(f"manifest shard totals do not match {split}/{group}")
            split_stats["groups"][group] = group_stats
            _add_stats(split_stats, group_stats)
        report["splits"][split] = split_stats
    if file_hash(manifest_path) != manifest_sha:
        raise ValueError("manifest changed while auditing")
    report["invocation_elapsed_seconds"] = time.monotonic() - started
    write_json(report_path, report)
    if progress:
        progress({"event": "audit_complete", "output": str(report_path),
                  "shards_scanned": report["shards_scanned"], "shards_reused": report["shards_reused"]})
    return report


def audit_dataset(dataset_root: Path, output_dir: Path, **options) -> dict:
    """Run one read-only audit writer; reject concurrent use of its output."""
    import fcntl

    root, output = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("audit output must be separate from the packed dataset")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "audit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another audit owns this output directory") from error
        return _audit_dataset(root, output, **options)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data/corpora/packed/v1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "training/profiles/pretraining_preflight/audit")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--lengths", nargs="+", type=int, default=list(DEFAULT_LENGTHS))
    parser.add_argument("--splits", nargs="+", choices=("train", "validation"), default=["train", "validation"])
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--chunk-records", type=int, default=250_000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    audit_dataset(args.dataset_root, args.output_dir, lengths=args.lengths, splits=args.splits,
                  groups=args.groups, resume=args.resume, chunk_records=args.chunk_records,
                  expected_manifest_sha256=plan["data"]["manifest_sha256"],
                  expected_tokenizer_sha256=plan["data"]["tokenizer_sha256"],
                  progress=lambda row: print(json.dumps(row, ensure_ascii=False), flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
