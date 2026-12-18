"""Durable, quota-balanced train orders and document-contained long windows."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .data_budget import _allocate
from .long_document_audit import PROJECT_ROOT, audit_dataset, file_hash, write_json
from .main_config import load_plan


INDEX = np.dtype([("offset", "<u8"), ("length", "<u4"), ("flags", "<u4")])
LONG = np.dtype([("shard", "<u4"), ("offset", "<u8")])
ORDER_SOURCES = ("training/ordered_data.py", "training/main_config.py", "training/data_budget.py",
                 "training/long_document_audit.py")


def seed_for(seed, label):
    return seed + int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")


def capped_quota(total, weights, capacities):
    """Proportional allocation, reassigning deficits among unsaturated groups."""
    if total < 0 or total > sum(capacities.values()):
        raise ValueError("not enough distinct document windows for the requested quota")
    result = {name: 0 for name in weights}
    active = {name: weight for name, weight in weights.items() if capacities[name] > 0 and weight > 0}
    remaining = total
    while remaining:
        proposed = _allocate(remaining, active)
        saturated = [name for name, count in proposed.items() if count > capacities[name]]
        if not saturated:
            for name, count in proposed.items():
                result[name] = count
            break
        for name in saturated:
            result[name] = capacities[name]
            remaining -= capacities[name]
            del active[name]
        if remaining and not active:
            raise ValueError("no weighted groups can supply the remaining long quota")
    return result


def catalog(root, manifest, split):
    result = []
    for group, meta in sorted(manifest["splits"][split]["groups"].items()):
        for shard in meta["shards"]:
            row = {**shard, "group": group}
            row["files"] = {}
            for key in ("bin", "idx"):
                path = (root / shard[key]).resolve()
                if root not in path.parents or not path.is_file():
                    raise ValueError("unsafe or missing packed shard")
                stat = path.stat()
                row["files"][key] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            result.append(row)
    return result


def _save_array(directory, name, array, kind, **extra):
    destination = directory / f"{name}.order"
    temporary = destination.with_suffix(".order.part")
    try:
        with temporary.open("wb") as output:
            array.tofile(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": destination.name, "sha256": file_hash(destination), "count": len(array),
            "bytes": destination.stat().st_size, "kind": kind, **extra}


def _load_array(directory, receipt):
    name = receipt["path"]
    if Path(name).name != name:
        raise ValueError("unsafe order filename")
    path = directory / name
    dtype = LONG if receipt["kind"] == "document" else np.dtype("<u4")
    if (path.stat().st_size != receipt["count"] * dtype.itemsize
            or path.stat().st_size != receipt["bytes"] or file_hash(path) != receipt["sha256"]):
        raise ValueError(f"order is missing or corrupt: {path}")
    return np.memmap(path, mode="r", dtype=dtype) if receipt["count"] else np.empty(0, dtype=dtype)


def _map_long_windows(root, shards, lengths, selections):
    """Map sorted group window ordinals in one chunked index pass per shard."""
    result = {length: np.empty(sum(len(x) for x in selections[length].values()), dtype=LONG)
              for length in lengths}
    destinations = {length: {} for length in lengths}
    for length in lengths:
        start = 0
        for group in sorted(selections[length]):
            destinations[length][group] = start
            start += len(selections[length][group])
    seen = {length: {group: 0 for group in selections[length]} for length in lengths}
    written = {length: 0 for length in lengths}
    for shard_index, shard in enumerate(shards):
        group = shard["group"]
        print(json.dumps({"event": "order_index", "group": group, "shard": shard["index"]}), flush=True)
        with (root / shard["idx"]).open("rb") as source:
            for start in range(0, shard["documents"], 250_000):
                count = min(250_000, shard["documents"] - start)
                block = source.read(count * INDEX.itemsize)
                if len(block) != count * INDEX.itemsize:
                    raise ValueError("index changed during order generation")
                records = np.frombuffer(block, dtype=INDEX)
                for length in lengths:
                    targets = selections[length][group]
                    sizes = (records["length"].astype(np.uint64) - 1) // length
                    cumulative = sizes.cumsum(dtype=np.uint64)
                    before = seen[length][group]
                    after = before + int(cumulative[-1])
                    lo, hi = np.searchsorted(targets, (before, after))
                    selected = targets[lo:hi] - before
                    if len(selected):
                        document = np.searchsorted(cumulative, selected, side="right")
                        previous = np.where(document > 0, cumulative[np.maximum(document - 1, 0)], 0)
                        offsets = records["offset"][document] + (selected - previous) * length
                        dest = destinations[length][group] + lo
                        result[length]["shard"][dest:dest + len(selected)] = shard_index
                        result[length]["offset"][dest:dest + len(selected)] = offsets
                        written[length] += len(selected)
                    seen[length][group] = after
    if any(written[length] != len(result[length]) for length in lengths):
        raise ValueError("long window selection exceeds audited index capacity")
    return result, destinations


def prepare_main(config, *, resume=False):
    plan, reference, family = load_plan(config)
    if not plan["budget"]["planned_tokens"]:
        return {"status": "disabled", "plan": plan}
    root, output = Path(config.dataset_root).resolve(), Path(config.prepared_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another preparation owns this directory") from error
        path = root / "manifest.json"
        if file_hash(path) != plan["data"]["manifest_sha256"]:
            raise ValueError("dataset manifest differs from the frozen design")
        manifest = json.loads(path.read_text())
        tokenizer_path = Path(manifest["tokenizer"]["path"]).resolve()
        if file_hash(tokenizer_path) != plan["data"]["tokenizer_sha256"]:
            raise ValueError("tokenizer file differs from the frozen design")
        identity = {"plan": plan, "manifest_sha256": file_hash(path), "seed": config.seed,
                    "validation_seed": config.validation_seed,
                    "eval_tokens": config.eval_tokens, "group_eval_tokens": config.group_eval_tokens,
                    "long_eval_tokens": config.long_eval_tokens,
                    "sources": {n: file_hash(PROJECT_ROOT / n) for n in ORDER_SOURCES}}
        state_path = output / "orders.json"
        if state_path.exists():
            if not resume:
                raise FileExistsError("prepared orders exist; use prepare --resume or a new prepared root")
            saved = json.loads(state_path.read_text())
            if saved.get("identity") != identity:
                raise ValueError("prepared plan/data/options/code differ; use a new prepared root")
            if saved.get("status") == "complete":
                for receipt in saved["orders"].values():
                    _load_array(output, receipt)
                _verify_catalog(root, saved["catalog"])
                print("prepared orders verified and reused", flush=True)
                return saved
        state = {"format": "dmt-pretraining-orders", "version": 1, "identity": identity,
                 "status": "building", "orders": {}, "catalog": {}}
        write_json(state_path, state)
        lengths = [s["sequence_length"] for s in plan["stages"]]
        audit = audit_dataset(root, output / "audit", lengths=lengths, resume=resume,
                              expected_manifest_sha256=identity["manifest_sha256"],
                              expected_tokenizer_sha256=plan["data"]["tokenizer_sha256"],
                              progress=lambda row: print(json.dumps(row), flush=True))
        state["catalog"] = {split: catalog(root, manifest, split) for split in ("train", "validation")}
        state["tokenizer"] = manifest["tokenizer"]
        if audit["splits"]["train"]["source_tokens"] != plan["data"]["source_train_tokens"]:
            raise ValueError("train pool token count differs from the frozen design")
        if manifest["tokenizer"]["vocab_size"] != family.vocab_size:
            raise ValueError("model and dataset vocabularies differ")
        groups = plan["data"]["groups"]
        if set(groups) != set(audit["splits"]["train"]["groups"]):
            raise ValueError("design groups differ from the actual train groups")
        base = plan["stages"][0]
        length = base["sequence_length"]
        group_starts, current = {}, 0
        for group, meta in sorted(groups.items()):
            actual = audit["splits"]["train"]["groups"][group]["contexts"][str(length)]["stream_windows"]
            if actual != meta["source_4k_windows"]:
                raise ValueError(f"source window count differs for {group}")
            group_starts[group] = current
            current += actual
        if current >= 2**32:
            raise ValueError("v1 orders require fewer than 2**32 base windows")
        arrays = {name: [] for name in ("base4k", "short4k")}
        for group, meta in sorted(groups.items()):
            first, second = meta["base4k_target_windows"], meta["extension_short_target_windows"]
            if first + second > meta["source_4k_windows"]:
                raise ValueError(f"base/short group quota exceeds capacity: {group}")
            rng = np.random.default_rng(seed_for(config.seed, f"base:{group}"))
            # Only one group's full permutation is resident at a time.
            selected = rng.permutation(meta["source_4k_windows"])[:first + second].astype("<u4")
            selected += group_starts[group]
            arrays["base4k"].append(selected[:first].copy())
            arrays["short4k"].append(selected[first:].copy())
        for name, values in arrays.items():
            array = np.concatenate(values)
            np.random.default_rng(seed_for(config.seed, name)).shuffle(array)
            state["orders"][name] = _save_array(output, name, array, "stream", sequence_length=length)
        weights = {g: v["source_4k_windows"] for g, v in groups.items()}
        selections = {}
        quotas = {}
        for stage in plan["stages"][1:]:
            size = stage["sequence_length"]
            available = {g: audit["splits"]["train"]["groups"][g]["contexts"][str(size)]["document_windows"] for g in groups}
            needed = stage["long_channel_tokens"] // size
            allocated = capped_quota(needed, weights, available)
            preferred = _allocate(needed, weights)
            quotas[str(size)] = {g: {"available": available[g], "preferred": preferred[g], "allocated": allocated[g]}
                                 for g in groups}
            selections[size] = {g: np.sort(np.random.default_rng(seed_for(config.seed, f"long:{size}:{g}")).choice(
                available[g], size=allocated[g], replace=False).astype(np.uint64)) for g in groups}
        mapped, _ = _map_long_windows(root, state["catalog"]["train"], lengths[1:], selections)
        for size, array in mapped.items():
            np.random.default_rng(seed_for(config.seed, f"long:{size}")).shuffle(array)
            name = f"long{size}"
            state["orders"][name] = _save_array(output, name, array, "document", sequence_length=size)
        state["long_quotas"] = quotas
        # Validation IDs are unique, fixed, and capped by actual group capacity.
        state["evaluation"] = {}
        val_groups = audit["splits"]["validation"]["groups"]
        val_starts, current = {}, 0
        for group in sorted(groups):
            count = val_groups[group]["contexts"][str(length)]["stream_windows"]
            val_starts[group] = (current, count)
            current += count
        def ids(count, cap, label):
            n = min(count, cap)
            return np.random.default_rng(seed_for(config.validation_seed, label)).choice(count, n, replace=False).tolist()
        state["evaluation"]["base4k"] = {
            "overall": ids(current, config.eval_tokens // length, "eval4k"),
            "groups": {g: [start + i for i in ids(count, config.group_eval_tokens // length, f"eval4k:{g}")]
                       for g, (start, count) in val_starts.items()}}
        val_selections = {size: {g: np.arange(val_groups[g]["contexts"][str(size)]["document_windows"], dtype=np.uint64)
                                 for g in groups} for size in lengths[1:]}
        mapped, starts = _map_long_windows(root, state["catalog"]["validation"], lengths[1:], val_selections)
        for size, array in mapped.items():
            name = f"validation{size}"
            state["orders"][name] = _save_array(output, name, array, "document", sequence_length=size)
            state["evaluation"][name] = {
                "overall": ids(len(array), config.long_eval_tokens // size, f"eval:{size}"),
                "groups": {g: [starts[size][g] + i for i in ids(len(val_selections[size][g]),
                            config.group_eval_tokens // size, f"eval:{size}:{g}")] for g in groups}}
        if len(arrays["base4k"]) != len(groups):
            raise AssertionError("incomplete group selection")
        if state["orders"]["base4k"]["count"] * length != base["planned_tokens"]:
            raise ValueError("base group quotas do not sum to the stage budget")
        if state["orders"]["short4k"]["count"] * length != sum(s["short_channel_tokens"] for s in plan["stages"][1:]):
            raise ValueError("short group quotas do not sum to the extension budget")
        _verify_catalog(root, state["catalog"])
        state["status"] = "complete"
        write_json(state_path, state)
        print(json.dumps({"event": "orders_ready", "path": str(state_path),
                          "payload_bytes": sum(r["bytes"] for r in state["orders"].values())}), flush=True)
        return state


def _verify_catalog(root, catalogs):
    for shards in catalogs.values():
        for shard in shards:
            for key in ("bin", "idx"):
                stat = (root / shard[key]).stat()
                if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != shard["files"][key]:
                    raise ValueError(f"source shard changed after preparation: {shard[key]}")


class OrderedData:
    def __init__(self, config):
        from .data import PackedTokenDataset

        self.config = config
        self.plan, _, _ = load_plan(config)
        self.root = Path(config.dataset_root).resolve()
        self.directory = Path(config.prepared_root).resolve()
        self.state = json.loads((self.directory / "orders.json").read_text())
        if (self.state.get("format"), self.state.get("version"), self.state.get("status")) != (
                "dmt-pretraining-orders", 1, "complete"):
            raise ValueError("prepared orders are incomplete or unsupported")
        identity = self.state["identity"]
        if (identity["plan"] != self.plan or identity["seed"] != config.seed
                or identity["validation_seed"] != config.validation_seed
                or identity["manifest_sha256"] != file_hash(self.root / "manifest.json")
                or identity["sources"] != {n: file_hash(PROJECT_ROOT / n) for n in ORDER_SOURCES}):
            raise ValueError("prepared data identity differs from the run")
        for key in ("eval_tokens", "group_eval_tokens", "long_eval_tokens"):
            if identity[key] != getattr(config, key):
                raise ValueError("prepared validation cap differs from the run")
        _verify_catalog(self.root, self.state["catalog"])
        if file_hash(Path(self.state["tokenizer"]["path"])) != self.state["tokenizer"]["sha256"]:
            raise ValueError("tokenizer changed after order preparation")
        self.order_sha256 = file_hash(self.directory / "orders.json")
        self.orders = {name: _load_array(self.directory, receipt) for name, receipt in self.state["orders"].items()}
        expected = expected_cursors(self.plan, self.plan["budget"]["total_updates"])
        for name, count in expected.items():
            receipt = self.state["orders"][name]
            length = self.plan["stages"][0]["sequence_length"] if name in {"base4k", "short4k"} else int(name[4:])
            kind = "stream" if name in {"base4k", "short4k"} else "document"
            if receipt["count"] != count or receipt["sequence_length"] != length or receipt["kind"] != kind:
                raise ValueError("prepared channel count/context/type differs from the run")
        self.datasets = {split: PackedTokenDataset(self.root, split=split,
            sequence_length=self.plan["stages"][0]["sequence_length"], groups=sorted(self.plan["data"]["groups"]),
            expected_tokenizer_sha256=self.plan["data"]["tokenizer_sha256"])
            for split in ("train", "validation")}
        self.maps = OrderedDict()

    def _document(self, name, index):
        split = "validation" if name.startswith("validation") else "train"
        record = self.orders[name][index]
        shard_index, offset = int(record["shard"]), int(record["offset"])
        key = (split, shard_index)
        values = self.maps.pop(key, None)
        shard = self.state["catalog"][split][shard_index]
        if values is None:
            values = np.memmap(self.root / shard["bin"], mode="r", dtype="<u4")
        self.maps[key] = values
        while len(self.maps) > 32:
            self.maps.popitem(last=False)
        length = self.state["orders"][name]["sequence_length"]
        result = np.array(values[offset:offset + length + 1], dtype=np.int64, copy=True)
        if len(result) != length + 1 or result.max() >= self.state["tokenizer"]["vocab_size"]:
            raise ValueError("invalid token data in a prepared document window")
        import torch
        return torch.from_numpy(result)

    def batch(self, name, start, count, device):
        if not 0 <= start <= len(self.orders[name]) - count or count <= 0:
            raise ValueError(f"order exhausted or invalid cursor for {name}")
        return self.examples(name, range(start, start + count), device)

    def examples(self, name, indices, device):
        import torch
        if name in {"base4k", "short4k"}:
            samples = [self.datasets["train"][int(self.orders[name][i])] for i in indices]
        elif name == "eval4k":
            samples = [self.datasets["validation"][int(i)] for i in indices]
        else:
            samples = [self._document(name, int(i)) for i in indices]
        tokens = torch.stack(samples).to(device=device)
        return tokens[:, :-1], tokens[:, 1:]

    def cursors(self):
        return {name: 0 for name in self.orders if not name.startswith("validation")}


def expected_cursors(plan, completed_updates):
    if type(completed_updates) is not int or not 0 <= completed_updates <= plan["budget"]["total_updates"]:
        raise ValueError("invalid global update cursor")
    result = {"base4k": 0, "short4k": 0,
              **{f"long{s['sequence_length']}": 0 for s in plan["stages"][1:]}}
    remaining = completed_updates
    for index, stage in enumerate(plan["stages"]):
        updates = min(remaining, stage["updates"])
        if index == 0:
            result["base4k"] += updates * 4 * stage["long_micro_batch_size"]
        else:
            result[f"long{stage['sequence_length']}"] += updates * 3 * stage["long_micro_batch_size"]
            result["short4k"] += updates * stage["short_micro_batch_size"]
        remaining -= updates
    if remaining < 0 or remaining:
        raise ValueError("invalid global update cursor")
    return result
