"""Stream UTF-8 documents into the existing DMT token stream v1 format."""

import gzip
import hashlib
import json
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from .long_document_audit import file_hash, write_json


def sources(path):
    """Use the first subdirectory as the group. Direct files share 'default'."""
    groups = {}
    for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if file.is_file() and file.name.endswith((".txt", ".jsonl", ".txt.gz", ".jsonl.gz")):
            group = file.relative_to(path).parts[0] if file.parent != path and path.is_dir() else "default"
            groups.setdefault(group, []).append(file)
    if not groups:
        raise ValueError(f"No .txt or .jsonl sources under {path}")
    return groups


def documents(files, field):
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                if path.name.endswith((".jsonl", ".jsonl.gz")):
                    try:
                        text = json.loads(text)[field]
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ValueError(f"{path}:{line}: expected JSON object with {field!r}") from exc
                    if not isinstance(text, str):
                        raise ValueError(f"{path}:{line}: {field!r} must be a string")
                else:
                    text = text.rstrip("\r\n")
                if text.strip():
                    yield text


def encoded(texts, tokenizer, eot, vocab):
    def batch_ids(batch):
        for item in tokenizer.encode_batch(batch, add_special_tokens=False):
            ids = item.ids
            if not ids:
                raise ValueError("Document produced no tokens")
            if max(ids) >= vocab or eot in ids:
                raise ValueError("Out-of-range token or literal EOT inside document")
            ids.append(eot)
            yield np.asarray(ids, dtype="<u4")

    batch, chars = [], 0
    for text in texts:
        batch.append(text)
        chars += len(text)
        if len(batch) >= 256 or chars >= 1_000_000:
            yield from batch_ids(batch)
            batch, chars = [], 0
    if batch:
        yield from batch_ids(batch)


def totals(rows):
    return {key: sum(row[key] for row in rows) for key in ("tokens", "documents")}


def pack_group(root, folder, arrays, limit):
    folder.mkdir(parents=True)
    shards = []
    with ExitStack() as stack:
        count = 0
        for array in arrays:
            if count and count + len(array) > limit:
                row["bin_sha256"] = digest.hexdigest()
                stack.close()
                count = 0
            if not count:
                stem = folder / f"shard-{len(shards):06d}"
                binary, index = stem.with_suffix(".bin"), stem.with_suffix(".idx")
                row = dict(index=len(shards), bin=str(binary.relative_to(root)), idx=str(index.relative_to(root)),
                           tokens=0, documents=0)
                shards.append(row)
                tokens = stack.enter_context(binary.open("xb"))
                records = stack.enter_context(index.open("xb"))
                digest = hashlib.sha256()
            records.write(struct.pack("<QII", count, len(array), 0))
            tokens.write(array)
            digest.update(array)
            count += len(array)
            row.update(tokens=count, documents=row["documents"] + 1)
        if count:
            row["bin_sha256"] = digest.hexdigest()
    if not shards:
        raise ValueError(f"No nonempty documents for {folder.relative_to(root)}")
    for row in shards:
        row.update(bin_bytes=row["tokens"] * 4, idx_bytes=row["documents"] * 16,
                   idx_sha256=file_hash(root / row["idx"]))
    return dict(shards=shards, **totals(shards))


def pack(train, validation, tokenizer, output, *, field="text", shard_tokens=100_000_000,
         eot_token="<|end_of_text|>"):
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be positive")
    inputs = {"train": sources(train), "validation": sources(validation)}
    if inputs["train"].keys() != inputs["validation"].keys():
        raise ValueError("train and validation must have matching group names")
    seen = set()
    for groups in inputs.values():
        for files in groups.values():
            for path in files:
                stat = path.stat()
                identity = stat.st_dev, stat.st_ino
                if identity in seen:
                    raise ValueError(f"Repeated input file: {path}")
                seen.add(identity)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        copy = root / "tokenizer.json"
        shutil.copyfile(tokenizer, copy)
        try:
            tok = Tokenizer.from_file(str(copy))
        except Exception as exc:
            raise ValueError(f"Cannot load tokenizer JSON: {tokenizer}") from exc
        tok.no_truncation()
        tok.no_padding()
        vocab, eot = tok.get_vocab_size(), tok.token_to_id(eot_token)
        if set(tok.get_vocab().values()) != set(range(vocab)):
            raise ValueError("Tokenizer IDs must be contiguous starting at zero")
        if eot is None or eot >= vocab:
            raise ValueError(f"Missing or invalid EOT token {eot_token!r}")
        info = dict(path=str(output / copy.name), vocab_size=vocab, end_of_text_id=eot, sha256=file_hash(copy))
        splits = {}
        for split, groups in inputs.items():
            packed = {}
            for name, files in groups.items():
                arrays = encoded(documents(files, field), tok, eot, vocab)
                packed[name] = pack_group(root, root / split / name, arrays, shard_tokens)
            splits[split] = dict(groups=packed, **totals(packed.values()))
        write_json(root / "manifest.json", dict(format="dmt-token-stream", version=1, completed=True,
                   dtype="uint32", byte_order="little", tokenizer=info, splits=splits))
        root.rename(output)
    return {name: totals(split["groups"].values()) for name, split in splits.items()}
