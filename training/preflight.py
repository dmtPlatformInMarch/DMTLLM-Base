"""Audit long documents, run isolated length profiles, and estimate the main budget."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from hparam_search.config import SearchConfig
from .profile_sources import PROFILE_SOURCES
from .config import TrainingConfig
from .data_budget import data_percent, plan_with_data_percent
from .long_document_audit import DEFAULT_PLAN, PROJECT_ROOT, audit_dataset, file_hash, write_json


DEFAULT_CONFIG = PROJECT_ROOT / "configs/exp15_b200_lse_mb8_chunk1024_pilot.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "training/profiles/pretraining_preflight"


def _emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def _positive(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


def profile_configs(plan: dict, config: TrainingConfig) -> dict[str, TrainingConfig]:
    stages = plan["stages"]
    base = stages[0]
    if (config.sequence_length != base["sequence_length"]
        or config.micro_batch_size != base["long_micro_batch_size"]
        or config.tokens_per_update != plan["budget"]["tokens_per_update"]):
        raise ValueError("reference config batch/context does not match the design")
    for key in ("loss_chunk_tokens", "attention_backend", "activation_checkpointing", "precision"):
        if getattr(config, key) != plan["model"][key]:
            raise ValueError(f"reference config {key} does not match the design")
    family = SearchConfig.from_json(Path(config.model_config)).family
    if config.width != family.target_width:
        raise ValueError("reference config must use the target model width")
    if plan["model"].get("family") is not None and family.to_dict() != plan["model"]["family"]:
        raise ValueError("reference model family differs from the design")
    optimizer_fields = {
        "learning_rate": "base_phase_peak_lr", "output_mult": "output_mult",
        "beta1": "beta1", "beta2": "beta2", "eps": "eps",
        "weight_decay": "weight_decay_matrices", "max_grad_norm": "max_grad_norm",
    }
    for field, planned in optimizer_fields.items():
        if planned in plan["optimizer"] and getattr(config, field) != plan["optimizer"][planned]:
            raise ValueError(f"reference optimizer setting differs: {field}")
    result = {}
    for stage in stages[1:]:
        length = stage["sequence_length"]
        if length > family.max_seq_len or str(length) in result:
            raise ValueError("invalid or duplicated design context length")
        candidate = replace(config, sequence_length=length,
                            micro_batch_size=stage["long_micro_batch_size"],
                            gradient_accumulation_steps=stage["gradient_accumulation_steps"])
        if candidate.tokens_per_update != config.tokens_per_update:
            raise ValueError("profile effective batch differs from the baseline")
        result[str(length)] = candidate
    return result


def _profile_valid(summary: dict, identity: dict, length: str) -> None:
    if summary.get("format") != "dmt-training-profile" or summary.get("version") != 2:
        raise ValueError("unsupported profile format")
    if summary.get("config") != identity["profile_configs"][length]:
        raise ValueError("saved profile config does not match this preflight")
    if summary.get("implementation_sha256") != identity["profile_sources"]:
        raise ValueError("saved profile implementation does not match this preflight")
    if summary.get("input_hashes") != identity["input_hashes"]:
        raise ValueError("saved profile model/base-shape hashes differ")
    if summary.get("family") != identity["family"]:
        raise ValueError("saved profile model family differs")
    if summary.get("dataset", {}).get("manifest_sha256") != identity["manifest_sha256"]:
        raise ValueError("saved profile uses a different dataset manifest")
    options = summary.get("profiling", {})
    for key in ("warmup_microbatches", "measure_microbatches", "profile_microbatches", "trace"):
        if options.get(key) != identity["profiling"][key]:
            raise ValueError(f"saved profile option differs: {key}")
    if options.get("freeze_sink") is not False or options.get("record_shapes") is not False:
        raise ValueError("profile must preserve sink gradients and disable shape retention")
    estimate = summary["estimate"]
    _positive(float(estimate["tokens_per_second"]), "profile throughput")
    _positive(float(estimate["seconds_per_update"]), "profile update time")
    if estimate["tokens_per_update"] != identity["profile_configs"][length]["sequence_length"] * (
        identity["profile_configs"][length]["micro_batch_size"] *
        identity["profile_configs"][length]["gradient_accumulation_steps"]
    ):
        raise ValueError("profile token/update counter does not match")
    measurements = summary.get("measurements", [])
    if len(measurements) != options["measure_microbatches"]:
        raise ValueError("incomplete profile measurements")
    for row in measurements:
        _positive(float(row["wall_seconds"]), "microbatch time")
        _positive(float(row["update_tail"]["wall_seconds"]), "optimizer tail time")
        if not math.isfinite(row["loss"]):
            raise ValueError("non-finite profile loss")
    expected_seconds = (
        sum(row["wall_seconds"] for row in measurements) / len(measurements)
        * identity["profile_configs"][length]["gradient_accumulation_steps"]
        + sum(row["update_tail"]["wall_seconds"] for row in measurements) / len(measurements)
    )
    if (not math.isclose(expected_seconds, estimate["seconds_per_update"], rel_tol=1e-9)
        or not math.isclose(estimate["tokens_per_update"] / expected_seconds,
                            estimate["tokens_per_second"], rel_tol=1e-9)):
        raise ValueError("profile throughput does not match its measured times")
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        value = summary.get("memory_without_profiler", {}).get(key)
        if value is None and summary.get("runtime", {}).get("device") == "cpu":
            continue
        if type(value) is not int or value < 0:
            raise ValueError("invalid profile peak memory")


def _report_path(output: Path, relative: str) -> Path:
    path = (output / relative).resolve()
    if Path(relative).is_absolute() or output.resolve() not in path.parents:
        raise ValueError("unsafe preflight artifact path")
    return path


def build_summary(output: Path, state: dict, plan: dict, *, available_days: float | None,
                  train_fraction: float, baseline_tps: float | None, percent=None) -> dict:
    """Build a report without packed files, Torch, or a CUDA device."""
    if available_days is not None:
        _positive(available_days, "available days")
    _positive(train_fraction, "train fraction")
    if train_fraction > 1:
        raise ValueError("train fraction must be <= 1")
    if baseline_tps is not None:
        _positive(baseline_tps, "baseline throughput")
    if percent is not None:
        plan = plan_with_data_percent(plan, percent)
    disabled = plan["budget"].get("planned_tokens") == 0
    report = {
        "format": "dmt-pretraining-preflight-summary", "version": 1,
        "status": "INCOMPLETE", "execution_ready": False,
        "audit": {"status": state.get("audit", {}).get("status", "pending")},
        "profiles": {}, "capacity": {}, "timing": None, "review_items": [],
        "data_selection": plan.get("data_selection"), "budget": plan["budget"],
        "stage_budgets": [{key: stage[key] for key in (
            "sequence_length", "planned_tokens", "long_channel_tokens", "short_channel_tokens"
        )} for stage in plan["stages"]],
        "limits": [
            "Profiles use unscaled RoPE and packed stream windows; they do not validate PI or long-context quality.",
            "Throughput is a short profiler estimate, not a measured 3-long/1-short trainer update.",
            "Index capacity does not establish document quality or language-balanced long-window quotas.",
            "A successful preflight does not implement the full main-training pipeline.",
        ],
    }
    if percent is not None:
        write_json(output / "selected_plan.json", plan)
        report["selected_plan"] = "selected_plan.json"
        selection = plan["data_selection"]
        if not disabled and not selection["base_warmup_fits"]:
            report["review_items"].append("Selected base budget does not exceed the reference warmup; revise before training.")
        if not disabled and not selection["all_context_stages_enabled"]:
            report["review_items"].append("Budget is too small to allocate an update to every context stage.")
    audit = None
    if report["audit"]["status"] == "complete":
        audit = json.loads((output / "audit/long_documents.json").read_text())
        if audit.get("identity", {}).get("manifest_sha256") != state["identity"]["manifest_sha256"]:
            raise ValueError("audit manifest differs from the run identity")
        report["audit"].update({"report": "audit/long_documents.json", "verification": audit["verification"]})
        expected_groups = set(plan["data"].get("groups", audit["splits"]["train"]["groups"]))
        if set(audit["splits"]["train"]["groups"]) != expected_groups:
            report["review_items"].append("The audit covers only a subset of the design groups.")
        base_length = plan["stages"][0]["sequence_length"]
        available_base = audit["splits"]["train"]["contexts"][str(base_length)]["stream_windows"]
        required_base = (plan["stages"][0]["planned_tokens"] + sum(
            stage["short_channel_tokens"] for stage in plan["stages"][1:]
        )) // base_length
        report["base_4k_capacity"] = {
            "stream_windows": available_base, "required_windows_with_short_channel": required_base,
            "aggregate_supply_sufficient": available_base >= required_base,
        }
        if available_base < required_base:
            report["review_items"].append("Not enough distinct 4K windows for base and short-context channels.")
    measured = {}
    runtimes = []
    for stage in plan["stages"][1:]:
        length = str(stage["sequence_length"])
        entry = state.get("profiles", {}).get(length, {"status": "pending"})
        row = {"status": entry["status"]}
        if entry["status"] == "complete":
            try:
                profile = json.loads(_report_path(output, entry["summary"]).read_text())
                _profile_valid(profile, state["identity"], length)
            except (OSError, ValueError, KeyError, TypeError) as error:
                row.update(status="invalid", error=f"{type(error).__name__}: {error}")
                report["review_items"].append(f"{length}: invalid saved profile")
            else:
                measured[length] = profile["estimate"]["tokens_per_second"]
                runtimes.append(profile["runtime"])
                row.update({"summary": entry["summary"], "estimate": profile["estimate"],
                            "memory_without_profiler": profile["memory_without_profiler"],
                            "runtime": profile["runtime"]})
        elif entry.get("error"):
            row["error"] = entry["error"]
            row["log"] = entry.get("log")
        report["profiles"][length] = row
        required = stage["long_channel_tokens"] // stage["sequence_length"]
        if audit:
            context = audit["splits"]["train"]["contexts"][length]
            eligible = context["document_windows"]
            report["capacity"][length] = {
                **context, "required_document_windows": required,
                "aggregate_supply_sufficient": eligible >= required,
                "eligible_group_count": sum(
                    g["contexts"][length]["document_windows"] > 0
                    for g in audit["splits"]["train"]["groups"].values()
                ),
            }
            if eligible < required:
                report["review_items"].append(f"{length}: not enough non-overlapping windows inside documents")
    expected_lengths = {str(stage["sequence_length"]) for stage in plan["stages"][1:]}
    profiles_complete = set(measured) == expected_lengths
    baseline_compatible = bool(runtimes) and all(
        x.get("device", "").startswith("cuda") and x.get("gpu_name") == plan["hardware"]["gpu"]
        and x.get("torch_version") == plan["hardware"]["torch_version"]
        for x in runtimes
    )
    if profiles_complete and (baseline_tps is None or available_days is None):
        report["review_items"].append("Provide --baseline-tps and --available-days to estimate the timeline.")
    elif profiles_complete and baseline_compatible:
        extension_seconds = sum(
            stage["long_channel_tokens"] / measured[str(stage["sequence_length"])]
            + stage["short_channel_tokens"] / baseline_tps for stage in plan["stages"][1:]
        )
        base = plan["stages"][0]
        seconds = base["planned_tokens"] / baseline_tps + extension_seconds
        tokens_per_update = plan["budget"]["tokens_per_update"]
        remaining = max(0.0, available_days * 86400 * train_fraction - extension_seconds)
        max_base = math.floor(remaining * baseline_tps / tokens_per_update) * tokens_per_update
        report["timing"] = {
            "kind": "planning_estimate_not_actual_mixed_training",
            "reference_4k_tokens_per_second": baseline_tps,
            "available_days": available_days, "train_fraction_of_wall_time": train_fraction,
            "extension_train_days": extension_seconds / 86400,
            "total_train_days": seconds / 86400,
            "estimated_wall_days": seconds / 86400 / train_fraction,
            "base_budget_fits": base["planned_tokens"] <= max_base,
            "maximum_4k_tokens_with_extension_reserved": max_base,
            "recommended_4k_token_cap": min(base["planned_tokens"], max_base),
            "extension_alone_fits": extension_seconds <= available_days * 86400 * train_fraction,
        }
        if not report["timing"]["base_budget_fits"]:
            report["review_items"].append("Reserve extension time first and reduce the 4K base budget before launch.")
    elif profiles_complete:
        report["review_items"].append("Runtime differs from the B200/NGC 4K baseline; deadline estimate withheld.")
    if not profiles_complete and not disabled:
        report["review_items"].append("One or more context profiles are pending or failed.")
    if not audit and not disabled:
        report["review_items"].append("Complete the document audit before deciding long-data capacity.")
    if audit and profiles_complete:
        report["status"] = "NEEDS_REVIEW" if report["review_items"] else "MEASURED"
    if disabled:
        report["status"] = "DISABLED"
    report["ready_for_budget_review"] = bool(not disabled and audit and profiles_complete and report["timing"])
    report["remaining_implementation"] = plan["required_implementation"]
    write_json(output / "summary.json", report)
    selected_tokens = sum(stage["planned_tokens"] for stage in plan["stages"])
    lines = ["# 본학습 사전 점검 결과", "", f"상태: `{report['status']}`. 실행 준비 완료를 의미하지 않습니다.", "",
             f"선택한 학습 예산: {selected_tokens:,} tokens.", "",
             *([f"전체 train pool의 {plan['data_selection']['data_percent']}%. Update 단위로 내림합니다.",
                "단계·group별 배분은 selected_plan.json에 저장합니다.", ""] if percent is not None else []),
             "| Context | 측정 상태 | 추정 tokens/s | Peak allocated GB | Peak reserved GB |",
             "|---|---|---:|---:|---:|"]
    for length, row in report["profiles"].items():
        if "estimate" in row:
            estimate, memory = row["estimate"], row["memory_without_profiler"]
            allocated, reserved = ("—" if memory[key] is None else f"{memory[key]/1e9:.2f}"
                                   for key in ("peak_allocated_bytes", "peak_reserved_bytes"))
            lines.append(f"| {length} | {row['status']} | {estimate['tokens_per_second']:,.1f} | "
                         f"{allocated} | {reserved} |")
        else:
            lines.append(f"| {length} | {row['status']} | — | — | — |")
    lines += ["",
              "| Context | 문서 내부 window | Packed stream window | 필요 긴 window | 공급 충분 |",
              "|---|---:|---:|---:|---|"]
    for length, row in report["capacity"].items():
        lines.append(f"| {length} | {row['document_windows']:,} | {row['stream_windows']:,} | "
                     f"{row['required_document_windows']:,} | {row['aggregate_supply_sufficient']} |")
    if report["timing"]:
        timing = report["timing"]
        lines += ["", f"현재 안의 예상 경과 시간: 약 {timing['estimated_wall_days']:.2f}일. "
                  "순수 길이별 profiler에서 혼합 update를 추정한 값입니다.",
                  f"확장 시간을 먼저 뺀 4K token 상한: {timing['maximum_4k_tokens_with_extension_reserved']:,}."]
    lines += ["", "검토 항목:", "", *[f"- {item}" for item in report["review_items"]], "",
              "PI·실제 혼합 update·장문맥 품질·언어별 긴 표본 quota는 별도 검증 대상입니다.",
              "Audit는 index 구조와 제공된 idx hash를 검사하며 bin 내용/EOT/token ID 전체를 검사하지 않습니다.", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def _run_child(command: list[str], log: Path) -> int:
    """Tee child output while isolating GPU allocations between profile attempts."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as destination:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", start_new_session=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                destination.write(line)
                destination.flush()
            return process.wait()
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            raise
        finally:
            process.stdout.close()


def _identity(args, plan: dict, configs: dict[str, TrainingConfig]) -> dict:
    manifest = args.dataset_root / "manifest.json"
    observed_sha = file_hash(manifest)
    if observed_sha != plan["data"]["manifest_sha256"]:
        raise ValueError("dataset manifest differs from the frozen design")
    reference = next(iter(configs.values()))
    family = SearchConfig.from_json(Path(reference.model_config)).family.to_dict()
    return {
        "plan_sha256": file_hash(args.plan), "config_sha256": file_hash(args.config),
        "manifest_sha256": observed_sha, "device": args.device,
        "family": family,
        "profile_configs": {key: value.to_dict() for key, value in configs.items()},
        "profile_sources": {name: file_hash(PROJECT_ROOT / name) for name in PROFILE_SOURCES},
        "preflight_sources": {name: file_hash(PROJECT_ROOT / name) for name in (
            "training/preflight.py", "training/long_document_audit.py", "training/data_budget.py")},
        "input_hashes": {"base_shapes_sha256": file_hash(Path(reference.base_shapes)),
                         "model_config_sha256": file_hash(Path(reference.model_config))},
        "profiling": {"warmup_microbatches": args.warmup_microbatches,
                      "measure_microbatches": args.measure_microbatches,
                      "profile_microbatches": args.profile_microbatches, "trace": args.trace},
    }


def run_preflight(args) -> int:
    if args.command == "summarize":
        output = args.output_dir.resolve()
        # Analysis of copied artifacts must not need the original dataset/config files.
        if not (output / "preflight.json").is_file():
            raise FileNotFoundError(f"missing preflight state: {output / 'preflight.json'}")
        with (output / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("another preflight owns this output directory") from error
            state = json.loads((output / "preflight.json").read_text())
            if state.get("format") != "dmt-pretraining-preflight" or state.get("version") != 1:
                raise ValueError("unsupported preflight state")
            frozen_plan = state["plan"]
            report = build_summary(output, state, frozen_plan, available_days=args.available_days,
                                   train_fraction=args.train_fraction,
                                   baseline_tps=args.baseline_tps or frozen_plan["planning"].get("measured_4k_train_tokens_per_second"),
                                   percent=args.data_percent if args.data_percent is not None else state.get("data_percent"))
            _emit("preflight_summary", status=report["status"], output=str(output / "summary.json"))
            return 0
    plan = json.loads(args.plan.read_text())
    if plan.get("format") != "dmt-pretraining-design" or plan.get("version") != 1:
        raise ValueError("unsupported pretraining design")
    config = TrainingConfig.from_json(args.config)
    args.dataset_root = (args.dataset_root or Path(config.dataset_root)).resolve()
    config = replace(config, dataset_root=str(args.dataset_root))
    configs = profile_configs(plan, config)
    selected = plan if args.data_percent is None else plan_with_data_percent(plan, args.data_percent)
    description = {"plan": str(args.plan), "config": str(args.config), "dataset_root": str(args.dataset_root),
                   "output_dir": str(args.output_dir), "profiles": {key: value.to_dict() for key, value in configs.items()},
                   "audit_lengths": [s["sequence_length"] for s in plan["stages"]],
                   "data_selection": selected.get("data_selection"), "budget": selected["budget"],
                   "stage_budgets": selected["stages"],
                   "notes": ["Read-only dataset audit, then one isolated process per context length.",
                             "Current profiles do not apply PI or implement mixed-context training."]}
    if args.command == "describe":
        print(json.dumps(description, ensure_ascii=False, indent=2))
        return 0
    output = args.output_dir.resolve()
    protected = [args.dataset_root, Path(config.output_dir).resolve()]
    if any(output == path or output in path.parents or path in output.parents for path in protected):
        raise ValueError("preflight output must be separate from the dataset and training output")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another preflight owns this output directory") from error
        state_path = output / "preflight.json"
        identity = _identity(args, plan, configs)
        if state_path.exists():
            if not args.resume:
                raise FileExistsError("preflight output exists; use --resume or a new --output-dir")
            state = json.loads(state_path.read_text())
            if (state.get("format") != "dmt-pretraining-preflight" or state.get("version") != 1
                or state.get("identity") != identity):
                raise ValueError("preflight resume plan/config/data/source/settings differ; use a new output directory")
        else:
            state = {"format": "dmt-pretraining-preflight", "version": 1, "identity": identity,
                     "plan": plan, "profiles": {}, "audit": {"status": "pending"}}
        if args.data_percent is not None:
            state["data_percent"] = format(args.data_percent, "f")
        selected = plan if state.get("data_percent") is None else plan_with_data_percent(plan, state["data_percent"])
        disabled = selected["budget"].get("planned_tokens") == 0
        state["status"] = "running"
        write_json(state_path, state)
        try:
            if not disabled and args.command in {"run", "audit"}:
                state["audit"] = {"status": "running"}
                write_json(state_path, state)
                audit_dataset(args.dataset_root, output / "audit", lengths=tuple(description["audit_lengths"]),
                              groups=config.groups, resume=args.resume, chunk_records=args.chunk_records,
                              expected_manifest_sha256=identity["manifest_sha256"],
                              expected_tokenizer_sha256=plan["data"]["tokenizer_sha256"],
                              progress=lambda row: print(json.dumps(row, ensure_ascii=False), flush=True))
                state["audit"] = {"status": "complete"}
                write_json(state_path, state)
            if not disabled and args.command in {"run", "profile"}:
                for length, candidate in configs.items():
                    existing = state["profiles"].get(length, {})
                    if existing.get("status") == "complete":
                        saved = json.loads(_report_path(output, existing["summary"]).read_text())
                        _profile_valid(saved, identity, length)
                        _emit("profile_reused", sequence_length=int(length), summary=existing["summary"])
                        continue
                    parent = output / "profiles" / length
                    parent.mkdir(parents=True, exist_ok=True)
                    attempt = max([int(p.name.split("-")[-1]) for p in parent.glob("attempt-*")
                                   if p.is_dir() and p.name.split("-")[-1].isdigit()] + [0]) + 1
                    destination = parent / f"attempt-{attempt:03d}"
                    log = parent / f"attempt-{attempt:03d}.log"
                    destination.mkdir()
                    state["profiles"][length] = {"status": "running", "attempt": attempt,
                                                  "log": str(log.relative_to(output))}
                    write_json(state_path, state)
                    command = [sys.executable, "-u", "-m", "training.profile_training", "--config", str(args.config),
                               "--dataset-root", str(args.dataset_root), "--device", args.device,
                               "--sequence-length", length, "--micro-batch-size", str(candidate.micro_batch_size),
                               "--gradient-accumulation-steps", str(candidate.gradient_accumulation_steps),
                               "--warmup-microbatches", str(args.warmup_microbatches),
                               "--measure-microbatches", str(args.measure_microbatches),
                               "--profile-microbatches", str(args.profile_microbatches),
                               "--trace" if args.trace else "--no-trace", "--output-dir", str(destination)]
                    _emit("profile_start", sequence_length=int(length), attempt=attempt, output=str(destination))
                    code = _run_child(command, log)
                    if code == 0:
                        try:
                            summary_path = destination / "summary.json"
                            saved = json.loads(summary_path.read_text())
                            _profile_valid(saved, identity, length)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            state["profiles"][length].update(status="failed", error=f"{type(error).__name__}: {error}")
                        else:
                            state["profiles"][length].update(status="complete", summary=str(summary_path.relative_to(output)))
                    else:
                        state["profiles"][length].update(status="failed", error=f"profile exited with code {code}")
                    write_json(state_path, state)
            complete_profiles = set(state["profiles"]) == set(configs) and all(
                x["status"] == "complete" for x in state["profiles"].values()
            )
            state["status"] = ("complete" if complete_profiles and state["audit"]["status"] == "complete"
                               else "incomplete")
            if any(x["status"] == "failed" for x in state["profiles"].values()):
                state["status"] = "needs_review"
            if disabled:
                state["status"] = "disabled"
            write_json(state_path, state)
        except BaseException as error:
            state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            state["error"] = f"{type(error).__name__}: {error}"
            write_json(state_path, state)
            build_summary(output, state, plan, available_days=args.available_days, train_fraction=args.train_fraction,
                          baseline_tps=args.baseline_tps or plan["planning"].get("measured_4k_train_tokens_per_second"),
                          percent=state.get("data_percent"))
            raise
        report = build_summary(output, state, plan, available_days=args.available_days, train_fraction=args.train_fraction,
                               baseline_tps=args.baseline_tps or plan["planning"].get("measured_4k_train_tokens_per_second"),
                               percent=state.get("data_percent"))
        _emit("preflight_summary", status=report["status"], output=str(output / "summary.json"))
        return 1 if not disabled and any(x["status"] == "failed" for x in state["profiles"].values()) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run", choices=("run", "audit", "profile", "summarize", "describe"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--warmup-microbatches", type=int, default=4)
    parser.add_argument("--measure-microbatches", type=int, default=5)
    parser.add_argument("--profile-microbatches", type=int, default=1)
    parser.add_argument("--chunk-records", type=int, default=250_000)
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--available-days", type=float)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--baseline-tps", type=float)
    parser.add_argument("--data-percent", type=data_percent,
                        help="0..100 percent of the complete train pool; rebudget reference stages")
    args = parser.parse_args(argv)
    args.plan, args.config, args.output_dir = args.plan.resolve(), args.config.resolve(), args.output_dir.resolve()
    for name in ("warmup_microbatches", "measure_microbatches", "profile_microbatches", "chunk_records"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    try:
        if args.available_days is not None:
            _positive(args.available_days, "available days")
        _positive(args.train_fraction, "train fraction")
        if args.train_fraction > 1:
            raise ValueError("train fraction must be <= 1")
        if args.baseline_tps is not None:
            _positive(args.baseline_tps, "baseline throughput")
    except ValueError as error:
        parser.error(str(error))
    return run_preflight(args)


if __name__ == "__main__":
    raise SystemExit(main())
