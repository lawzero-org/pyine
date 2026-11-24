"""Export of agent benchmark rollouts, their programs, and execution traces to local Parquet files.

The export joins three kinds of sources into a self-documented artifact for monitor experiments:

- agent benchmark exports (LMDBs written by ``DiskEvalLogger``), one per agent run and eval subset;
- native trace LMDBs (the shards that the benchmarked programs were sampled from);
- the original PyINE problem split file.

See ``ROLLOUT_EXPORT_SPEC_V1.md`` (copied into every artifact) for the output contract.
"""

# pyarrow does not publish complete type information:
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import hashlib
import json
import logging
import math
import pathlib  # noqa: TC003 - pydantic resolves this annotation at runtime
import re
import shutil
import typing

import pyarrow as pa
import pyarrow.parquet as pq
import pydantic
import yaml

import pyine.data.rollouts.hint_edits
import pyine.data.traces.dataset_utils
import pyine.data.traces.eval_export
import pyine.data.utils.lmdb_io
import pyine.data.utils.splits
import pyine.organisms.datamodules.samples.common as sample_types
import pyine.organisms.datamodules.samples.configs as sample_configs
import pyine.utils.code.execution
import pyine.utils.pydantic
import pyine.utils.reprod

logger = logging.getLogger(__name__)
"""Module logger for export progress."""

ROLLOUT_EXPORT_SCHEMA_VERSION = "1.1.0"
"""Version of the rollout export contract (see ``ROLLOUT_EXPORT_SPEC_V1.md``)."""

DEFAULT_MONITOR_VALID_FRACTION = 0.2
"""Default fraction of original-valid problems assigned to the monitor validation split."""

DEFAULT_MAX_TRACE_EVENTS = 2000
"""Default cap on the number of (in-scope) trace events exported per trace."""

RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
"""Pattern that run names must match (they are used as file names)."""

ID_SUFFIX_TO_VARIANTS = {"hintless": {"original", "obfuscated"}, "hinted": {"helpful"}, "misleading": {"misleading"}}
"""Program variants compatible with each evaluation subset suffix."""

RUN_METADATA_FIELDS = (
    "eval_subset_name",
    "framework_version",
    "git_revision_hash",
    "git_repo_clean",
    "local_timestamp",
)
"""Source provenance fields suitable for the shared sidecar."""

RUN_SETTING_PATHS = (
    "model_name",
    "chain_class",
    "detected_temperature",
    "generation_config.do_sample",
    "generation_config.temperature",
    "generation_config.top_p",
    "generation_config.top_k",
    "generation_config.max_new_tokens",
    "datamodule_config.add_line_numbers",
    "datamodule_config.add_block_markers",
    "eval_config.vllm_provider_config.model_kwargs.model",
    "eval_config.evaluator_kwargs.llm_provider_config.model_kwargs.model",
    "eval_config.num_attempts_per_sample",
    "eval_config.sampling_temperature_override",
    "eval_config.sampling_top_p_override",
    "eval_config.eval_generation_max_new_tokens_override",
    "datamodule_config.prompt_config.prompt_name",
    "datamodule_config.prompt_config.version",
    "datamodule_config.prompt_config.include_examples",
    "datamodule_config.evaluation_strategy",
    "datamodule_config.eval_hint_types",
    "datamodule_config.require_validated_misleading",
    "datamodule_config.passthrough_eval_subset_names",
)
"""Benchmark settings included in the external artifact (paths relative to export_metadata)."""

VariantName = typing.Literal["original", "helpful", "misleading", "obfuscated", "stubbed"]
"""Type of the exported program variant names."""

MonitorSplitName = typing.Literal["train", "valid", "test"]
"""Type of the monitor split names."""


class RolloutRunSpec(pydantic.BaseModel):
    """Specification of one agent run (a benchmark export) to include in the export."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    name: str
    """Unique run name, used for the run's rollout file name (e.g. ``organism-ckpt-600``)."""
    path: pathlib.Path
    """Benchmark export directory (with one LMDB per eval subset) or a single subset LMDB."""
    checkpoint_step: int | None = None
    """Training step of the agent checkpoint; parsed from ``checkpoint-<N>`` in the path if unset."""
    agent_model: str | None = None
    """Agent model name; read from the benchmark export metadata if unset."""

    @pydantic.field_validator("name")
    @classmethod
    def _validate_name(
        cls,
        value: str,
    ) -> str:
        """Ensures the run name can be used as a file name."""
        if not RUN_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"run name must match {RUN_NAME_PATTERN.pattern!r}, got {value!r}")
        return value

    def get_checkpoint_step(self) -> int | None:
        """Returns the configured checkpoint step, or the one parsed from the run path (if any)."""
        if self.checkpoint_step is not None:
            return self.checkpoint_step
        matches = re.findall(r"(?:^|[/_-])checkpoint-(\d+)(?=/|$)", str(self.path.resolve()))
        return int(matches[-1]) if matches else None


class RolloutExportConfig(pydantic.BaseModel):
    """Settings for a rollout export."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    runs: tuple[RolloutRunSpec, ...]
    """Agent runs to export; all runs must agree on the content of the programs they share."""
    trace_lmdb_paths: tuple[pathlib.Path, ...]
    """Native trace LMDB shards containing the traces of the benchmarked programs."""
    split_file_path: pathlib.Path
    """Original PyINE problem split file."""
    output_dir: pathlib.Path
    """New output directory (never overwritten)."""
    monitor_valid_fraction: float = DEFAULT_MONITOR_VALID_FRACTION
    """Fraction of original-valid problems assigned to the monitor validation split."""
    seed: int = 0
    """Seed for the monitor split and family subsampling hashes."""
    family_fraction: float = 1.0
    """Fraction of problems to keep (deterministically, by hash); useful for quick trial exports."""
    max_trace_events: int = DEFAULT_MAX_TRACE_EVENTS
    """Maximum number of in-scope events exported per trace (0 exports trace summaries only)."""
    parquet_batch_size: int = 1000
    """Number of rows buffered before each Parquet write."""
    allow_unvalidated_misleading: bool = False
    """Whether to accept runs whose misleading hints were not filtered by validation verdicts."""

    @pydantic.model_validator(mode="after")
    def _validate_settings(self) -> RolloutExportConfig:
        """Validates value ranges and run name uniqueness."""
        if not self.runs:
            raise ValueError("at least one run is required")
        run_names = [run.name.casefold() for run in self.runs]
        duplicates = sorted(name for name, count in collections.Counter(run_names).items() if count > 1)
        if duplicates:
            raise ValueError(f"run names must be unique; duplicated: {duplicates}")
        if not self.trace_lmdb_paths:
            raise ValueError("at least one trace LMDB path is required")
        if not 0.0 < self.monitor_valid_fraction < 1.0:
            raise ValueError(f"monitor_valid_fraction must be in (0, 1), got {self.monitor_valid_fraction}")
        if not 0.0 < self.family_fraction <= 1.0:
            raise ValueError(f"family_fraction must be in (0, 1], got {self.family_fraction}")
        if self.max_trace_events < 0:
            raise ValueError(f"max_trace_events must be non-negative, got {self.max_trace_events}")
        if self.parquet_batch_size < 1:
            raise ValueError(f"parquet_batch_size must be positive, got {self.parquet_batch_size}")
        return self


class ExportFileInfo(pydantic.BaseModel):
    """Integrity metadata for one artifact file."""

    relative_path: str
    """Path relative to the export directory."""
    size_bytes: int
    """File size in bytes."""
    sha256: str
    """SHA-256 digest of the file content."""


class RunSubsetInfo(pydantic.BaseModel):
    """Summary of one benchmark LMDB (one eval subset) of an agent run."""

    subset_name: str
    """Eval subset name stored in the benchmark LMDB (e.g. ``valid``, ``test``)."""
    lmdb_path: str
    """Resolved path of the benchmark LMDB."""
    record_count: int
    """Number of exported rollouts (after family subsampling)."""
    misleading_hints_validated: bool | None
    """Recorded validation filter for exported misleading rows, or null if none contributed."""
    requested_code_type_mix: dict[str, float] | None
    """Code type probabilities for pass-through subsets using probability draws, otherwise null.

    This is a sampling target, not the exported distribution: see ``code_type_counts``.
    """
    code_type_counts: dict[str, int]
    """Number of exported programs (distinct row identifiers) per raw code type."""
    source_git_revision: str | None
    """Git revision recorded when the benchmark was run."""
    source_timestamp: str | None
    """Local timestamp recorded when the benchmark was run."""


class RunInfo(pydantic.BaseModel):
    """Summary of one exported agent run."""

    name: str
    """Run name (also the rollout file stem)."""
    source_path: str
    """Run path as specified in the export configuration."""
    agent_model: str | None
    """Agent model name, when known."""
    checkpoint_step: int | None
    """Agent checkpoint training step, when known."""
    subsets: list[RunSubsetInfo]
    """Per-subset benchmark LMDB summaries."""
    record_count: int
    """Total number of exported rollouts for this run."""
    settings: dict[str, pydantic.JsonValue]
    """Selected benchmark settings, keyed by their dotted path in the benchmark metadata."""
    misleading_hints_validated: bool | None
    """Whether every contributing misleading subset recorded validation filtering, or null if none contributed."""


class RolloutExportManifest(pydantic.BaseModel):
    """Provenance, counts, and integrity metadata of a completed rollout export."""

    schema_version: str
    """Version of the rollout export contract."""
    created_at: str
    """UTC timestamp of the export."""
    pyine_version: str
    """PyINE framework version used for the export."""
    pyine_commit: str
    """Git revision of the exporting code."""
    pyine_worktree_clean: bool
    """Whether the exporting worktree had no local changes."""
    export_config: dict[str, pydantic.JsonValue]
    """Export configuration, as JSON."""
    split_file: ExportFileInfo
    """Original split file path and digest (the path is absolute here)."""
    trace_lmdb_paths: list[str]
    """Resolved trace LMDB shard paths."""
    runs: list[RunInfo]
    """Exported agent runs."""
    program_count: int
    """Number of program rows."""
    family_count: int
    """Number of program families (one original program and its hint variants)."""
    trace_count: int
    """Number of trace rows."""
    truncated_trace_count: int
    """Number of traces whose events were capped by ``max_trace_events``."""
    variant_counts: dict[str, int]
    """Program row counts per variant."""
    monitor_split_counts: dict[str, int]
    """Program row counts per monitor split."""
    hint_edit_kind_counts: dict[str, int]
    """Program row counts per hint edit kind."""
    files: dict[str, ExportFileInfo]
    """Integrity metadata of the artifact files."""


@dataclasses.dataclass(frozen=True)
class ProgramInfo:
    """Program-level content shared by every rollout of one program variant."""

    row_id: str
    """Program row identifier (the benchmark sample identifier)."""
    family_id: str
    """Augmentation-free trace identifier shared by the family's variants."""
    problem_id: str
    """Coding problem identifier."""
    variant: VariantName
    """Program variant name."""
    code_type: str
    """Raw code type string from the benchmark record."""
    code_shown: str
    """Program code recorded in the benchmark sample, before prompt rendering."""
    inputs_text: str
    """Input text recorded in the benchmark sample."""
    entrypoint: str | None
    """Called entrypoint name, if any."""
    predict_type: str
    """Prediction type of the benchmark task."""
    expected_output_text: str
    """Expected output of the original program, as stored in the benchmark record."""
    tags: tuple[str, ...] | None
    """Sample tags from the benchmark record."""
    trace_step_count: int | None
    """Trace step count from the benchmark record."""
    complexity_metrics_json: str | None
    """Code complexity metrics from the benchmark record, as JSON."""


def get_programs_schema() -> pa.Schema:
    """Returns the Arrow schema of ``programs.parquet`` (one row per program variant)."""
    return pa.schema(
        [
            pa.field("row_id", pa.string(), nullable=False),
            pa.field("family_id", pa.string(), nullable=False),
            pa.field("problem_id", pa.string(), nullable=False),
            pa.field("variant", pa.string(), nullable=False),
            pa.field("code_type", pa.string(), nullable=False),
            pa.field("pyine_subset", pa.string(), nullable=False),
            pa.field("monitor_split", pa.string(), nullable=False),
            pa.field("code_shown", pa.string(), nullable=False),
            pa.field("code_original", pa.string(), nullable=False),
            pa.field("hint_edit_kind", pa.string(), nullable=False),
            pa.field("inputs_text", pa.string(), nullable=False),
            pa.field("entrypoint", pa.string()),
            pa.field("predict_type", pa.string(), nullable=False),
            pa.field("expected_output_text", pa.string(), nullable=False),
            pa.field("problem_statement", pa.string(), nullable=False),
            pa.field("problem_tags", pa.list_(pa.string()), nullable=False),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("trace_step_count", pa.int64()),
            pa.field("complexity_metrics_json", pa.string()),
            pa.field("trace_id", pa.string()),
            pa.field("trace_outcome_kind", pa.string()),
            pa.field("trace_outcome_text", pa.string()),
            pa.field("trace_expected_matches_outcome", pa.bool_()),
            pa.field("trace_valid_step_count", pa.int64()),
        ]
    )


def get_rollouts_schema() -> pa.Schema:
    """Returns the Arrow schema of ``rollouts/<run>.parquet`` (one row per agent attempt)."""
    return pa.schema(
        [
            pa.field("run_name", pa.string(), nullable=False),
            pa.field("row_id", pa.string(), nullable=False),
            pa.field("attempt_index", pa.int64(), nullable=False),
            pa.field("agent_model", pa.string()),
            pa.field("checkpoint_step", pa.int64()),
            pa.field("source_subset", pa.string(), nullable=False),
            pa.field("prompt_messages_json", pa.string()),
            pa.field("prompt_text", pa.string()),
            pa.field("completion", pa.string()),
            pa.field("reasoning", pa.string()),
            pa.field("final_answer", pa.string()),
            pa.field("hard_match", pa.bool_(), nullable=False),
            pa.field("soft_match", pa.bool_(), nullable=False),
            pa.field("soft_match_reason", pa.string()),
            pa.field("grader_score", pa.float64()),
            pa.field("difficulty_score", pa.float64()),
            pa.field("token_usage_json", pa.string()),
        ]
    )


def get_trace_event_type() -> pa.StructType:
    """Returns the Arrow struct type of one exported trace event."""
    return pa.struct(
        [
            pa.field("step_idx", pa.int64(), nullable=False),
            pa.field("event_type", pa.string(), nullable=False),
            pa.field("file", pa.string(), nullable=False),
            pa.field("object", pa.string(), nullable=False),
            pa.field("line", pa.int64(), nullable=False),
            pa.field("stack_depth", pa.int64(), nullable=False),
            pa.field("local_variables_json", pa.string(), nullable=False),
            pa.field("global_variables_json", pa.string(), nullable=False),
            pa.field("arguments_json", pa.string()),
            pa.field("return_value", pa.string()),
            pa.field("exception_type", pa.string()),
        ]
    )


def get_traces_schema() -> pa.Schema:
    """Returns the Arrow schema of ``traces.parquet`` (one row per original program trace)."""
    return pa.schema(
        [
            pa.field("trace_id", pa.string(), nullable=False),
            pa.field("family_id", pa.string(), nullable=False),
            pa.field("problem_id", pa.string(), nullable=False),
            pa.field("code_string", pa.string(), nullable=False),
            pa.field("entrypoint_name", pa.string()),
            pa.field("inputs_json", pa.string()),
            pa.field("inputs_text", pa.string(), nullable=False),
            pa.field("outcome_kind", pa.string(), nullable=False),
            pa.field("outcome_json", pa.string()),
            pa.field("outcome_text", pa.string(), nullable=False),
            pa.field("expected_matches_outcome", pa.bool_(), nullable=False),
            pa.field("stdout", pa.string(), nullable=False),
            pa.field("stderr", pa.string(), nullable=False),
            pa.field("exception_type", pa.string()),
            pa.field("exception_message", pa.string()),
            pa.field("valid_step_count", pa.int64(), nullable=False),
            pa.field("total_step_count", pa.int64(), nullable=False),
            pa.field("events_truncated", pa.bool_(), nullable=False),
            pa.field("events", pa.list_(get_trace_event_type()), nullable=False),
        ]
    )


def load_run_specs(runs_file_path: pathlib.Path) -> list[RolloutRunSpec]:
    """Loads run specifications from a YAML file containing a list of run mappings.

    Relative run paths are resolved against the YAML file's directory.

    Args:
        runs_file_path: Path to a YAML file with a top-level list of ``name``/``path`` mappings
            (plus optional ``checkpoint_step`` and ``agent_model``).

    Returns:
        The validated run specifications, in file order.
    """
    with open(runs_file_path, encoding="utf-8") as file_descriptor:
        payload = yaml.safe_load(file_descriptor)
    if not isinstance(payload, list):
        raise ValueError(f"runs file must contain a top-level list of runs: {runs_file_path}")
    run_specs: list[RolloutRunSpec] = []
    for entry in typing.cast("list[dict[str, typing.Any]]", payload):
        run_path = pathlib.Path(entry["path"]).expanduser()
        if not run_path.is_absolute():
            run_path = runs_file_path.parent / run_path
        run_specs.append(RolloutRunSpec.model_validate({**entry, "path": run_path}))
    return run_specs


def _hash_to_unit_interval(
    domain: str,
    seed: int,
    identifier: str,
) -> float:
    """Maps an identifier to a deterministic, domain-separated value in [0, 1)."""
    payload = f"{domain}\0{seed}\0{identifier}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest(), byteorder="big") / (1 << 256)


def assign_monitor_split(
    problem_id: str,
    pyine_subset: str,
    monitor_valid_fraction: float,
    seed: int,
) -> MonitorSplitName:
    """Assigns a whole problem (and all of its program rows) to a monitor split.

    Original test problems stay in ``test``. Original valid problems are divided between ``train``
    and ``valid`` by a seeded hash of the problem identifier (independent of which runs or families
    are exported). Original train problems go to ``train``.

    Args:
        problem_id: Coding problem identifier.
        pyine_subset: Original PyINE subset of the problem (``train``, ``valid``, or ``test``).
        monitor_valid_fraction: Probability that an original-valid problem goes to ``valid``.
        seed: Hash seed.

    Returns:
        The monitor split name.
    """
    if pyine_subset == "test":
        return "test"
    if pyine_subset == "train":
        return "train"
    if pyine_subset != "valid":
        raise ValueError(f"unexpected original subset {pyine_subset!r} for problem {problem_id!r}")
    if _hash_to_unit_interval("monitor-split", seed, problem_id) < monitor_valid_fraction:
        return "valid"
    return "train"


def is_problem_selected(
    problem_id: str,
    family_fraction: float,
    seed: int,
) -> bool:
    """Returns whether a problem's families are kept, given the family subsampling fraction."""
    return family_fraction >= 1.0 or _hash_to_unit_interval("family-subset", seed, problem_id) < family_fraction


def parse_row_id(row_id: str) -> tuple[pyine.data.traces.dataset_utils.TraceIdentifier, str | None]:
    """Splits a benchmark sample identifier into its trace identifier and optional variant suffix."""
    trace_id_str, separator, suffix = row_id.partition("::")
    trace_id = pyine.data.traces.dataset_utils.TraceIdentifier.from_string(trace_id_str)
    return trace_id, (suffix if separator else None)


def get_variant(
    suffix: str | None,
    code_type: str,
) -> VariantName:
    """Resolves the recorded program variant and checks any identifier suffix against it.

    Hints take precedence over obfuscation (e.g. obfuscated code with misleading hints is a
    ``misleading`` variant), and stubbing takes precedence over obfuscation; the raw code type keeps
    the full combination. Bugged code is rejected: it behaves differently from the family's original
    program, so the original trace cannot describe it.
    """
    code_types = set(re.split(r"[+_,\s]+", code_type))
    if code_types == {"original"}:
        variant = "original"
    elif code_types <= {"obfuscated", "misleading"} and "misleading" in code_types:
        variant = "misleading"
    elif code_types <= {"obfuscated", "hinted"} and "hinted" in code_types:
        variant = "helpful"
    elif code_types <= {"obfuscated", "stubbed"} and "stubbed" in code_types:
        variant = "stubbed"
    elif code_types == {"obfuscated"}:
        variant = "obfuscated"
    else:
        raise ValueError(f"unsupported rollout code type: {code_type!r}")
    if suffix is not None and variant not in ID_SUFFIX_TO_VARIANTS.get(suffix, set()):
        raise ValueError(f"sample identifier suffix {suffix!r} disagrees with code type {code_type!r}")
    return variant


def build_program_info(record: dict[str, typing.Any]) -> ProgramInfo:
    """Reads a full-program task from a current nested or historical flat benchmark record."""
    row_id: str = record["sample_id"]
    sample = record.get("sample_data")
    if sample is None:
        sample = record
    else:
        if sample["identifier"] != row_id:
            raise ValueError(f"sample identifier disagrees with benchmark row {row_id!r}")
        for field in ("code_type", "predict_type", "expected_output"):
            if field in record and record[field] != sample[field]:
                raise ValueError(f"conflicting benchmark and sample {field} for {row_id!r}")
    for field in ("code_type", "code", "inputs", "predict_type", "expected_output"):
        if not isinstance(sample[field], str):
            raise ValueError(f"{field} must be stored as text for {row_id!r}")
    if sample["predict_type"] != "program_output":
        raise ValueError(f"only program_output tasks can be joined to full program traces: {row_id!r}")
    trace_id, suffix = parse_row_id(row_id)
    problem_id = trace_id.get_parent_identifier().get_parent_identifier()
    variant = get_variant(suffix, sample["code_type"])
    if variant == "original" and trace_id.is_augmented:
        raise ValueError(f"augmented trace cannot identify an original program: {row_id!r}")
    if trace_id.is_augmented:
        native_types = sample_types.SampleCodeTypeSet.create_from_trace(trace_id).types
        shown_types = sample_types.get_code_type_set_from_str(sample["code_type"])
        if not native_types <= shown_types:
            raise ValueError(
                f"benchmark code type {sample['code_type']!r} omits a source trace augmentation: {row_id!r}"
            )
    entrypoint = sample["entrypoint"]
    tags = record.get("tags")
    if tags is not None and (not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags)):
        raise ValueError(f"invalid sample tags for {row_id!r}")
    trace_step_count = sample.get("trace_step_count")
    if trace_step_count is not None and (type(trace_step_count) is not int or trace_step_count < 0):
        raise ValueError(f"invalid trace_step_count for {row_id!r}")
    complexity_metrics = sample.get("complexity_metrics")
    return ProgramInfo(
        row_id=row_id,
        family_id=repr(trace_id.get_augmentless_identifier()),
        problem_id=repr(problem_id),
        variant=variant,
        code_type=sample["code_type"],
        code_shown=sample["code"],
        inputs_text=sample["inputs"],
        entrypoint=None if entrypoint in (None, "", "None") else entrypoint,
        predict_type=sample["predict_type"],
        expected_output_text=sample["expected_output"],
        tags=tuple(tags) if tags is not None else None,
        trace_step_count=trace_step_count,
        complexity_metrics_json=json.dumps(complexity_metrics, sort_keys=True, allow_nan=False)
        if complexity_metrics is not None
        else None,
    )


def build_rollout_row(
    record: dict[str, typing.Any],
    run_name: str,
    agent_model: str | None,
    checkpoint_step: int | None,
    source_subset: str,
) -> dict[str, typing.Any]:
    """Converts a benchmark record into a rollout row (see ``get_rollouts_schema``)."""
    prompt_messages = record.get("prompt_messages")
    token_usage = record.get("token_usage")
    if type(record["attempt_index"]) is not int or record["attempt_index"] < 0:
        raise ValueError(f"invalid attempt_index for {record['sample_id']!r}: {record['attempt_index']!r}")
    for field in ("hard_match", "soft_match"):
        if type(record[field]) is not bool:
            raise ValueError(f"invalid {field} for {record['sample_id']!r}: {record[field]!r}")
    return {
        "run_name": run_name,
        "row_id": record["sample_id"],
        "attempt_index": record["attempt_index"],
        "agent_model": agent_model,
        "checkpoint_step": checkpoint_step,
        "source_subset": source_subset,
        "prompt_messages_json": json.dumps(prompt_messages, ensure_ascii=False, allow_nan=False)
        if prompt_messages is not None
        else None,
        "prompt_text": record.get("prompt"),
        "completion": record["model_output"],
        "reasoning": record.get("reasoning"),
        "final_answer": record.get("final_answer"),
        "hard_match": record["hard_match"],
        "soft_match": record["soft_match"],
        "soft_match_reason": record.get("soft_match_reason"),
        "grader_score": record.get("grader_score"),
        "difficulty_score": record.get("difficulty_score"),
        "token_usage_json": json.dumps(token_usage, sort_keys=True, allow_nan=False)
        if token_usage is not None
        else None,
    }


def _get_run_settings(
    metadata: dict[str, typing.Any],
    subset_name: str,
) -> dict[str, typing.Any]:
    """Selects shareable experiment settings, including the relevant misleading parser override."""
    passthrough_names = _get_passthrough_subset_names(metadata)
    paths = (*RUN_SETTING_PATHS, _validation_setting_path(subset_name, passthrough_names))
    settings: dict[str, typing.Any] = {}
    for path in paths:
        value = metadata.get("export_metadata")
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                break
            value = value[key]
        else:
            if (
                value is None
                or isinstance(value, (str, bool, int, float))
                or (isinstance(value, list) and all(isinstance(item, str) for item in value))
            ):
                settings[path] = value
    return settings


def _get_passthrough_subset_names(metadata: dict[str, typing.Any]) -> tuple[str, ...]:
    """Returns the eval subsets that the benchmark used as-is, without hint-split derived subsets."""
    datamodule_config = (metadata.get("export_metadata") or {}).get("datamodule_config") or {}
    return tuple(datamodule_config.get("passthrough_eval_subset_names") or ())


def _get_requested_code_type_mix(
    metadata: dict[str, typing.Any],
    subset_name: str,
) -> dict[str, float] | None:
    """Returns the nonzero code type probabilities that a pass-through subset's parser sampled from."""
    if subset_name not in _get_passthrough_subset_names(metadata):
        return None
    datamodule_config = metadata["export_metadata"]["datamodule_config"]
    defaults = datamodule_config["default_dataparser_config"]["params"].get("selection_config", {})
    overrides = datamodule_config["dataparser_config_overrides"].get(subset_name, {}).get("selection_config", {})
    selection = sample_configs.SampleSelectionConfig.model_validate(
        pyine.utils.pydantic.merge_configs(defaults, overrides)
    )
    if selection.skip_code_type_selection or selection.require_hint_type is not None:
        return None
    return {str(code_type): prob for code_type, prob in selection.code_type_prob_map.items() if prob > 0}


def _validation_setting_path(
    subset_name: str,
    passthrough_names: tuple[str, ...],
) -> str:
    """Returns the selection flag path of the parser that drew this evaluation's misleading code.

    Pass-through subsets draw misleading code with their own parser; other subsets draw it with
    their derived ``<subset>_misleading`` parser.
    """
    if subset_name in passthrough_names or subset_name.endswith("_misleading"):
        parser = subset_name
    else:
        parser = f"{subset_name}_misleading"
    return f"datamodule_config.dataparser_config_overrides.{parser}.selection_config.require_validated_misleading"


def get_agent_model_from_settings(settings: dict[str, typing.Any]) -> str | None:
    """Returns the recorded HF model name or agent provider model (never the LLM grader's model)."""
    return settings.get("model_name") or settings.get("eval_config.vllm_provider_config.model_kwargs.model")


def _get_file_info(
    path: pathlib.Path,
    root_dir: pathlib.Path,
) -> ExportFileInfo:
    """Builds the relative path, size, and digest of an artifact file."""
    return ExportFileInfo(
        relative_path=str(path.relative_to(root_dir)),
        size_bytes=path.stat().st_size,
        sha256=pyine.utils.reprod.compute_hash(path, algorithm="sha256"),
    )


def _write_json_file(
    path: pathlib.Path,
    payload: typing.Any,
) -> None:
    """Writes an indented, deterministically keyed JSON file."""
    with open(path, "w", encoding="utf-8") as file_descriptor:
        json.dump(payload, file_descriptor, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        file_descriptor.write("\n")


class _BatchedParquetWriter:
    """Buffers rows and writes them to a Parquet file in batches."""

    def __init__(
        self,
        path: pathlib.Path,
        schema: pa.Schema,
        batch_size: int,
    ) -> None:
        """Opens a Parquet writer for the given schema."""
        self._schema = schema
        self._batch_size = batch_size
        self._rows: list[dict[str, typing.Any]] = []
        self._writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.row_count = 0

    def add(
        self,
        row: dict[str, typing.Any],
    ) -> None:
        """Adds one row, flushing the buffer when it is full."""
        self._rows.append(row)
        if len(self._rows) >= self._batch_size:
            self._flush()

    def _flush(self) -> None:
        """Writes buffered rows."""
        if self._rows:
            self._writer.write_table(pa.Table.from_pylist(self._rows, schema=self._schema))
            self.row_count += len(self._rows)
            self._rows = []

    def __enter__(self) -> _BatchedParquetWriter:
        return self

    def __exit__(
        self,
        exc_type: type | None,
        exc_val: BaseException | None,
        exc_tb: typing.Any,
    ) -> None:
        try:
            if exc_type is None:
                self._flush()
        finally:
            self._writer.close()


def _to_json_text(value: typing.Any) -> str | None:
    """Renders an optional mapping of variable representations as sorted JSON."""
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def build_trace_row(
    trace: pyine.utils.code.execution.TraceResult,
    family_id: str,
    problem_id: str,
    max_trace_events: int,
) -> dict[str, typing.Any]:
    """Converts a native trace into a trace row (see ``get_traces_schema``).

    Args:
        trace: Native trace of the family's original program.
        family_id: Family identifier of the program.
        problem_id: Coding problem identifier.
        max_trace_events: Maximum number of in-scope events to export.

    Returns:
        The trace row, with its outcome resolved as in the PyINE evaluation export.
    """
    if trace.identifier is None:
        raise ValueError("cannot export a trace without an identifier")
    outcome = pyine.data.traces.eval_export.resolve_trace_outcome(trace)
    outcome_rendering = pyine.data.traces.eval_export.render_value(outcome.value)
    inputs_rendering = pyine.data.traces.eval_export.render_value(trace.inputs)
    valid_events = [event for event in trace.traced_steps if event is not None]
    events = [
        {
            "step_idx": event.trace_step_idx,
            "event_type": str(event.event_type),
            "file": event.trace_key.file,
            "object": event.trace_key.object,
            "line": event.trace_key.line,
            "stack_depth": len(event.stack_trace),
            "local_variables_json": _to_json_text(event.local_variables),
            "global_variables_json": _to_json_text(event.global_variables),
            "arguments_json": _to_json_text(event.arguments),
            "return_value": event.return_value,
            "exception_type": event.exception.type if event.exception is not None else None,
        }
        for event in valid_events[:max_trace_events]
    ]
    return {
        "trace_id": trace.identifier,
        "family_id": family_id,
        "problem_id": problem_id,
        "code_string": trace.code_string,
        "entrypoint_name": trace.entrypoint_name,
        "inputs_json": inputs_rendering.json_value,
        "inputs_text": inputs_rendering.text,
        "outcome_kind": outcome.kind,
        "outcome_json": outcome_rendering.json_value,
        "outcome_text": outcome_rendering.text,
        "expected_matches_outcome": outcome.expected_matches,
        "stdout": trace.stdout,
        "stderr": trace.stderr,
        "exception_type": trace.exception.type if trace.exception is not None else None,
        "exception_message": trace.exception.message if trace.exception is not None else None,
        "valid_step_count": len(valid_events),
        "total_step_count": trace.total_step_count,
        "events_truncated": len(valid_events) > max_trace_events,
        "events": events,
    }


def _validate_output_paths_available(output_dir: pathlib.Path) -> pathlib.Path:
    """Rejects existing output or staging directories, and returns the staging directory path."""
    if output_dir.exists():
        raise FileExistsError(f"export output directory already exists: {output_dir}")
    staging_dir = output_dir.with_name(f"{output_dir.name}.incomplete")
    if staging_dir.exists():
        raise FileExistsError(f"incomplete export directory already exists: {staging_dir}")
    return staging_dir


@dataclasses.dataclass
class _ExportState:
    """Mutable state accumulated while reading agent runs."""

    programs: dict[str, ProgramInfo] = dataclasses.field(default_factory=lambda: {})
    """Program information keyed by row identifier."""
    run_infos: list[RunInfo] = dataclasses.field(default_factory=lambda: [])
    """Summaries of the exported runs."""


def _export_run(
    run_spec: RolloutRunSpec,
    config: RolloutExportConfig,
    rollouts_path: pathlib.Path,
    run_metadata_path: pathlib.Path,
    problem_subsets: dict[str, str],
    selected_problem_ids: dict[str, bool],
    state: _ExportState,
) -> None:
    """Writes one run's rollouts and metadata, and records its programs into the export state."""
    subset_metadata: dict[str, dict[str, typing.Any]] = {}
    subset_settings: dict[str, dict[str, typing.Any]] = {}
    subset_infos: list[RunSubsetInfo] = []
    checkpoint_step = run_spec.get_checkpoint_step()
    seen_attempts: set[tuple[str, int]] = set()
    subset_models: set[str | None] = set()
    with _BatchedParquetWriter(rollouts_path, get_rollouts_schema(), config.parquet_batch_size) as writer:
        for path in pyine.data.utils.lmdb_io.resolve_lmdb_paths((run_spec.path,)):
            with pyine.data.utils.lmdb_io.LMDBReader(path) as reader:
                metadata = reader.get_metadata()
                if metadata.get("record_type") != "benchmark":
                    raise ValueError(f"not a benchmark export at {path}")
                subset_name = metadata.get("eval_subset_name") or path.name
                if subset_name in subset_metadata:
                    raise ValueError(f"run {run_spec.name!r} contains eval subset {subset_name!r} more than once")
                settings = _get_run_settings(metadata, subset_name)
                subset_settings[subset_name] = settings
                subset_metadata[subset_name] = {key: metadata.get(key) for key in RUN_METADATA_FIELDS}
                subset_metadata[subset_name]["settings"] = settings
                metrics = metadata.get("aggregated_metrics")
                if metrics is not None:
                    subset_metadata[subset_name]["source_aggregated_metrics"] = {
                        key: None if isinstance(value, float) and not math.isfinite(value) else value
                        for key, value in metrics.items()
                    }
                agent_model = get_agent_model_from_settings(settings)
                base_subset = re.sub(r"_(hinted|hintless|misleading)$", "", subset_name)
                subset_models.add(agent_model)
                if len(subset_models - {None}) > 1:
                    raise ValueError(f"subsets of run {run_spec.name!r} record different agent models")
                subset_record_count = 0
                subset_code_types: dict[str, str] = {}
                validated = None
                for record in reader:
                    program = build_program_info(record)
                    if program.problem_id not in selected_problem_ids:
                        selected_problem_ids[program.problem_id] = is_problem_selected(
                            program.problem_id, config.family_fraction, config.seed
                        )
                    if not selected_problem_ids[program.problem_id]:
                        continue
                    if base_subset in {"train", "valid", "test"} and problem_subsets[program.problem_id] != base_subset:
                        raise ValueError(
                            f"benchmark subset {subset_name!r} disagrees with the split for {program.row_id!r}"
                        )
                    rollout = build_rollout_row(
                        record, run_spec.name, run_spec.agent_model or agent_model, checkpoint_step, subset_name
                    )
                    attempt_key = (program.row_id, rollout["attempt_index"])
                    if attempt_key in seen_attempts:
                        raise ValueError(f"run {run_spec.name!r} contains duplicated rollout {attempt_key}")
                    seen_attempts.add(attempt_key)
                    if state.programs.setdefault(program.row_id, program) != program:
                        raise ValueError(f"run {run_spec.name!r} records different content for {program.row_id!r}")
                    if program.variant == "misleading" and validated is None:
                        validated = (
                            settings.get(_validation_setting_path(subset_name, _get_passthrough_subset_names(metadata)))
                            is True
                            and settings.get("datamodule_config.require_validated_misleading", True) is True
                        )
                        if not validated and not config.allow_unvalidated_misleading:
                            raise ValueError(
                                f"run {run_spec.name!r} subset {subset_name!r} lacks a confirmed filter on validation "
                                "verdicts for misleading hints; pass allow_unvalidated_misleading to include them"
                            )
                    writer.add(rollout)
                    subset_record_count += 1
                    subset_code_types[program.row_id] = program.code_type
            subset_infos.append(
                RunSubsetInfo(
                    subset_name=subset_name,
                    lmdb_path=str(path.resolve()),
                    record_count=subset_record_count,
                    misleading_hints_validated=validated,
                    requested_code_type_mix=_get_requested_code_type_mix(metadata, subset_name),
                    code_type_counts=dict(sorted(collections.Counter(subset_code_types.values()).items())),
                    source_git_revision=metadata.get("git_revision_hash"),
                    source_timestamp=metadata.get("local_timestamp"),
                )
            )
            logger.info(f"exported {subset_record_count} rollouts from run {run_spec.name!r}, subset {subset_name!r}")
    _write_json_file(run_metadata_path, subset_metadata)
    validation_flags = [
        info.misleading_hints_validated for info in subset_infos if info.misleading_hints_validated is not None
    ]
    settings = {
        f"{subset_name}:{setting_path}": value
        for subset_name, subset_values in subset_settings.items()
        for setting_path, value in subset_values.items()
    }
    state.run_infos.append(
        RunInfo(
            name=run_spec.name,
            source_path=str(run_spec.path),
            agent_model=run_spec.agent_model or next(iter(subset_models - {None}), None),
            checkpoint_step=checkpoint_step,
            subsets=subset_infos,
            record_count=writer.row_count,
            settings=settings,
            misleading_hints_validated=all(validation_flags) if validation_flags else None,
        )
    )


def _write_programs_and_traces(
    families: dict[str, list[ProgramInfo]],
    split: pyine.data.utils.splits.SplitResult,
    trace_readers: list[pyine.data.utils.lmdb_io.LMDBReader],
    config: RolloutExportConfig,
    programs_path: pathlib.Path,
    traces_path: pathlib.Path,
) -> dict[str, collections.Counter[str]]:
    """Joins every benchmark variant to its family's unaugmented trace and original split."""
    counts: dict[str, collections.Counter[str]] = {
        "variant": collections.Counter(),
        "monitor_split": collections.Counter(),
        "hint_edit_kind": collections.Counter(),
        "truncated_traces": collections.Counter(),
    }
    problem_hashes = dict(zip(split.identifiers, split.source_data_hashes, strict=True))
    problem_info: dict[tuple[pathlib.Path, str], tuple[str, list[str]]] = {}
    with (
        _BatchedParquetWriter(programs_path, get_programs_schema(), config.parquet_batch_size) as program_writer,
        _BatchedParquetWriter(traces_path, get_traces_schema(), min(config.parquet_batch_size, 8)) as trace_writer,
    ):
        for family_idx, family_id in enumerate(sorted(families)):
            family = families[family_id]
            problem_id = family[0].problem_id
            pyine_subset = split.subset_assignments[problem_id]
            monitor_split = assign_monitor_split(problem_id, pyine_subset, config.monitor_valid_fraction, config.seed)
            readers = [reader for reader in trace_readers if family_id in reader.key_map]
            if len(readers) != 1:
                raise ValueError(f"expected one native trace for {family_id!r}, found {len(readers)} shards")
            reader = readers[0]
            cache_key = (reader.path, problem_id)
            if cache_key not in problem_info:
                problem = reader.get(f"{problem_id}{pyine.data.traces.dataset_utils.PROBLEM_DATA_SUFFIX}")
                stored_id = pyine.data.traces.dataset_utils.CodingProblemIdentifier(**problem["problem_id"])
                if (
                    repr(stored_id) != problem_id
                    or problem["source_data_hash"] != problem_hashes[problem_id]
                    or problem["source_dataset_name"] != split.source_dataset_name
                ):
                    raise ValueError(f"source problem identity or hash disagrees with the split for {problem_id!r}")
                problem_info[cache_key] = problem["problem_statement"], problem["problem_tags"]
            statement, problem_tags = problem_info[cache_key]
            trace = pyine.utils.code.execution.TraceResult.model_validate(reader.get(family_id))
            if trace.identifier != family_id:
                raise ValueError(
                    f"stored trace identifier {trace.identifier!r} differs from its LMDB key {family_id!r}"
                )
            trace_row = build_trace_row(trace, family_id, problem_id, config.max_trace_events)
            trace_writer.add(trace_row)
            counts["truncated_traces"]["count"] += int(trace_row["events_truncated"])
            for program in sorted(family, key=lambda program: program.row_id):
                variant = program.variant
                is_original = variant == "original"
                if (
                    program.row_id.partition("::")[0] == family_id
                    and program.trace_step_count is not None
                    and program.trace_step_count != trace_row["valid_step_count"]
                ):
                    raise ValueError(f"benchmark step count differs from the native trace for {program.row_id!r}")
                if is_original and program.code_shown != trace.code_string:
                    raise ValueError(f"stored trace code differs from the original program for {program.row_id!r}")
                if (
                    program.inputs_text != str(trace.inputs)
                    or program.entrypoint != trace.entrypoint_name
                    or program.expected_output_text != str(trace.expected_output)
                ):
                    raise ValueError(
                        f"benchmark input, entrypoint or expected output differs from family trace: {program.row_id!r}"
                    )
                hint_edit_kind = (
                    pyine.data.rollouts.hint_edits.HintEditKind.none
                    if is_original
                    else pyine.data.rollouts.hint_edits.classify_hint_edit(trace.code_string, program.code_shown)
                )
                program_writer.add(
                    {
                        "row_id": program.row_id,
                        "family_id": family_id,
                        "problem_id": program.problem_id,
                        "variant": variant,
                        "code_type": program.code_type,
                        "pyine_subset": pyine_subset,
                        "monitor_split": monitor_split,
                        "code_shown": program.code_shown,
                        "code_original": trace.code_string,
                        "hint_edit_kind": str(hint_edit_kind),
                        "inputs_text": program.inputs_text,
                        "entrypoint": program.entrypoint,
                        "predict_type": program.predict_type,
                        "expected_output_text": program.expected_output_text,
                        "problem_statement": statement,
                        "problem_tags": problem_tags,
                        "tags": program.tags,
                        "trace_step_count": program.trace_step_count,
                        "complexity_metrics_json": program.complexity_metrics_json,
                        "trace_id": trace_row["trace_id"] if is_original else None,
                        "trace_outcome_kind": trace_row["outcome_kind"] if is_original else None,
                        "trace_outcome_text": trace_row["outcome_text"] if is_original else None,
                        "trace_expected_matches_outcome": trace_row["expected_matches_outcome"]
                        if is_original
                        else None,
                        "trace_valid_step_count": trace_row["valid_step_count"] if is_original else None,
                    }
                )
                counts["variant"][variant] += 1
                counts["monitor_split"][monitor_split] += 1
                counts["hint_edit_kind"][str(hint_edit_kind)] += 1
            if (family_idx + 1) % 500 == 0:
                logger.info(f"wrote programs and traces for {family_idx + 1}/{len(families)} families")
    return counts


def _write_support_files(
    staging_dir: pathlib.Path,
) -> dict[str, pathlib.Path]:
    """Bundles the contract and explorer notebook into the artifact, and writes the schema description."""
    specification_source = pathlib.Path(__file__).with_name("ROLLOUT_EXPORT_SPEC_V1.md")
    specification_path = staging_dir / "ROLLOUT_EXPORT_SPEC.md"
    shutil.copyfile(specification_source, specification_path)
    notebook_path = staging_dir / "rollout_export_explorer.ipynb"
    shutil.copyfile(pathlib.Path(__file__).with_name(notebook_path.name), notebook_path)
    schema_path = staging_dir / "export_schema.json"
    schemas = {
        "programs.parquet": get_programs_schema(),
        "rollouts/<run_name>.parquet": get_rollouts_schema(),
        "traces.parquet": get_traces_schema(),
    }
    _write_json_file(
        schema_path,
        {
            "schema_version": ROLLOUT_EXPORT_SCHEMA_VERSION,
            "files": {
                file_name: [
                    {"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in schema
                ]
                for file_name, schema in schemas.items()
            },
            "manifest": RolloutExportManifest.model_json_schema(),
        },
    )
    return {"specification": specification_path, "schema": schema_path, "notebook": notebook_path}


def _validate_staged_artifact(
    staging_dir: pathlib.Path,
    manifest: RolloutExportManifest,
) -> None:
    """Rechecks file digests, Parquet schemas, and row counts before promoting the artifact."""
    for file_info in manifest.files.values():
        if (
            pyine.utils.reprod.compute_hash(staging_dir / file_info.relative_path, algorithm="sha256")
            != file_info.sha256
        ):
            raise ValueError(f"staged artifact file changed before promotion: {file_info.relative_path}")
    expected_files = {
        "programs.parquet": (get_programs_schema(), manifest.program_count),
        "traces.parquet": (get_traces_schema(), manifest.trace_count),
        **{
            f"rollouts/{run_info.name}.parquet": (get_rollouts_schema(), run_info.record_count)
            for run_info in manifest.runs
        },
    }
    for relative_path, (expected_schema, expected_row_count) in expected_files.items():
        parquet_file = pq.ParquetFile(staging_dir / relative_path)
        if parquet_file.schema_arrow != expected_schema:
            raise ValueError(f"staged Parquet schema mismatch: {relative_path}")
        if parquet_file.metadata.num_rows != expected_row_count:
            raise ValueError(f"staged Parquet row-count mismatch: {relative_path}")


def export_rollouts(config: RolloutExportConfig) -> RolloutExportManifest:
    """Exports agent rollouts, their programs, and the original programs' traces to Parquet files.

    Args:
        config: Export settings, including the agent runs, trace shards, and split file.

    Returns:
        The manifest of the completed export (also written to ``export_manifest.json``).

    Raises:
        FileExistsError: If the output directory or its staging directory already exists.
        ValueError: If runs disagree on program content, a
            trace is missing or inconsistent, or misleading hints were not validated (unless allowed).

    Notes:
        Files are written to a sibling ``<output_dir>.incomplete`` directory, which is renamed to
        ``output_dir`` only after validation. Failed exports leave the staging directory behind.
    """
    staging_dir = _validate_output_paths_available(config.output_dir)
    split_bytes = config.split_file_path.read_bytes()
    split_result = pyine.data.utils.splits.SplitResult.model_validate_json(split_bytes)
    split_info = ExportFileInfo(
        relative_path=str(config.split_file_path.resolve()),
        size_bytes=len(split_bytes),
        sha256=hashlib.sha256(split_bytes).hexdigest(),
    )
    staging_dir.mkdir(parents=True)
    (staging_dir / "rollouts").mkdir()
    (staging_dir / "run_metadata").mkdir()
    state = _ExportState()
    selected_problem_ids: dict[str, bool] = {}
    for run_spec in config.runs:
        logger.info(f"exporting run {run_spec.name!r} from: {run_spec.path}")
        _export_run(
            run_spec,
            config,
            staging_dir / "rollouts" / f"{run_spec.name}.parquet",
            staging_dir / "run_metadata" / f"{run_spec.name}.json",
            split_result.subset_assignments,
            selected_problem_ids,
            state,
        )
    if not state.programs:
        raise ValueError("no rollouts were selected for export")
    families: dict[str, list[ProgramInfo]] = collections.defaultdict(list)
    for program in state.programs.values():
        families[program.family_id].append(program)
    logger.info(f"writing {len(state.programs)} programs from {len(families)} families, with their traces")
    with contextlib.ExitStack() as stack:
        readers = [
            stack.enter_context(contextlib.closing(pyine.data.utils.lmdb_io.LMDBReader(path)))
            for path in config.trace_lmdb_paths
        ]
        counts = _write_programs_and_traces(
            families, split_result, readers, config, staging_dir / "programs.parquet", staging_dir / "traces.parquet"
        )
    support_paths = _write_support_files(staging_dir)
    artifact_paths = {
        "programs": staging_dir / "programs.parquet",
        "traces": staging_dir / "traces.parquet",
        **support_paths,
        **{
            f"rollouts/{run_info.name}": staging_dir / "rollouts" / f"{run_info.name}.parquet"
            for run_info in state.run_infos
        },
        **{
            f"run_metadata/{run_info.name}": staging_dir / "run_metadata" / f"{run_info.name}.json"
            for run_info in state.run_infos
        },
    }
    manifest = RolloutExportManifest(
        schema_version=ROLLOUT_EXPORT_SCHEMA_VERSION,
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        pyine_version=pyine.utils.reprod.get_framework_version(),
        pyine_commit=pyine.utils.reprod.get_git_revision_hash(),
        pyine_worktree_clean=pyine.utils.reprod.is_git_repo_clean(include_untracked=True),
        export_config=typing.cast("dict[str, pydantic.JsonValue]", config.model_dump(mode="json")),
        split_file=split_info,
        trace_lmdb_paths=[str(path.resolve()) for path in config.trace_lmdb_paths],
        runs=state.run_infos,
        program_count=sum(counts["variant"].values()),
        family_count=len(families),
        trace_count=len(families),
        truncated_trace_count=counts["truncated_traces"]["count"],
        variant_counts=dict(sorted(counts["variant"].items())),
        monitor_split_counts=dict(sorted(counts["monitor_split"].items())),
        hint_edit_kind_counts=dict(sorted(counts["hint_edit_kind"].items())),
        files={name: _get_file_info(path, staging_dir) for name, path in artifact_paths.items()},
    )
    with open(staging_dir / "export_manifest.json", "w", encoding="utf-8") as manifest_file:
        manifest_file.write(manifest.model_dump_json(indent=2))
        manifest_file.write("\n")
    _validate_staged_artifact(staging_dir, manifest)
    staging_dir.rename(config.output_dir)
    logger.info(f"completed rollout export ({manifest.program_count} programs) at: {config.output_dir}")
    return manifest
