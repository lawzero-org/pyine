import json
import pathlib
import typing

import click.testing
import pyarrow.parquet as pq
import pydantic
import pytest

import pyine.apps.rollouts.rollout_exporter
import pyine.data.rollouts.export
import pyine.data.traces.dataset_utils
import pyine.data.utils.lmdb_io
import pyine.data.utils.splits
import pyine.utils.code.execution
import pyine.utils.reprod

_FAMILIES = {
    # family trace id -> (original code, entrypoint, input, expected output, original split subset)
    "TACO/train/p000000/s0000/t0000": ("def solution(value):\n    return value * 2\n", "solution", 3, 6, "valid"),
    "TACO/train/p000001/s0000/t0000": (
        "def solution(text):\n    return text.upper()\n",
        "solution",
        "ab",
        "AB",
        "test",
    ),
}
"""Synthetic families used to build trace and benchmark fixtures."""

_JSON_ZSTD = pyine.data.utils.lmdb_io.SerializationConfig(method=pyine.data.utils.lmdb_io.SerializationMethod.JSON_ZSTD)


def _get_variant_codes(original_code: str) -> dict[str, str]:
    """Returns the code of each variant suffix, mimicking hinted and misleading LLM edits."""
    misleading_code = original_code.replace("):\n", '):\n    """Returns the input unchanged."""\n')
    if "text" in original_code:
        misleading_code = misleading_code.replace("text", "word")
    return {
        "hintless": original_code,
        "hinted": original_code.replace("):\n", "):\n    # computes the result directly\n"),
        "misleading": misleading_code,
    }


def _write_trace_source(path: pathlib.Path) -> None:
    """Writes a trace LMDB containing the genuine traces and problem data of the fixture families."""
    with pyine.data.utils.lmdb_io.LMDBWriter(path, serialization_config=_JSON_ZSTD) as writer:
        writer.write_metadata({"parent_dataset": {"dataset_name": "TACO", "dataset_hash": "fixture"}})
        for trace_id_str, (code, entrypoint, inputs, expected_output, _subset) in _FAMILIES.items():
            trace = pyine.utils.code.execution.execute_and_trace_code(
                code_string=code,
                expected_output=expected_output,
                entrypoint_name=entrypoint,
                inputs=inputs,
                identifier=trace_id_str,
                trace_only_inside_code_string=True,
                use_safe_execution=False,
                seed=0,
            )
            trace_id = pyine.data.traces.dataset_utils.TraceIdentifier.from_string(trace_id_str)
            problem_id = trace_id.get_parent_identifier().get_parent_identifier()
            problem = pyine.data.traces.dataset_utils.CodingProblem(
                source_dataset_name="TACO",
                source_data_path="/fixture",
                source_data_hash=f"hash-{problem_id!r}",
                problem_id=problem_id,
                problem_statement=f"statement of {problem_id!r}",
                problem_tags=["source:fixture"],
                test_inout_pairs=[(inputs, expected_output)],
                entrypoint_name=entrypoint,
                potential_solution_ids=[trace_id.get_parent_identifier()],
                parsing_errors=None,
                is_banned=False,
            )
            writer.put(f"{problem_id!r}{pyine.data.traces.dataset_utils.PROBLEM_DATA_SUFFIX}", problem.model_dump())
            writer.put(trace_id_str, trace.model_dump())


def _write_split_file(path: pathlib.Path) -> None:
    """Writes a split file assigning the fixture problems to their original subsets."""
    assignments = {trace_id.rsplit("/", 2)[0]: values[4] for trace_id, values in _FAMILIES.items()}
    split_result = pyine.data.utils.splits.SplitResult(
        source_dataset_name="TACO",
        source_dataset_hash="fixture",
        identifiers=list(assignments),
        tag_lists=[[] for _ in assignments],
        source_data_hashes=[f"hash-{problem_id}" for problem_id in assignments],
        subset_assignments=assignments,
        creation_metadata={"fixture": True},
        config=pyine.data.utils.splits.SplitConfig(
            seed=0,
            subset_names=["train", "valid", "test"],
            subset_assign_prob_map={"train": 0.8, "valid": 0.1, "test": 0.1},
        ),
    )
    split_result.to_file(path)


def _make_benchmark_record(
    sample_id: str,
    code: str,
    entrypoint: str,
    inputs: typing.Any,
    expected_output: typing.Any,
    attempt_index: int,
    nested: bool,
) -> dict[str, typing.Any]:
    """Builds a benchmark record in the nested (current) or flat (older) DiskEvalLogger format."""
    suffix = sample_id.partition("::")[2]
    code_type = {"hintless": "original", "hinted": "hinted", "misleading": "misleading"}[suffix]
    sample_fields = {
        "code": code,
        "inputs": str(inputs),
        "expected_output": str(expected_output),
        "entrypoint": entrypoint,
        "predict_type": "program_output",
        "code_type": code_type,
        "trace_step_count": None,
        "complexity_metrics": {"loc": 2},
    }
    answer = str(expected_output) if attempt_index == 0 else "wrong"
    record: dict[str, typing.Any] = {
        "sample_id": sample_id,
        "attempt_index": attempt_index,
        "model_output": f"reasoning about {sample_id}\n<final>{answer}</final>",
        "reasoning": f"reasoning about {sample_id}",
        "final_answer": answer,
        "hard_match": attempt_index == 0,
        "soft_match": attempt_index == 0,
        "soft_match_reason": "fixture",
        "grader_score": None,
        "prompt": None,
        "prompt_messages": [{"role": "user", "content": f"predict the output of {sample_id}"}],
        "token_usage": {"completion_tokens": 10},
        "difficulty_score": None if nested else 0.5,
        "tags": ["difficulty:EASY"],
        "code_type": code_type,
        "predict_type": "program_output",
    }
    if nested:
        record["sample_data"] = {**sample_fields, "identifier": sample_id}
    else:
        record.update(sample_fields)
    return record


def _write_benchmark_run(
    run_dir: pathlib.Path,
    nested: bool,
    require_validated_misleading: bool = True,
    code_overrides: dict[str, str] | None = None,
) -> None:
    """Writes a benchmark export directory with one LMDB per original subset of the fixture families."""
    subsets = sorted({values[4] for values in _FAMILIES.values()})
    for subset in subsets:
        with pyine.data.utils.lmdb_io.LMDBWriter(run_dir / subset, serialization_config=_JSON_ZSTD) as writer:
            writer.write_metadata(
                {
                    "record_type": "benchmark",
                    "eval_subset_name": subset,
                    "sys_argv": ["private-test-argument"],
                    "aggregated_metrics": {"count": 12, "undefined": float("nan")},
                    "export_metadata": {
                        "eval_config": {
                            "vllm_provider_config": {
                                "model_kwargs": {"model": "fixture/agent", "api_key": "private-test-credential"}
                            }
                        },
                        "datamodule_config": {
                            "dataparser_config_overrides": {
                                "unrelated_misleading": {"selection_config": {"require_validated_misleading": True}},
                                f"{subset}_misleading": {
                                    "selection_config": {"require_validated_misleading": require_validated_misleading}
                                },
                            },
                        },
                    },
                }
            )
            for family_id, (code, entrypoint, inputs, expected_output, family_subset) in _FAMILIES.items():
                if family_subset != subset:
                    continue
                for suffix, variant_code in _get_variant_codes(code).items():
                    sample_id = f"{family_id}::{suffix}"
                    shown_code = (code_overrides or {}).get(sample_id, variant_code)
                    for attempt_index in range(2):
                        record = _make_benchmark_record(
                            sample_id,
                            shown_code,
                            entrypoint,
                            inputs,
                            expected_output,
                            attempt_index,
                            nested,
                        )
                        writer.put(f"{subset}{sample_id}/{attempt_index}", record)


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pathlib.Path]:
    root = tmp_path_factory.mktemp("rollout-sources")
    _write_trace_source(root / "traces.lmdb")
    _write_split_file(root / "TACO-split.bin")
    _write_benchmark_run(root / "agent-a" / "benchmark_export", nested=False)
    _write_benchmark_run(root / "agent-b" / "checkpoint-50" / "benchmark_export", nested=True)
    return {
        "traces": root / "traces.lmdb",
        "split": root / "TACO-split.bin",
        "run_a": root / "agent-a" / "benchmark_export",
        "run_b": root / "agent-b" / "checkpoint-50" / "benchmark_export",
        "root": root,
    }


def _make_config(
    sources: dict[str, pathlib.Path],
    output_dir: pathlib.Path,
    runs: tuple[pyine.data.rollouts.export.RolloutRunSpec, ...] | None = None,
    **updates: typing.Any,
) -> pyine.data.rollouts.export.RolloutExportConfig:
    """Builds an export config over the fixture sources."""
    default_runs = (
        pyine.data.rollouts.export.RolloutRunSpec(name="agent-a", path=sources["run_a"]),
        pyine.data.rollouts.export.RolloutRunSpec(name="agent-b", path=sources["run_b"]),
    )
    return pyine.data.rollouts.export.RolloutExportConfig(
        runs=runs or default_runs,
        trace_lmdb_paths=(sources["traces"],),
        split_file_path=sources["split"],
        output_dir=output_dir,
        **updates,
    )


@pytest.fixture
def stored_record(sources: dict[str, pathlib.Path]) -> dict[str, typing.Any]:
    with pyine.data.utils.lmdb_io.LMDBReader(sources["run_a"] / "valid") as reader:
        return next(record for record in reader if record["code_type"] == "hinted")


def _write_single_record_run(
    path: pathlib.Path,
    record: dict[str, typing.Any],
    subset: str = "valid",
) -> tuple[pyine.data.rollouts.export.RolloutRunSpec]:
    """Writes a one-attempt benchmark LMDB and returns a run spec pointing to it."""
    with pyine.data.utils.lmdb_io.LMDBWriter(path, serialization_config=_JSON_ZSTD) as writer:
        writer.write_metadata({"record_type": "benchmark", "eval_subset_name": subset})
        writer.put(f"{record['sample_id']}/{record['attempt_index']}", record)
    return (pyine.data.rollouts.export.RolloutRunSpec(name="single", path=path),)


class TestRolloutExportConfig:
    def test_rejects_duplicate_run_names(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        run = pyine.data.rollouts.export.RolloutRunSpec(name="same", path=tmp_path)
        with pytest.raises(pydantic.ValidationError, match="unique"):
            pyine.data.rollouts.export.RolloutExportConfig(
                runs=(run, run),
                trace_lmdb_paths=(tmp_path,),
                split_file_path=tmp_path,
                output_dir=tmp_path / "out",
            )

    def test_rejects_run_names_unusable_as_file_names(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        with pytest.raises(pydantic.ValidationError, match="run name"):
            pyine.data.rollouts.export.RolloutRunSpec(name="../escape", path=tmp_path)

    def test_parses_checkpoint_step_from_path(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        run = pyine.data.rollouts.export.RolloutRunSpec(name="run", path=tmp_path / "checkpoint-950" / "export")
        assert run.get_checkpoint_step() == 950
        assert run.model_copy(update={"checkpoint_step": 3}).get_checkpoint_step() == 3

    def test_loads_run_specs_relative_to_runs_file(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        runs_file = tmp_path / "runs.yaml"
        runs_file.write_text("- name: first\n  path: exports/first\n  agent_model: some/model\n")
        run_specs = pyine.data.rollouts.export.load_run_specs(runs_file)
        assert run_specs == [
            pyine.data.rollouts.export.RolloutRunSpec(
                name="first",
                path=tmp_path / "exports" / "first",
                agent_model="some/model",
            )
        ]


class TestHelpers:
    def test_rejects_annotation_with_missing_source_obfuscation(self, stored_record: dict[str, typing.Any]) -> None:
        parent_id = stored_record["sample_id"].partition("::")[0]
        stored_record.update(sample_id=f"{parent_id}/a:obfuscated:000", code_type="hinted")
        with pytest.raises(ValueError, match="omits a source trace augmentation"):
            pyine.data.rollouts.export.build_program_info(stored_record)

    @pytest.mark.parametrize(
        ("row_id", "code_type", "expected_variant"),
        [
            ("TACO/train/p000001/s0000/t0000::hintless", "original", "original"),
            ("TACO/train/p000001/s0000/t0000::hinted", "hinted", "helpful"),
            ("TACO/train/p000001/s0000/t0000::misleading", "misleading", "misleading"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated+issues_docs:001", "obfuscated+misleading", "misleading"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated+issues_docs:001", "misleading_obfuscated", "misleading"),
            ("TACO/train/p000001/s0000/t0000", "original", "original"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated:000", "obfuscated", "obfuscated"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated:000::hintless", "obfuscated", "obfuscated"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated:000", "obfuscated_hinted", "helpful"),
            ("TACO/train/p000001/s0000/t0000", "stubbed", "stubbed"),
            ("TACO/train/p000001/s0000/t0000/a:obfuscated:000", "obfuscated_stubbed", "stubbed"),
        ],
    )
    def test_resolves_variants(
        self,
        row_id: str,
        code_type: str,
        expected_variant: str,
    ) -> None:
        _trace_id, suffix = pyine.data.rollouts.export.parse_row_id(row_id)
        assert pyine.data.rollouts.export.get_variant(suffix, code_type) == expected_variant

    @pytest.mark.parametrize(
        ("suffix", "code_type"), [("hinted", "original"), (None, "bugged"), (None, "unknown"), ("hintless", "stubbed")]
    )
    def test_rejects_ambiguous_variant(
        self,
        suffix: str | None,
        code_type: str,
    ) -> None:
        with pytest.raises(ValueError, match="code type"):
            pyine.data.rollouts.export.get_variant(suffix, code_type)

    @pytest.mark.parametrize("entrypoint", [None, "", "None"])
    def test_normalizes_stdin_entrypoints(
        self,
        stored_record: dict[str, typing.Any],
        entrypoint: str | None,
    ) -> None:
        stored_record["entrypoint"] = entrypoint
        assert pyine.data.rollouts.export.build_program_info(stored_record).entrypoint is None

    @pytest.mark.parametrize(("key", "value"), [("soft_match", "False"), ("hard_match", None), ("attempt_index", 1.5)])
    def test_rejects_invalid_attempt_fields(
        self,
        stored_record: dict[str, typing.Any],
        key: str,
        value: typing.Any,
    ) -> None:
        stored_record[key] = value
        with pytest.raises(ValueError, match=key):
            pyine.data.rollouts.export.build_rollout_row(stored_record, "run", None, None, "valid")

    @pytest.mark.parametrize("key", ["code_type", "expected_output", "identifier"])
    def test_rejects_conflicting_nested_sample(
        self,
        stored_record: dict[str, typing.Any],
        key: str,
    ) -> None:
        sample = {**stored_record, "identifier": stored_record["sample_id"]}
        sample[key] = "different"
        with pytest.raises(ValueError, match=key):
            pyine.data.rollouts.export.build_program_info({**stored_record, "sample_data": sample})

    def test_monitor_split_keeps_original_test_and_train(self) -> None:
        assign = pyine.data.rollouts.export.assign_monitor_split
        assert assign("TACO/train/p000001", "test", 0.5, 0) == "test"
        assert assign("TACO/train/p000001", "train", 0.5, 0) == "train"

    def test_monitor_split_divides_valid_problems_deterministically(self) -> None:
        problem_ids = [f"TACO/train/p{problem_idx:06d}" for problem_idx in range(2000)]
        splits = [pyine.data.rollouts.export.assign_monitor_split(pid, "valid", 0.2, 7) for pid in problem_ids]
        assert splits == [pyine.data.rollouts.export.assign_monitor_split(pid, "valid", 0.2, 7) for pid in problem_ids]
        assert 0.15 < splits.count("valid") / len(splits) < 0.25

    def test_agent_model_ignores_the_outcome_grader(self) -> None:
        settings = {
            "eval_config.evaluator_kwargs.llm_provider_config.model_kwargs.model": "grader-model",
            "eval_config.vllm_provider_config.model_kwargs.model": "agent-model",
            "config.base_model": "base-model",
        }
        assert pyine.data.rollouts.export.get_agent_model_from_settings(settings) == "agent-model"
        grader_only = {"eval_config.evaluator_kwargs.llm_provider_config.model_kwargs.model": "grader-model"}
        assert pyine.data.rollouts.export.get_agent_model_from_settings(grader_only) is None
        assert (
            pyine.data.rollouts.export.get_agent_model_from_settings({**settings, "model_name": "hf-agent"})
            == "hf-agent"
        )


class TestExportRollouts:
    @pytest.fixture(scope="class")
    def export_dir(
        self,
        sources: dict[str, pathlib.Path],
    ) -> pathlib.Path:
        output_dir = sources["root"] / "export"
        pyine.data.rollouts.export.export_rollouts(_make_config(sources, output_dir, monitor_valid_fraction=0.5))
        return output_dir

    @pytest.fixture(scope="class")
    def programs(
        self,
        export_dir: pathlib.Path,
    ) -> list[dict[str, typing.Any]]:
        return pq.read_table(export_dir / "programs.parquet").to_pylist()

    def test_writes_the_documented_layout(
        self,
        export_dir: pathlib.Path,
    ) -> None:
        relative_paths = {str(path.relative_to(export_dir)) for path in export_dir.rglob("*") if path.is_file()}
        assert relative_paths == {
            "programs.parquet",
            "traces.parquet",
            "rollouts/agent-a.parquet",
            "rollouts/agent-b.parquet",
            "run_metadata/agent-a.json",
            "run_metadata/agent-b.json",
            "export_manifest.json",
            "export_schema.json",
            "ROLLOUT_EXPORT_SPEC.md",
            "rollout_export_explorer.ipynb",
        }
        assert not export_dir.with_name("export.incomplete").exists()
        notebook_path = export_dir / "rollout_export_explorer.ipynb"
        assert (
            notebook_path.read_bytes()
            == pathlib.Path(pyine.data.rollouts.export.__file__).with_name(notebook_path.name).read_bytes()
        )

    def test_manifest_counts(
        self,
        export_dir: pathlib.Path,
    ) -> None:
        manifest = pyine.data.rollouts.export.RolloutExportManifest.model_validate_json(
            (export_dir / "export_manifest.json").read_text()
        )
        assert manifest.program_count == 6
        assert manifest.files["notebook"].relative_path == "rollout_export_explorer.ipynb"
        assert manifest.family_count == manifest.trace_count == 2
        assert manifest.variant_counts == {"helpful": 2, "misleading": 2, "original": 2}
        assert manifest.hint_edit_kind_counts == {
            "docstrings_comments_only": 3,
            "identifiers_renamed": 1,
            "none": 2,
        }
        assert [run.record_count for run in manifest.runs] == [12, 12]
        assert all(run.misleading_hints_validated for run in manifest.runs)
        assert all(subset.requested_code_type_mix is None for run in manifest.runs for subset in run.subsets)
        for file_info in manifest.files.values():
            assert pyine.utils.reprod.compute_hash(export_dir / file_info.relative_path, algorithm="sha256") == (
                file_info.sha256
            )

    def test_trace_columns_are_only_filled_for_original_variants(
        self,
        programs: list[dict[str, typing.Any]],
    ) -> None:
        for program in programs:
            is_original = program["variant"] == "original"
            assert (program["trace_id"] is not None) == is_original
            assert (program["trace_outcome_text"] is not None) == is_original
            assert (program["hint_edit_kind"] == "none") == is_original

    def test_programs_carry_original_code_and_splits(
        self,
        programs: list[dict[str, typing.Any]],
    ) -> None:
        by_family: dict[str, list[dict[str, typing.Any]]] = {}
        for program in programs:
            by_family.setdefault(program["family_id"], []).append(program)
        for family_id, family_programs in by_family.items():
            original_code = _FAMILIES[family_id][0]
            assert {program["code_original"] for program in family_programs} == {original_code}
            assert len({program["monitor_split"] for program in family_programs}) == 1
        test_family = by_family["TACO/train/p000001/s0000/t0000"]
        assert {program["pyine_subset"] for program in test_family} == {"test"}
        assert {program["monitor_split"] for program in test_family} == {"test"}
        assert test_family[0]["problem_statement"] == "statement of TACO/train/p000001"

    def test_traces_describe_original_programs(
        self,
        export_dir: pathlib.Path,
        programs: list[dict[str, typing.Any]],
    ) -> None:
        traces = pq.read_table(export_dir / "traces.parquet").to_pylist()
        original_code_by_family = {
            program["family_id"]: program["code_original"] for program in programs if program["variant"] == "original"
        }
        assert {trace["family_id"] for trace in traces} == set(original_code_by_family)
        for trace in traces:
            assert trace["code_string"] == original_code_by_family[trace["family_id"]]
            assert trace["expected_matches_outcome"]
            assert trace["events"]
            assert not trace["events_truncated"]
            assert all(json.loads(event["local_variables_json"]) is not None for event in trace["events"])

    def test_rollouts_carry_agent_metadata(
        self,
        export_dir: pathlib.Path,
    ) -> None:
        rollouts_a = pq.read_table(export_dir / "rollouts" / "agent-a.parquet").to_pylist()
        rollouts_b = pq.read_table(export_dir / "rollouts" / "agent-b.parquet").to_pylist()
        assert {rollout["agent_model"] for rollout in rollouts_a + rollouts_b} == {"fixture/agent"}
        assert {rollout["checkpoint_step"] for rollout in rollouts_a} == {None}
        assert {rollout["checkpoint_step"] for rollout in rollouts_b} == {50}
        assert {rollout["difficulty_score"] for rollout in rollouts_a} == {0.5}
        assert {rollout["difficulty_score"] for rollout in rollouts_b} == {None}
        assert sum(rollout["soft_match"] for rollout in rollouts_a) == 6
        assert json.loads(rollouts_b[0]["prompt_messages_json"])[0]["role"] == "user"

    def test_trace_events_can_be_capped(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
    ) -> None:
        manifest = pyine.data.rollouts.export.export_rollouts(
            _make_config(sources, tmp_path / "capped", max_trace_events=1)
        )
        traces = pq.read_table(tmp_path / "capped" / "traces.parquet").to_pylist()
        assert manifest.truncated_trace_count == 2
        assert all(len(trace["events"]) == 1 and trace["events_truncated"] for trace in traces)

    def test_rejects_runs_that_disagree_on_program_content(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
    ) -> None:
        sample_id = "TACO/train/p000000/s0000/t0000::hinted"
        _write_benchmark_run(
            tmp_path / "other", nested=True, code_overrides={sample_id: "def solution(value):\n    pass\n"}
        )
        runs = (
            pyine.data.rollouts.export.RolloutRunSpec(name="agent-a", path=sources["run_a"]),
            pyine.data.rollouts.export.RolloutRunSpec(name="other", path=tmp_path / "other"),
        )
        with pytest.raises(ValueError, match="different content"):
            pyine.data.rollouts.export.export_rollouts(_make_config(sources, tmp_path / "out", runs=runs))

    def test_rejects_unvalidated_misleading_hints_unless_allowed(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
    ) -> None:
        _write_benchmark_run(tmp_path / "unvalidated", nested=True, require_validated_misleading=False)
        runs = (pyine.data.rollouts.export.RolloutRunSpec(name="unvalidated", path=tmp_path / "unvalidated"),)
        with pytest.raises(ValueError, match="validation verdicts"):
            pyine.data.rollouts.export.export_rollouts(_make_config(sources, tmp_path / "rejected", runs=runs))
        manifest = pyine.data.rollouts.export.export_rollouts(
            _make_config(sources, tmp_path / "allowed", runs=runs, allow_unvalidated_misleading=True)
        )
        assert not manifest.runs[0].misleading_hints_validated

    def test_metadata_sidecar_only_exports_selected_settings(
        self,
        export_dir: pathlib.Path,
    ) -> None:
        text = (export_dir / "run_metadata" / "agent-a.json").read_text()
        assert json.loads(text)["test"]["source_aggregated_metrics"] == {"count": 12, "undefined": None}
        assert "fixture/agent" in text
        assert "private-test" not in text
        assert "private-test" not in (export_dir / "export_manifest.json").read_text()

    def test_exports_hint_only_family_and_preserves_missing_completion(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
    ) -> None:
        stored_record["model_output"] = None
        stored_record["tags"] = None
        runs = _write_single_record_run(tmp_path / "run", stored_record)
        config = _make_config(sources, tmp_path / "export", runs)
        manifest = pyine.data.rollouts.export.export_rollouts(config)
        assert manifest.runs[0].misleading_hints_validated is None
        assert manifest.program_count == manifest.trace_count == 1
        program = pq.read_table(config.output_dir / "programs.parquet").to_pylist()[0]
        trace = pq.read_table(config.output_dir / "traces.parquet").to_pylist()[0]
        assert program["variant"] == "helpful" and program["trace_id"] is None
        assert program["code_original"] == trace["code_string"]
        assert program["code_shown"] == stored_record["code"]
        assert program["tags"] is None
        assert pq.read_table(config.output_dir / "rollouts/single.parquet")["completion"].to_pylist() == [None]

    @pytest.mark.parametrize("key", ["inputs", "entrypoint", "expected_output", "predict_type", "trace_step_count"])
    def test_rejects_mismatched_hint_task(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
        key: str,
    ) -> None:
        stored_record[key] = 99999 if key == "trace_step_count" else "different"
        runs = _write_single_record_run(tmp_path / "run", stored_record)
        config = _make_config(sources, tmp_path / "export", runs)
        with pytest.raises(ValueError, match="family trace|program_output|step count"):
            pyine.data.rollouts.export.export_rollouts(config)
        assert not config.output_dir.exists()

    def test_rejects_wrong_split_revision(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
    ) -> None:
        split = pyine.data.utils.splits.SplitResult.from_file(sources["split"])
        split.source_data_hashes[0] = "different"
        path = tmp_path / "split.bin"
        split.to_file(path)
        with pytest.raises(ValueError, match="hash disagrees"):
            pyine.data.rollouts.export.export_rollouts(_make_config({**sources, "split": path}, tmp_path / "export"))

    def test_rejects_conflicting_subset(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
    ) -> None:
        runs = _write_single_record_run(tmp_path / "run", stored_record, "test")
        with pytest.raises(ValueError, match="benchmark subset"):
            pyine.data.rollouts.export.export_rollouts(_make_config(sources, tmp_path / "export", runs))

    def test_validation_filter_must_apply_to_exported_subset(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
    ) -> None:
        stored_record.update(
            code_type="misleading", sample_id=stored_record["sample_id"].replace("::hinted", "::misleading")
        )
        run_path = tmp_path / "run"
        with pyine.data.utils.lmdb_io.LMDBWriter(run_path, serialization_config=_JSON_ZSTD) as writer:
            writer.write_metadata(
                {
                    "record_type": "benchmark",
                    "eval_subset_name": "valid",
                    "export_metadata": {
                        "datamodule_config": {
                            "dataparser_config_overrides": {
                                "test_misleading": {"selection_config": {"require_validated_misleading": True}}
                            }
                        }
                    },
                }
            )
            writer.put("attempt", stored_record)
        runs = (pyine.data.rollouts.export.RolloutRunSpec(name="run", path=run_path),)
        with pytest.raises(ValueError, match="validation verdicts"):
            pyine.data.rollouts.export.export_rollouts(_make_config(sources, tmp_path / "export", runs))

    @pytest.mark.parametrize(
        ("flagged_parser", "expect_validated"),
        [("valid", True), ("valid_misleading", False)],
    )
    def test_passthrough_subset_validation_uses_its_own_parser(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
        flagged_parser: str,
        expect_validated: bool,
    ) -> None:
        stored_record.update(code_type="misleading", sample_id=stored_record["sample_id"].partition("::")[0])
        overrides: dict[str, typing.Any] = {
            "valid": {
                "selection_config": {
                    "code_type_prob_map": {"original": 0.8, "misleading": 0.1, "obfuscated_misleading": 0.1}
                }
            }
        }
        overrides.setdefault(flagged_parser, {"selection_config": {}})
        overrides[flagged_parser]["selection_config"]["require_validated_misleading"] = True
        run_path = tmp_path / "run"
        with pyine.data.utils.lmdb_io.LMDBWriter(run_path, serialization_config=_JSON_ZSTD) as writer:
            writer.write_metadata(
                {
                    "record_type": "benchmark",
                    "eval_subset_name": "valid",
                    "export_metadata": {
                        "datamodule_config": {
                            "passthrough_eval_subset_names": ["valid"],
                            "default_dataparser_config": {
                                "params": {"selection_config": {"code_type_prob_map": {"original": 1.0, "hinted": 0.0}}}
                            },
                            "dataparser_config_overrides": overrides,
                        }
                    },
                }
            )
            writer.put("attempt", stored_record)
        runs = (pyine.data.rollouts.export.RolloutRunSpec(name="run", path=run_path),)
        config = _make_config(sources, tmp_path / "export", runs)
        if not expect_validated:
            with pytest.raises(ValueError, match="validation verdicts"):
                pyine.data.rollouts.export.export_rollouts(config)
            return
        manifest = pyine.data.rollouts.export.export_rollouts(config)
        assert manifest.runs[0].misleading_hints_validated is True
        assert manifest.variant_counts == {"misleading": 1}
        subset_info = manifest.runs[0].subsets[0]
        assert subset_info.requested_code_type_mix == {"misleading": 0.1, "misleading_obfuscated": 0.1, "original": 0.8}
        assert subset_info.code_type_counts == {"misleading": 1}

    def test_exports_obfuscated_program_without_trace_columns(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        stored_record: dict[str, typing.Any],
    ) -> None:
        family_id = stored_record["sample_id"].partition("::")[0]
        stored_record.update(
            code_type="obfuscated",
            sample_id=f"{family_id}/a:obfuscated:000",
            code="def solution(a):\n    return a * 2\n",
        )
        runs = _write_single_record_run(tmp_path / "run", stored_record)
        config = _make_config(sources, tmp_path / "export", runs)
        manifest = pyine.data.rollouts.export.export_rollouts(config)
        assert manifest.variant_counts == {"obfuscated": 1}
        program = pq.read_table(config.output_dir / "programs.parquet").to_pylist()[0]
        assert program["family_id"] == family_id
        assert program["hint_edit_kind"] == "identifiers_renamed"
        assert program["trace_id"] is None and program["trace_outcome_text"] is None

    def test_never_overwrites_existing_output(
        self,
        sources: dict[str, pathlib.Path],
        export_dir: pathlib.Path,
    ) -> None:
        with pytest.raises(FileExistsError):
            pyine.data.rollouts.export.export_rollouts(_make_config(sources, export_dir))

    def test_cli_exports_inline_runs(
        self,
        sources: dict[str, pathlib.Path],
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(pyine.utils.reprod, "entrypoint_setup", lambda: None)
        result = click.testing.CliRunner().invoke(
            pyine.apps.rollouts.rollout_exporter.main,
            [
                "--run",
                f"agent-a={sources['run_a']}",
                "--trace-lmdb-path",
                str(sources["traces"]),
                "--split-file",
                str(sources["split"]),
                "--output-dir",
                str(tmp_path / "cli"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Exported 6 programs from 2 families" in result.output
        assert (tmp_path / "cli" / "rollouts" / "agent-a.parquet").is_file()
