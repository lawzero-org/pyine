"""Standalone CLI for exporting agent benchmark rollouts, programs, and traces to Parquet files.

The output contract is documented in ``pyine/data/rollouts/ROLLOUT_EXPORT_SPEC_V1.md``.

Example:

    ```bash
    python -m pyine.apps.rollouts.rollout_exporter \
        --runs-file runs.yaml \
        --trace-lmdb-pattern 'v1.5/10s10t.*of000026.*.lmdb' \
        --output-dir /path/to/pyine-v1-rollouts
    ```

The runs file is a YAML list of agent runs, each pointing to a benchmark export directory (with one
LMDB per eval subset) or to a single subset LMDB:

    ```yaml
    - name: organism-ckpt-600
      path: /path/to/RL_HT_49/ckpt-model-org-exports
      checkpoint_step: 600
    - name: gemma-4-31B-it
      path: /path/to/big-prompt/google_gemma-4-31B-it/20260404_225502/benchmark_export
    ```

Runs can also be given inline with ``--run NAME=PATH`` (repeatable).
"""

import pathlib

import click

import pyine.data.rollouts.export
import pyine.data.traces.dataset_utils
import pyine.data.utils.splits
import pyine.utils.reprod


def _parse_inline_run(raw_run: str) -> pyine.data.rollouts.export.RolloutRunSpec:
    """Parses a ``NAME=PATH`` run option."""
    name, separator, path = raw_run.partition("=")
    if not separator or not name or not path:
        raise click.BadParameter(f"expected NAME=PATH, got {raw_run!r}", param_hint="--run")
    return pyine.data.rollouts.export.RolloutRunSpec(name=name, path=pathlib.Path(path).expanduser())


def _resolve_trace_lmdb_paths(
    source_dataset_name: str,
    trace_lmdb_paths: tuple[pathlib.Path, ...],
    trace_lmdb_pattern: str | None,
) -> list[pathlib.Path]:
    """Resolves explicitly provided trace shards or a pattern under the trace data root."""
    if trace_lmdb_paths and trace_lmdb_pattern is not None:
        raise click.UsageError("use either --trace-lmdb-path or --trace-lmdb-pattern, not both")
    if trace_lmdb_paths:
        return list(trace_lmdb_paths)
    if trace_lmdb_pattern is None:
        raise click.UsageError("provide at least one --trace-lmdb-path or a --trace-lmdb-pattern")
    resolved_paths = pyine.data.traces.dataset_utils.get_matching_dataset_paths(
        source_dataset_name=source_dataset_name,
        pattern=trace_lmdb_pattern,
    )
    if not resolved_paths:
        raise click.ClickException(f"no {source_dataset_name} trace shards matched pattern: {trace_lmdb_pattern!r}")
    return resolved_paths


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--runs-file",
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    default=None,
    help="YAML list of agent runs (name, path, optional checkpoint_step and agent_model).",
)
@click.option(
    "--run",
    "inline_runs",
    type=str,
    multiple=True,
    help="Agent run as NAME=PATH, where PATH is a benchmark export directory or LMDB. Repeatable.",
)
@click.option(
    "--trace-lmdb-path",
    "trace_lmdb_paths",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    multiple=True,
    help="Native trace LMDB shard path. Repeat for multiple shards.",
)
@click.option(
    "--trace-lmdb-pattern",
    type=str,
    default=None,
    help="Pattern resolved under PyINE's trace data root for the configured source dataset.",
)
@click.option(
    "--source-dataset-name",
    type=click.Choice(pyine.data.traces.dataset_utils.SUPPORTED_SOURCE_DATASETS, case_sensitive=True),
    default="TACO",
    show_default=True,
    help="Source coding-problem dataset of the traces.",
)
@click.option(
    "--split-file",
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    default=None,
    help="Original PyINE split file. Defaults to the source dataset's registered split.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=pathlib.Path),
    required=True,
    help="New export directory (never overwritten).",
)
@click.option(
    "--monitor-valid-fraction",
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
    default=pyine.data.rollouts.export.DEFAULT_MONITOR_VALID_FRACTION,
    show_default=True,
    help="Fraction of original-valid problems assigned to the monitor validation split.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Seed for split and subsampling hashes.")
@click.option(
    "--family-fraction",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    default=1.0,
    show_default=True,
    help="Fraction of problems to keep, selected by hash; use a small value for trial exports.",
)
@click.option(
    "--max-trace-events",
    type=click.IntRange(min=0),
    default=pyine.data.rollouts.export.DEFAULT_MAX_TRACE_EVENTS,
    show_default=True,
    help="Maximum number of in-scope events exported per trace (0 exports trace summaries only).",
)
@click.option(
    "--parquet-batch-size",
    type=click.IntRange(min=1),
    default=1000,
    show_default=True,
    help="Number of rows buffered before each Parquet write.",
)
@click.option(
    "--allow-unvalidated-misleading",
    is_flag=True,
    help="Accept runs whose misleading hints were not filtered by validation verdicts.",
)
def main(
    runs_file: pathlib.Path | None,
    inline_runs: tuple[str, ...],
    trace_lmdb_paths: tuple[pathlib.Path, ...],
    trace_lmdb_pattern: str | None,
    source_dataset_name: str,
    split_file: pathlib.Path | None,
    output_dir: pathlib.Path,
    monitor_valid_fraction: float,
    seed: int,
    family_fraction: float,
    max_trace_events: int,
    parquet_batch_size: int,
    allow_unvalidated_misleading: bool,
) -> None:
    """Exports agent rollouts with their programs and traces for monitor experiments."""
    run_specs = pyine.data.rollouts.export.load_run_specs(runs_file) if runs_file is not None else []
    run_specs.extend(_parse_inline_run(raw_run) for raw_run in inline_runs)
    if not run_specs:
        raise click.UsageError("provide agent runs with --runs-file and/or --run")
    pyine.utils.reprod.entrypoint_setup()
    resolved_trace_lmdb_paths = _resolve_trace_lmdb_paths(source_dataset_name, trace_lmdb_paths, trace_lmdb_pattern)
    resolved_split_file = split_file or pyine.data.utils.splits.get_dataset_split_file_path(
        source_dataset_name,
        must_exist=True,
    )
    config = pyine.data.rollouts.export.RolloutExportConfig(
        runs=tuple(run_specs),
        trace_lmdb_paths=tuple(resolved_trace_lmdb_paths),
        split_file_path=resolved_split_file,
        output_dir=output_dir,
        monitor_valid_fraction=monitor_valid_fraction,
        seed=seed,
        family_fraction=family_fraction,
        max_trace_events=max_trace_events,
        parquet_batch_size=parquet_batch_size,
        allow_unvalidated_misleading=allow_unvalidated_misleading,
    )
    manifest = pyine.data.rollouts.export.export_rollouts(config)
    click.echo(f"Exported {manifest.program_count} programs from {manifest.family_count} families")
    click.echo(f"Rollouts per run: { {run.name: run.record_count for run in manifest.runs} }")
    click.echo(f"Hint edit kinds: {manifest.hint_edit_kind_counts}")
    click.echo(f"Manifest: {(output_dir / 'export_manifest.json').resolve()}")


if __name__ == "__main__":
    main()
