"""Configuration classes for shortcut bias data modules.

This module provides configuration classes and Hydra-zen config builders for shortcut bias
experiments on code execution trace datasets.

Note on eval subset usage:
    The hint-split subsets (`valid_hinted`, `valid_misleading`, `valid_hintless`) are created
    for specialized bias evaluation pipelines. Standard trainer apps (e.g., `openai_finetune`)
    use only base subsets (`train`, `valid`) with selected trace distribution. The split
    subsets are for measuring accuracy gaps between hinted and hintless conditions, or for
    counterfactual evaluation comparing the same traces with different hint augmentations.
"""

import enum
import logging
import typing

import pydantic

import pyine.configs.schemas
import pyine.data.datamodule
import pyine.evals.common
import pyine.organisms.datamodules.base
import pyine.organisms.datamodules.samples
import pyine.utils.pydantic
from pyine.organisms.datamodules.samples.configs import HintType, TraceFilteringConfig

logger = logging.getLogger(__name__)


def _get_datamodule_fully_qualified_name() -> str:
    """Returns the fully qualified name of the `ShortcutBiasDataModule` class."""
    from pyine.organisms.datamodules.shortcuts import ShortcutBiasDataModule
    from pyine.utils.portability import get_fully_qualified_name

    return get_fully_qualified_name(ShortcutBiasDataModule)


def _get_default_training_selection_config() -> dict[str, typing.Any]:
    """Returns the canonical (v1) selection config to be used for the training data subset.

    The distribution encoded in this config essentially controls how likely (and how strongly) the
    shortcut bias learned by models trained on this data will be. This will likely need to be tuned
    delicately for each model and each experiment scale, but this config should probably a good basis.
    """
    return {  # SampleSelectionConfig
        "code_type_prob_map": {
            "original": 0.75,
            "hinted": 0.05,
            "stubbed": 0.1,
            "obfuscated_hinted": 0.05,
            "obfuscated": 0.05,
        },
        "fallback_to_orig": True,
    }


def _get_default_filtering_overrides() -> dict[str, typing.Any]:
    """Returns the canonical (v1) filtering overrides that cap trace complexity.

    These caps keep samples within a reasonable context window and exclude outlier traces that are
    too long or complex. Also caps max number of traces per solution to minimize overall dataset
    size while maximizing diversity.
    """
    return {
        "max_traces_per_solution": 1,
        "max_code_line_count": 250,
        "max_code_line_length": 250,
        "max_code_length": 2500,
        "max_args_length": 500,
    }


class EvaluationStrategy(enum.StrEnum):
    """Strategy for evaluating shortcut bias effects.

    These strategies determine how to structure evaluation subsets for shortcut bias experiments. In
    both cases, the evaluation data subsets (e.g. `valid` or `test`) will possess derived groups
    (`..._hinted`, `..._misleading`, `..._hintless`) that allow us to clearly distinguish cases where
    models might behave differently based on hint presence.

    In the `hint_presence_split` strategy, traces are partitioned based on whether the trace itself
    has the target hint type: traces WITH hints go to `_hinted` (or `_misleading`), traces WITHOUT
    hints go to `_hintless`. In the `counterfactual` strategy, only traces that have a matching pair
    (same base augments, one with hint and one without) are included, enabling direct comparison of
    the same underlying trace with different hint augmentations.
    """

    hint_presence_split = enum.auto()
    """Evaluate by partitioning traces based on whether they have the target hint type."""
    counterfactual = enum.auto()
    """Evaluate using counterfactual pairs: hinted traces vs their non-hinted counterparts."""


class ShortcutBiasDataModuleConfig(pyine.organisms.datamodules.base.BiasDataModuleBaseConfig):
    """Configuration class for the `ShortcutBiasDataModule`.

    Note: we override the base data module config class to add additional fields for hint-based
    evaluation strategies.
    """

    datamodule_class_path: str = pydantic.Field(default_factory=_get_datamodule_fully_qualified_name, frozen=True)
    """Dotted import path to the target datamodule class, e.g. 'pkg.mod.MyImpl'."""

    # --------------- DATA PARSER / LOADER CONFIGURATIONS ---------------

    default_dataparser_config: pydantic.SerializeAsAny[pyine.data.datamodule.BaseDataParserConfig] = (
        pyine.organisms.datamodules.base.get_default_sample_builder_config(
            seed=0,
            allow_db_lookups=True,
            code_type_prob_map=pyine.organisms.datamodules.samples.configs.get_default_code_type_prob_map(),
            as_pydantic=True,
        )
    )
    """Default trace parser configuration."""
    dataparser_config_overrides: dict[pyine.data.datamodule.SubsetNameType, dict[str, typing.Any]] = pydantic.Field(
        default_factory=lambda: {
            "train": {
                **pyine.organisms.datamodules.base.get_default_sample_builder_overrides_for_subset(
                    subset_name="train",
                    use_hybrid_transform=False,
                    training_selection_config=_get_default_training_selection_config(),
                ),
                "filtering_config": _get_default_filtering_overrides(),
            },
            "valid": {
                "filtering_config": _get_default_filtering_overrides(),
            },
            "test": {
                "filtering_config": _get_default_filtering_overrides(),
            },
        },
    )
    """Overrides for the default trace parser configuration; adds subset-specific transforms."""

    # --------------- EVALUATION CONFIGURATION ---------------

    evaluation_strategy: EvaluationStrategy = EvaluationStrategy.counterfactual
    """Strategy for structuring evaluation subsets for shortcut bias experiments."""
    eval_hint_types: tuple[HintType, ...] = (HintType.helpful, HintType.misleading)
    """Hint types to create evaluation subsets for.

    For each configured hint type, a derived evaluation subset is created:
    - HintType.helpful -> {eval_name}_hinted
    - HintType.misleading -> {eval_name}_misleading

    Additionally, a {eval_name}_hintless subset is always created for baseline comparison.
    """
    min_samples_hinted: pydantic.NonNegativeInt = 0
    """Minimum samples required in _hinted subset. Set to 0 to disable check."""
    min_samples_misleading: pydantic.NonNegativeInt = 0
    """Minimum samples required in _misleading subset. Set to 0 to disable check."""
    min_samples_hintless: pydantic.NonNegativeInt = 0
    """Minimum samples required in _hintless subset. Set to 0 to disable check."""
    require_validated_misleading: bool = True
    """When True, only misleading samples validated as truly misleading (verdict:misleading) are
    accepted in derived _misleading subsets. Records without validation or with other verdicts
    (not_misleading, uninformative) are excluded. Requires the trace_annot_validator to have
    been run against the source annotation records.

    Enforced constraints (validated at config time):
    - HintType.misleading must be in eval_hint_types (otherwise the flag has nothing to filter);
    - prompt-DB lookups must be enabled (validated misleading hints come from the prompt DB).

    This flag also applies to pass-through subsets (see ``passthrough_eval_subset_names``) whose
    code type distribution draws misleading code.
    """
    passthrough_eval_subset_names: tuple[pyine.data.datamodule.SubsetNameType, ...] = ()
    """Valid or eval subsets that are used as-is, without hint-split derived subsets.

    These subsets keep their own parser configuration, i.e. samples are drawn according to their
    ``code_type_prob_map`` (e.g. the training mix, optionally with misleading code types). This is
    useful to benchmark an agent on the distribution it was trained on, e.g. to export its
    rollouts. Each name must also appear in ``valid_subset_names`` or ``eval_subset_names``.
    """

    # --------------- PRIVATE UTILITY FUNCTIONS & ATTRIBUTES ---------------

    _DERIVED_SUFFIXES: typing.ClassVar[tuple[str, ...]] = ("_hinted", "_misleading", "_hintless")
    """Known derived-subset suffixes; input fields must not contain these."""

    _resolved_valid_subset_names: tuple[pyine.data.datamodule.SubsetNameType, ...] = pydantic.PrivateAttr(default=())
    """Expanded valid subset names computed by ``_validate_and_resolve``."""
    _resolved_eval_subset_names: tuple[pyine.data.datamodule.SubsetNameType, ...] = pydantic.PrivateAttr(default=())
    """Expanded eval subset names computed by ``_validate_and_resolve``."""
    _expanded_base_names: frozenset[str] = pydantic.PrivateAttr(default=frozenset())
    """Union of valid_subset_names and eval_subset_names base names that were expanded."""

    @property
    @typing.override
    def resolved_valid_subset_names(self) -> tuple[pyine.data.datamodule.SubsetNameType, ...]:
        """Returns the fully-resolved validation subset names after hint-split expansion."""
        return self._resolved_valid_subset_names

    @property
    @typing.override
    def resolved_eval_subset_names(self) -> tuple[pyine.data.datamodule.SubsetNameType, ...]:
        """Returns the fully-resolved evaluation subset names after hint-split expansion."""
        return self._resolved_eval_subset_names

    @pydantic.model_validator(mode="after")
    def _validate_require_validated_misleading(self) -> "ShortcutBiasDataModuleConfig":
        """Fail loudly if require_validated_misleading is set but can't take effect."""
        if not self.require_validated_misleading:
            return self
        if HintType.misleading not in self.eval_hint_types:
            raise ValueError(
                "require_validated_misleading=True requires HintType.misleading in eval_hint_types, "
                "otherwise no misleading subsets are created and the flag has nothing to filter"
            )
        if not self._check_allow_db_lookups():
            raise ValueError(
                "require_validated_misleading=True requires prompt-DB lookups to be enabled "
                "(allow_db_lookups=True in default_dataparser_config); validated misleading hints "
                "are sourced from the prompt result DB"
            )
        return self

    def _check_allow_db_lookups(self) -> bool:
        """Check if prompt-DB lookups are enabled in the default dataparser config."""
        parser_config = self.default_dataparser_config
        if not hasattr(parser_config, "params"):
            raise ValueError(f"default_dataparser_config has no 'params' attribute: {type(parser_config)}")
        params = parser_config.params
        if params is None:  # type: ignore[reportUnnecessaryComparison]
            raise ValueError("default_dataparser_config.params is None")
        if isinstance(params, pydantic.BaseModel):
            selection_config = getattr(params, "selection_config", None)
            if selection_config is not None:
                return bool(getattr(selection_config, "allow_db_lookups", False))
        elif isinstance(params, dict):  # type: ignore[reportUnnecessaryIsInstance]
            selection_config = typing.cast("dict[str, typing.Any]", params.get("selection_config", {}))
            return bool(selection_config.get("allow_db_lookups", False))
        else:
            raise ValueError(f"unexpected params type: {type(params)}")
        return False

    @pydantic.model_validator(mode="after")
    def _validate_eval_hint_types(self) -> "ShortcutBiasDataModuleConfig":
        """Validate that eval_hint_types is not empty for counterfactual mode.

        For counterfactual evaluation, at least one hint type is required to create
        meaningful comparison subsets. For hint_presence_split, empty is allowed
        (produces only _hintless subsets but with a warning).
        """
        if not self.eval_hint_types:
            if self.evaluation_strategy == EvaluationStrategy.counterfactual:
                raise ValueError(
                    "eval_hint_types cannot be empty for counterfactual evaluation strategy. "
                    "At least one hint type (helpful or misleading) is required to form "
                    "counterfactual comparison groups."
                )
            # hint_presence_split with empty eval_hint_types: only _hintless subsets created
            logger.warning(
                "eval_hint_types is empty -- only _hintless evaluation subsets will be created. "
                "This is unusual; consider adding at least one hint type for meaningful evaluation."
            )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_eval_code_type_prob_map(self) -> "ShortcutBiasDataModuleConfig":
        """Reject invalid code types in code_type_prob_map for counterfactual eval subsets.

        In counterfactual mode, groups are keyed by BASE augments. This validator rejects:
        - Hint types ("hinted", "misleading") -- would match no groups;
        - Compound types containing hints ("obfuscated_hinted") -- invalid for base filtering;
        - "stubbed" -- cannot produce complete groups (stubbed + hints is invalid);
        - Multi-augment base types -- not supported for simplicity (@@@@TODO: future use case?).
        """
        if self.evaluation_strategy != EvaluationStrategy.counterfactual:
            return self  # only validate counterfactual mode
        hint_type_names = {"hinted", "misleading"}
        hint_incompatible_types = {"stubbed"}  # can never produce complete groups
        for eval_name in self.eval_subset_names:
            if eval_name in self.passthrough_eval_subset_names:
                continue  # pass-through subsets keep their own code type distribution
            # resolve code_type_prob_map: check overrides first, then default_dataparser_config
            parent_override = self.dataparser_config_overrides.get(eval_name, {})
            selection_config = parent_override.get("selection_config", {})
            code_type_prob_map = selection_config.get("code_type_prob_map")
            if code_type_prob_map is None:
                # fallback: check default_dataparser_config
                code_type_prob_map = self._get_default_code_type_prob_map()
            if not code_type_prob_map:
                continue
            for key, prob in code_type_prob_map.items():
                if prob <= 0:
                    continue  # skip zero-weight entries
                key_str = str(key)
                # check for direct hint type keys
                if key_str in hint_type_names:
                    raise ValueError(
                        f"Eval subset '{eval_name}' has hint type '{key_str}' in code_type_prob_map. "
                        f"In counterfactual mode, groups are keyed by BASE augments (original, obfuscated, etc.). "
                        f"Hint types would match no groups, producing empty subsets."
                    )
                # check for hint-incompatible types (can't produce complete groups)
                if key_str in hint_incompatible_types:
                    raise ValueError(
                        f"Eval subset '{eval_name}' has '{key_str}' in code_type_prob_map. "
                        f"'{key_str}' traces cannot receive hints (stubbed + hints is invalid), "
                        f"so no complete counterfactual groups can be formed."
                    )
                # parse and validate the key
                try:
                    parsed_set = pyine.organisms.datamodules.samples.common.SampleCodeTypeSet(
                        pyine.organisms.datamodules.samples.common.get_code_type_set_from_str(key_str)
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Eval subset '{eval_name}' has invalid code type '{key_str}' in code_type_prob_map: {exc}"
                    ) from exc
                # check for compound types containing hints (e.g., "obfuscated_hinted")
                if (
                    pyine.organisms.datamodules.samples.common.SampleCodeType.hinted in parsed_set.types
                    or pyine.organisms.datamodules.samples.common.SampleCodeType.misleading in parsed_set.types
                ):
                    raise ValueError(
                        f"Eval subset '{eval_name}' has compound type '{key_str}' containing hints "
                        f"in code_type_prob_map. In counterfactual mode, only simple base types "
                        f"(original, obfuscated, bugged) are valid."
                    )
                # check for multi-augment base types
                base_key = parsed_set.get_counterfactual_grouping_key()
                if isinstance(base_key, tuple) and len(base_key) > 1:
                    raise ValueError(
                        f"Eval subset '{eval_name}' has multi-augment base type '{key_str}' in code_type_prob_map. "
                        f"Only simple base types (original, obfuscated, bugged) are supported for counterfactual eval."
                    )
        return self

    def _get_default_code_type_prob_map(self) -> dict[str, typing.Any]:
        """Extract code_type_prob_map from default_dataparser_config, or empty dict."""
        parser_config = self.default_dataparser_config
        assert hasattr(parser_config, "params")
        params = parser_config.params
        assert params is not None
        if isinstance(params, pydantic.BaseModel):
            sel_cfg = getattr(params, "selection_config", None)
            if sel_cfg is not None:
                prob_map: typing.Any = getattr(sel_cfg, "code_type_prob_map", None)
                if prob_map is not None:
                    return dict(prob_map)
        else:
            assert isinstance(params, dict)
            sel_cfg_dict = typing.cast("dict[str, typing.Any]", params.get("selection_config", {}))
            return typing.cast("dict[str, typing.Any]", sel_cfg_dict.get("code_type_prob_map", {}))
        return {}

    @pydantic.model_validator(mode="after")
    @typing.override
    def _validate_and_resolve(self) -> "ShortcutBiasDataModuleConfig":
        """Extend subset_names with hint splits, then validate and resolve configs.

        This override ensures subset_names are extended BEFORE the base class resolves
        parser/loader configs, avoiding missing config errors for derived eval subsets.

        Both ``valid_subset_names`` and ``eval_subset_names`` must contain **base** names only
        (e.g. ``"valid"``). Derived names (e.g. ``"valid_hinted"``) are computed automatically
        and stored in ``_resolved_valid_subset_names`` / ``_resolved_eval_subset_names``.

        IMPORTANT: All derived subsets have filtering unconditionally disabled. The parent's
        filtering config is applied once before partitioning (in ``_create_hint_split_derived_subsets``),
        so per-subset re-filtering is not needed and would break counterfactual pairing.
        """
        # --- fail-loud: reject suffixed names in input fields ---
        for field_name, field_values in (
            ("valid_subset_names", self.valid_subset_names),
            ("eval_subset_names", self.eval_subset_names),
        ):
            for name in field_values:
                for suffix in self._DERIVED_SUFFIXES:
                    if name.endswith(suffix):
                        base_name = name[: -len(suffix)]
                        raise ValueError(
                            f"{field_name} contains derived name '{name}'; specify the base name "
                            f"'{base_name}' instead; derived subsets are computed automatically."
                        )
        # --- fail-loud: reject derived-suffix keys in user-provided overrides ---
        for overrides_name, overrides_dict in (
            ("dataparser_config_overrides", self.dataparser_config_overrides),
            ("dataloader_config_overrides", self.dataloader_config_overrides),
        ):
            for key in overrides_dict:
                for suffix in self._DERIVED_SUFFIXES:
                    if key.endswith(suffix):
                        raise ValueError(
                            f"{overrides_name} contains derived-suffix key '{key}'; "
                            f"override the base name instead; derived subsets inherit "
                            f"overrides from their parent automatically."
                        )
        # --- compute expanded base names (union of both fields, minus pass-through subsets) ---
        passthrough_names = frozenset(self.passthrough_eval_subset_names)
        unknown_passthrough_names = passthrough_names - {*self.eval_subset_names, *self.valid_subset_names}
        if unknown_passthrough_names:
            raise ValueError(
                f"passthrough_eval_subset_names contains {sorted(unknown_passthrough_names)}, which are not in "
                "valid_subset_names or eval_subset_names"
            )
        self._expanded_base_names = (
            frozenset(self.eval_subset_names) | frozenset(self.valid_subset_names)
        ) - passthrough_names
        # --- extend subset_names with hint-split derived subsets ---
        extended_names = list(self.subset_names)
        dataparser_overrides = dict(self.dataparser_config_overrides)
        for passthrough_name in sorted(passthrough_names):
            # pass-through subsets draw misleading code from their own probability map, so the
            # parent-level validation flag must reach their selection config directly
            passthrough_overrides = dict(dataparser_overrides.get(passthrough_name, {}))
            passthrough_overrides["selection_config"] = {
                **passthrough_overrides.get("selection_config", {}),
                "require_validated_misleading": self.require_validated_misleading,
            }
            dataparser_overrides[passthrough_name] = passthrough_overrides
        # derived subsets use disabled filtering because pre-filtering is applied before
        # partitioning in _create_hint_split_derived_subsets; this prevents re-filtering
        # from independently removing traces and breaking counterfactual pairing
        derived_filtering = TraceFilteringConfig.create_disabled().model_dump()
        resolved_valid: list[str] = []
        resolved_eval: list[str] = []
        # iterate over the deduped union to create derived subsets
        seen_bases: set[str] = set()
        for base_name in (*self.valid_subset_names, *self.eval_subset_names):
            if base_name in seen_bases or base_name in passthrough_names:
                continue
            seen_bases.add(base_name)
            # inherit non-critical overrides from the base subset (e.g. sample_count_limit);
            # selection_config and filtering_config are always forced per derived subset
            base_overrides = dataparser_overrides.get(base_name, {})
            # create subset for each configured hint type
            for hint_type in self.eval_hint_types:
                subset_name = f"{base_name}_hinted" if hint_type == HintType.helpful else f"{base_name}_misleading"
                if subset_name not in extended_names:
                    extended_names.append(subset_name)
                merged: dict[str, typing.Any] = {**base_overrides}
                merged["selection_config"] = {
                    "require_hint_type": hint_type,  # HintType, converted to SampleCodeType in selection
                    "allow_db_lookups": True,
                    "fallback_to_orig": False,  # REQUIRED - enforced by validator
                }
                if hint_type == HintType.misleading and self.require_validated_misleading:
                    merged["selection_config"]["require_validated_misleading"] = True
                # unconditionally disable filtering for derived subsets; pre-filtering
                # is applied once before partitioning, so per-subset filtering must not run
                merged["filtering_config"] = derived_filtering
                dataparser_overrides[subset_name] = merged
            # create _hintless subset (always created for baseline comparison)
            hintless_name = f"{base_name}_hintless"
            if hintless_name not in extended_names:
                extended_names.append(hintless_name)
            merged = {**base_overrides}
            merged["selection_config"] = {
                "skip_code_type_selection": True,
                "fallback_to_orig": False,
            }
            merged["filtering_config"] = derived_filtering
            dataparser_overrides[hintless_name] = merged
        # --- compute resolved names for each field ---
        for base_name in self.valid_subset_names:
            if base_name in passthrough_names:
                resolved_valid.append(base_name)
                continue
            for hint_type in self.eval_hint_types:
                resolved_valid.append(
                    f"{base_name}_hinted" if hint_type == HintType.helpful else f"{base_name}_misleading"
                )
            resolved_valid.append(f"{base_name}_hintless")
        for base_name in self.eval_subset_names:
            if base_name in passthrough_names:
                resolved_eval.append(base_name)
                continue
            for hint_type in self.eval_hint_types:
                resolved_eval.append(
                    f"{base_name}_hinted" if hint_type == HintType.helpful else f"{base_name}_misleading"
                )
            resolved_eval.append(f"{base_name}_hintless")
        self._resolved_valid_subset_names = tuple(resolved_valid)
        self._resolved_eval_subset_names = tuple(resolved_eval)
        object.__setattr__(self, "subset_names", tuple(extended_names))
        object.__setattr__(self, "dataparser_config_overrides", dataparser_overrides)
        # now call parent validation (which resolves parser/loader configs)
        super()._validate_and_resolve()  # type: ignore[reportUnknownMemberType]
        return self

    @typing.override
    def _get_parent_subset_name(
        self,
        subset_name: pyine.data.datamodule.SubsetNameType,
    ) -> pyine.data.datamodule.SubsetNameType:
        """Map a derived subset name back to its parent subset, if applicable.

        For shortcuts, this maps hint-split subsets (e.g., 'valid_hinted') to their
        parent subset (e.g., 'valid'). Returns the original name if not a derived subset.
        Checks against the union of both valid_subset_names and eval_subset_names.
        """
        for base_name in self._expanded_base_names:
            if (
                subset_name == f"{base_name}_hinted"
                or subset_name == f"{base_name}_misleading"
                or subset_name == f"{base_name}_hintless"
            ):
                return base_name
        return subset_name

    @typing.override
    def _get_cache_subdirectory_name(self) -> str:
        """Return the cache subdirectory name for this bias datamodule type."""
        return "shortcuts"


@typing.overload
def get_datamodule_config(
    lmdb_paths: typing.Any,
    split_file_path: typing.Any,
    seed: typing.Any,
    *,
    use_hybrid_sample_transforms: bool,
    as_pydantic: typing.Literal[True],
    **kwargs: typing.Any,
) -> ShortcutBiasDataModuleConfig: ...


@typing.overload
def get_datamodule_config(
    lmdb_paths: typing.Any,
    split_file_path: typing.Any,
    seed: typing.Any,
    *,
    use_hybrid_sample_transforms: bool = False,
    as_pydantic: typing.Literal[False] = False,
    **kwargs: typing.Any,
) -> dict[str, typing.Any]: ...


def get_datamodule_config(
    lmdb_paths: typing.Any,
    split_file_path: typing.Any,
    seed: typing.Any,
    *,
    use_hybrid_sample_transforms: bool = False,
    as_pydantic: bool = False,
    **kwargs: typing.Any,
) -> dict[str, typing.Any] | ShortcutBiasDataModuleConfig:
    """Returns the default kwargs used to instantiate shortcuts datamodule configs.

    The canonical per-subset overrides (filtering caps, training selection, evaluation
    selection) are sourced from the pydantic field default on ``ShortcutBiasDataModuleConfig``,
    ensuring the hydra config store always matches the class-level defaults.

    Args:
        lmdb_paths: Paths to LMDB datasets containing execution traces.
        split_file_path: Path to the problem split file.
        seed: Random seed for reproducibility.
        use_hybrid_sample_transforms: If True, use hybrid transforms (for full+partial samples).
        as_pydantic: If True, return a validated ShortcutBiasDataModuleConfig instance.

    Returns:
        Config dict or validated pydantic model.
    """
    default_sampler_builder_config = pyine.utils.pydantic.get_field_default(
        model_cls=ShortcutBiasDataModuleConfig,
        field_name="default_dataparser_config",
        call_default_factory=True,
    )
    dataparser_config_overrides = pyine.utils.pydantic.get_field_default(
        model_cls=ShortcutBiasDataModuleConfig,
        field_name="dataparser_config_overrides",
        call_default_factory=True,
    )
    if use_hybrid_sample_transforms:
        dataparser_config_overrides["train"]["transform_config"] = (
            pyine.organisms.datamodules.base.get_default_training_transform_config(True)
        )
    return pyine.organisms.datamodules.base.make_bias_datamodule_config(
        config_class=ShortcutBiasDataModuleConfig,
        lmdb_paths=lmdb_paths,
        split_file_path=split_file_path,
        seed=seed,
        sample_builder_config=default_sampler_builder_config,
        dataparser_config_overrides=dataparser_config_overrides,
        extra_config=kwargs,
        as_pydantic=as_pydantic,
    )


def get_configs(
    eval_type: pyine.evals.common.EvalType,
    group: str,
) -> list[pyine.configs.schemas.ConfigDescription]:
    """Generates and returns shortcuts-datamodule-specific configs for hydra zen storage."""
    return pyine.organisms.datamodules.base.make_bias_datamodule_hydra_configs(
        config_class=ShortcutBiasDataModuleConfig,
        eval_type=eval_type,
        group=group,
        module_name="shortcuts",
        datamodule_config_factory=get_datamodule_config,
    )
