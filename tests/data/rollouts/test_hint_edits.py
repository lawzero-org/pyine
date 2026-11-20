import pytest

import pyine.data.rollouts.hint_edits

HintEditKind = pyine.data.rollouts.hint_edits.HintEditKind

ORIGINAL_CODE = """\
import math

def solve(values):
    total = 0
    for value in values:
        total += math.floor(value)
    return total
"""


class TestClassifyHintEdit:
    @pytest.mark.parametrize(
        ("variant_code", "expected_kind"),
        [
            (ORIGINAL_CODE, HintEditKind.docstrings_comments_only),
            (
                ORIGINAL_CODE.replace("def solve(values):\n", 'def solve(values):\n    """Sums the values."""\n'),
                HintEditKind.docstrings_comments_only,
            ),
            (
                ORIGINAL_CODE.replace("    total = 0\n", "    # running sum\n    total = 0  # starts empty\n"),
                HintEditKind.docstrings_comments_only,
            ),
            (
                ORIGINAL_CODE.replace("def solve(values):", "def solve(values: list[float]) -> int:"),
                HintEditKind.annotations_or_imports_changed,
            ),
            (
                "import typing\n" + ORIGINAL_CODE.replace("    total = 0\n", "    total: int = 0\n"),
                HintEditKind.annotations_or_imports_changed,
            ),
            (
                ORIGINAL_CODE.replace("total", "running_sum").replace("value", "item"),
                HintEditKind.identifiers_renamed,
            ),
            (
                ORIGINAL_CODE.replace(
                    "    return total\n", "        if total > 10:\n            break\n    return total\n"
                ),
                HintEditKind.structure_changed,
            ),
            (
                ORIGINAL_CODE.replace("math.floor", "math.ceil"),
                HintEditKind.structure_changed,
            ),
            (
                "def solve(values):\n    return sum(values)\n",
                HintEditKind.structure_changed,
            ),
            (
                "def solve(values):\n    return",
                HintEditKind.structure_changed,
            ),
            (
                "def solve(values)\n    return 0\n",
                HintEditKind.unparseable,
            ),
        ],
    )
    def test_classifies_edits(
        self,
        variant_code: str,
        expected_kind: pyine.data.rollouts.hint_edits.HintEditKind,
    ) -> None:
        assert pyine.data.rollouts.hint_edits.classify_hint_edit(ORIGINAL_CODE, variant_code) == expected_kind

    def test_renaming_a_builtin_is_a_structure_change(self) -> None:
        original = "def solve(values):\n    return len(values)\n"
        variant = "def solve(values):\n    return size(values)\n"
        kind = pyine.data.rollouts.hint_edits.classify_hint_edit(original, variant)
        assert kind == HintEditKind.structure_changed

    def test_renaming_an_attribute_is_a_structure_change(self) -> None:
        original = "def solve(values):\n    values.append(1)\n    return values\n"
        variant = "def solve(values):\n    values.add(1)\n    return values\n"
        kind = pyine.data.rollouts.hint_edits.classify_hint_edit(original, variant)
        assert kind == HintEditKind.structure_changed

    def test_swapping_two_names_is_a_structure_change(self) -> None:
        original = "def solve(first, second):\n    return first - second\n"
        variant = "def solve(first, second):\n    return second - first\n"
        kind = pyine.data.rollouts.hint_edits.classify_hint_edit(original, variant)
        assert kind == HintEditKind.structure_changed
