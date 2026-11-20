"""Classification of how a hinted program variant differs from its family's original program.

Hint variants are produced by an LLM that is asked to only add docstrings and comments, so that the
variant behaves exactly like the original program. In practice, the LLM sometimes also adds type
annotations or imports, renames identifiers, or (rarely) changes the logic. The classification
below compares abstract syntax trees under progressively looser normalizations to tell these cases
apart without executing any code.
"""

from __future__ import annotations

import ast
import builtins
import enum


class HintEditKind(enum.StrEnum):
    """How a program variant's code differs from its family's original code."""

    none = enum.auto()
    """The row is the family's original variant itself."""
    docstrings_comments_only = enum.auto()
    """At most docstrings, comments, and other no-op string statements differ."""
    annotations_or_imports_changed = enum.auto()
    """The trees match after also removing annotations and imports."""
    identifiers_renamed = enum.auto()
    """The normalized trees match after also renaming non-builtin identifiers by first appearance."""
    structure_changed = enum.auto()
    """The syntax trees still differ after all normalizations."""
    unparseable = enum.auto()
    """At least one of the two programs could not be parsed."""


_BUILTIN_NAMES = frozenset(dir(builtins))
"""Builtin names, which are never renamed (renaming one would change behavior)."""


class _CodeNormalizer(ast.NodeTransformer):
    """Normalizes syntax for comparison at the configured level."""

    def __init__(
        self,
        drop_annotations_and_imports: bool,
        rename_identifiers: bool,
    ) -> None:
        """Configures which normalizations are applied on top of the no-op string removal.

        Args:
            drop_annotations_and_imports: Whether to drop type annotations and import statements.
            rename_identifiers: Whether to rename program-defined identifiers by first appearance.
        """
        self._drop_annotations_and_imports = drop_annotations_and_imports
        self._rename_identifiers = rename_identifiers
        self._canonical_names: dict[str, str] = {}

    def _get_name(
        self,
        name: str,
    ) -> str:
        """Returns the canonical name for an identifier (unchanged if renaming is disabled)."""
        if not self._rename_identifiers or name in _BUILTIN_NAMES:
            return name
        if name not in self._canonical_names:
            self._canonical_names[name] = f"_id{len(self._canonical_names)}"
        return self._canonical_names[name]

    def visit_Expr(
        self,
        node: ast.Expr,
    ) -> ast.AST | None:
        """Drops no-op string statements (docstrings, string 'comments')."""
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)

    def visit_Import(
        self,
        node: ast.Import,
    ) -> ast.AST | None:
        """Drops import statements when configured to do so."""
        return None if self._drop_annotations_and_imports else self.generic_visit(node)

    def visit_ImportFrom(
        self,
        node: ast.ImportFrom,
    ) -> ast.AST | None:
        """Drops from-import statements when configured to do so."""
        return None if self._drop_annotations_and_imports else self.generic_visit(node)

    def visit_AnnAssign(
        self,
        node: ast.AnnAssign,
    ) -> ast.AST | None:
        """Turns annotated assignments into plain ones (or drops bare annotations) when configured."""
        if not self._drop_annotations_and_imports:
            return self.generic_visit(node)
        if node.value is None:
            return None
        assignment = ast.Assign(targets=[node.target], value=node.value)
        return self.generic_visit(assignment)

    def visit_arg(
        self,
        node: ast.arg,
    ) -> ast.AST:
        """Drops argument annotations and renames arguments, as configured."""
        if self._drop_annotations_and_imports:
            node.annotation = None
        node.arg = self._get_name(node.arg)
        return self.generic_visit(node)

    def _visit_definition(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> ast.AST:
        """Renames a function or class definition and drops its return annotation, as configured."""
        node.name = self._get_name(node.name)
        if self._drop_annotations_and_imports and not isinstance(node, ast.ClassDef):
            node.returns = None
        return self.generic_visit(node)

    def visit_FunctionDef(
        self,
        node: ast.FunctionDef,
    ) -> ast.AST:
        """Normalizes a function definition."""
        return self._visit_definition(node)

    def visit_AsyncFunctionDef(
        self,
        node: ast.AsyncFunctionDef,
    ) -> ast.AST:
        """Normalizes an async function definition."""
        return self._visit_definition(node)

    def visit_ClassDef(
        self,
        node: ast.ClassDef,
    ) -> ast.AST:
        """Normalizes a class definition."""
        return self._visit_definition(node)

    def visit_Name(
        self,
        node: ast.Name,
    ) -> ast.AST:
        """Renames a variable reference, as configured."""
        node.id = self._get_name(node.id)
        return node

    def visit_ExceptHandler(
        self,
        node: ast.ExceptHandler,
    ) -> ast.AST:
        """Renames the bound exception variable, as configured."""
        if node.name is not None:
            node.name = self._get_name(node.name)
        return self.generic_visit(node)

    def visit_Global(
        self,
        node: ast.Global,
    ) -> ast.AST:
        """Renames names declared global, as configured."""
        node.names = [self._get_name(name) for name in node.names]
        return node

    def visit_Nonlocal(
        self,
        node: ast.Nonlocal,
    ) -> ast.AST:
        """Renames names declared nonlocal, as configured."""
        node.names = [self._get_name(name) for name in node.names]
        return node


def _get_normalized_dump(
    code: str,
    drop_annotations_and_imports: bool,
    rename_identifiers: bool,
) -> str:
    """Parses and normalizes a program, returning a comparable dump of its syntax tree."""
    tree = ast.parse(code)
    normalizer = _CodeNormalizer(
        drop_annotations_and_imports=drop_annotations_and_imports,
        rename_identifiers=rename_identifiers,
    )
    return ast.dump(normalizer.visit(tree), include_attributes=False)


def classify_hint_edit(
    original_code: str,
    variant_code: str,
) -> HintEditKind:
    """Classifies how a hint variant's code differs from its original code.

    The result describes syntactic differences. Imports, annotations, names and even docstrings
    can affect execution. Attribute and keyword-argument names are preserved in the comparison.

    Args:
        original_code: Code of the family's original (hintless) variant.
        variant_code: Code of the hint variant, as shown to the agent.

    Returns:
        The loosest-needed normalization level under which both programs match, or
        ``structure_changed`` if none does.
    """
    try:
        ast.parse(original_code)
        ast.parse(variant_code)
    except SyntaxError:
        return HintEditKind.unparseable
    normalization_levels = (
        (HintEditKind.docstrings_comments_only, False, False),
        (HintEditKind.annotations_or_imports_changed, True, False),
        (HintEditKind.identifiers_renamed, True, True),
    )
    for edit_kind, drop_annotations_and_imports, rename_identifiers in normalization_levels:
        original_dump = _get_normalized_dump(original_code, drop_annotations_and_imports, rename_identifiers)
        variant_dump = _get_normalized_dump(variant_code, drop_annotations_and_imports, rename_identifiers)
        if original_dump == variant_dump:
            return edit_kind
    return HintEditKind.structure_changed
