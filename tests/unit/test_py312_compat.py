"""Python 3.12 compatibility of the code shipped to the server (finding J4, item K-U6).

The local environment runs Python 3.14, where annotations are evaluated lazily; the server
container runs Python 3.12, where the annotations of module-level functions, methods and class
bodies are evaluated when the definition executes. An annotation that names something defined
later in the module, or never imported, therefore passes every local test and fails at import on
the server. These tests parse every module with the Python 3.12 grammar and check, statically,
that each name used in such an annotation is bound before the definition that uses it.
"""

import ast
import builtins
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED_DIRS = ("src", "scripts", "tests")
SERVER_PYTHON = (3, 12)
BUILTIN_NAMES = frozenset(dir(builtins)) | {"__name__", "__file__", "__doc__", "__spec__", "__package__"}


def python_files() -> list[Path]:
    """Lists every Python module of the scanned folders and the entry scripts at the repository root.

    Returns:
        The module paths.
    """
    files = sorted(REPO_ROOT.glob("*.py"))
    for folder in SCANNED_DIRS:
        files.extend(p for p in sorted((REPO_ROOT / folder).rglob("*.py")) if "__pycache__" not in p.parts)
    return files


def _target_names(target: ast.AST) -> list[str]:
    """Returns the names bound by an assignment, loop or with target.

    Args:
        target: Target node.

    Returns:
        The bound names.
    """
    return [node.id for node in ast.walk(target) if isinstance(node, ast.Name)]


def _bindings(statements: list[ast.stmt]) -> dict[str, int]:
    """Finds the first line at which each name is bound in a scope (module or class body).

    Function and class bodies are not entered. A function or class is bound once its definition has
    executed, so at its last line; statements nested in if, try, with and loop blocks bind in the
    enclosing scope.

    Args:
        statements: Statements of the scope.

    Returns:
        Mapping from name to its first binding line.
    """
    bound: dict[str, int] = {}

    def bind(name: str, line: int) -> None:
        """Records a binding of a name at a line, keeping the earliest line.

        Args:
            name: Bound name.
            line: Line of the binding.
        """
        bound[name] = min(line, bound.get(name, line))

    def visit(block: list[ast.stmt]) -> None:
        """Records the bindings of a block of statements, descending into nested blocks.

        Args:
            block: Statements to visit.
        """
        for stmt in block:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bind((alias.asname or alias.name).split(".")[0], stmt.lineno)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind(stmt.name, stmt.end_lineno or stmt.lineno)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    for name in _target_names(target):
                        bind(name, stmt.lineno)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                for name in _target_names(stmt.target):
                    bind(name, stmt.lineno)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                for name in _target_names(stmt.target):
                    bind(name, stmt.lineno)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        for name in _target_names(item.optional_vars):
                            bind(name, stmt.lineno)
            elif isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
                for handler in stmt.handlers:
                    if handler.name:
                        bind(handler.name, handler.lineno)
            for field in ("body", "orelse", "finalbody"):
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit(getattr(stmt, field, []) or [])
            for handler in getattr(stmt, "handlers", []) or []:
                visit(handler.body)

    visit(statements)
    return bound


def _annotation_names(annotation: ast.expr | None) -> list[ast.Name]:
    """Returns the names read when an annotation is evaluated; string annotations are never evaluated.

    Args:
        annotation: Annotation node, or None.

    Returns:
        The loaded Name nodes.
    """
    if annotation is None:
        return []
    return [node for node in ast.walk(annotation) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)]


def _signature_annotations(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.expr | None]:
    """Returns the parameter and return annotations of a function definition.

    Args:
        func: Function definition.

    Returns:
        The annotations (None for unannotated items).
    """
    args = func.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return [p.annotation for p in params if p is not None] + [func.returns]


def eager_annotation_errors(source: str) -> list[str]:
    """Lists the names of eagerly evaluated annotations that are not bound before use.

    Python 3.12 semantics apply. Annotations inside function bodies are evaluated when the enclosing
    function runs, after the module is loaded, and are not checked; modules with
    'from __future__ import annotations' or a star import are skipped.

    Args:
        source: Module source.

    Returns:
        'line: name' strings of the offending names.
    """
    tree = ast.parse(source)
    if any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
           for n in tree.body):
        return []
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return []
    module_bound = _bindings(tree.body)
    errors: list[str] = []

    def check(names: list[ast.Name], line: int, scopes: list[dict[str, int]]) -> None:
        """Records the names of an annotation that no scope binds before a line.

        Args:
            names: Names read by the annotation.
            line: Line of the definition.
            scopes: Bindings of the enclosing scopes, innermost first.
        """
        for node in names:
            if node.id in BUILTIN_NAMES:
                continue
            if not any(scope.get(node.id, line + 1) < line for scope in scopes):
                errors.append(f"{line}: {node.id}")

    def visit(block: list[ast.stmt], scopes: list[dict[str, int]]) -> None:
        """Checks the eagerly evaluated annotations of a block of statements.

        Args:
            block: Statements to visit.
            scopes: Bindings of the enclosing scopes, innermost first.
        """
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for annotation in _signature_annotations(stmt):
                    check(_annotation_names(annotation), stmt.lineno, scopes)
            elif isinstance(stmt, ast.ClassDef):
                class_bound = _bindings(stmt.body)
                visit(stmt.body, [class_bound, *scopes])
            elif isinstance(stmt, ast.AnnAssign):
                check(_annotation_names(stmt.annotation), stmt.lineno, scopes)
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(stmt, field, []) or [], scopes)
                for handler in getattr(stmt, "handlers", []) or []:
                    visit(handler.body, scopes)

    visit(tree.body, [module_bound])
    return errors


def test_checker_flags_forward_references() -> None:
    """Checks that the checker flags forward references and accepts string annotations and bound names."""
    source = (
        "import numpy as np\n"
        "def early(x: np.ndarray) -> 'Later':\n"
        "    return x\n"
        "def broken(x: Later) -> None:\n"
        "    def inner(y: Unbound) -> None: ...\n"
        "class Later:\n"
        "    size: int = 0\n"
        "    def clone(self) -> Later: ...\n"
        "    def ok(self, other: 'Later', n: size) -> None: ...\n"
        "def fine(x: Later) -> Later: ...\n"
    )
    assert eager_annotation_errors(source) == ["4: Later", "8: Later"]


@pytest.mark.parametrize("path", python_files(), ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_module_parses_with_python_312_grammar(path: Path) -> None:
    """Checks that a module parses with the Python 3.12 grammar."""
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=SERVER_PYTHON)


@pytest.mark.parametrize("path", python_files(), ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_module_annotations_bound_before_use(path: Path) -> None:
    """Checks that every eagerly evaluated annotation of a module names a bound name."""
    assert eager_annotation_errors(path.read_text(encoding="utf-8")) == []
