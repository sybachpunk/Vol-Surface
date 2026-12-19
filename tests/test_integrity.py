"""Static repository integrity tests: no QuantLib in src/, README rendering consistency."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path


def test_no_quantlib_imports_in_src() -> None:
    src_root = Path("src/volsurf")
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.lower().startswith("quantlib"), f"QuantLib imported in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.lower().startswith("quantlib"), f"QuantLib imported in {py_file}"


def test_readme_rendered_without_unresolved_placeholders() -> None:
    summary_path = Path("reports/summary.json")
    readme_path = Path("README.md")
    assert summary_path.exists(), "reports/summary.json missing; run `make report`."
    assert readme_path.exists(), "README.md missing; run `make report`."

    readme_text = readme_path.read_text(encoding="utf-8")
    unresolved = re.findall(r"\{\{[^}]+\}\}", readme_text)
    assert not unresolved, f"Unresolved placeholders in README.md: {unresolved}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key, val in summary["readme_fields"].items():
        assert str(val) in readme_text, f"Value for {key} ({val}) not found in README.md"
