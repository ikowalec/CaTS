from __future__ import annotations

import ast
from pathlib import Path


def _allowlisted_analysis_operations(tasks_path: Path) -> set[str]:
    tree = ast.parse(tasks_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_validate_analysis_request":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "schemas" for t in stmt.targets)
                    and isinstance(stmt.value, ast.Dict)
                ):
                    return {
                        key.value
                        for key in stmt.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    }
    raise AssertionError("Could not locate schemas dict in _validate_analysis_request")


def test_glossary_covers_all_allowlisted_operations_and_core_entrypoints():
    repo_root = Path(__file__).resolve().parents[2]
    glossary = (repo_root / "GLOSSARY.md").read_text(encoding="utf-8")
    ops = _allowlisted_analysis_operations(repo_root / "reaction_hub" / "jobs" / "tasks.py")

    assert ops
    missing = sorted(op for op in ops if f"`{op}`" not in glossary and f'"{op}"' not in glossary)
    assert not missing, f"Operations missing from GLOSSARY.md: {missing}"
    for entry in ("enqueue_artifact_ingest", "sync_hpc_jobs", "ingest_workflow_outputs"):
        assert entry in glossary
