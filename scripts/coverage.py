"""Line coverage without a third-party dependency.

The project ships no coverage package, and a number nobody can reproduce is worse
than no number, so this walks the source with `ast`, runs the test suite under
`trace`, and counts executed lines against executable lines.
"""
from __future__ import annotations

import ast
import io
import json
import sys
import trace as trace_module
from pathlib import Path


def executable_lines(path: Path) -> set[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lines.add(node.lineno)
    return lines


def main() -> None:
    import pytest

    root = Path.cwd()
    tracer = trace_module.Trace(count=1, trace=0, ignoredirs=[sys.prefix, sys.exec_prefix])
    tracer.runfunc(pytest.main, ["-q", "tests"])
    results = tracer.results()
    executed: dict[str, set[int]] = {}
    for (filename, lineno), count in results.counts.items():
        if count:
            executed.setdefault(str(Path(filename).resolve()), set()).add(lineno)

    report = {"files": {}, "total": {"lines": 0, "covered": 0, "pct": 0.0}}
    for path in sorted((root / "src").rglob("*.py")):
        lines = executable_lines(path)
        if not lines:
            continue
        hit = lines & executed.get(str(path.resolve()), set())
        pct = round(len(hit) / len(lines) * 100, 1)
        report["files"][str(path.relative_to(root))] = {
            "lines": len(lines), "covered": len(hit), "pct": pct}
        report["total"]["lines"] += len(lines)
        report["total"]["covered"] += len(hit)
    total = report["total"]
    total["pct"] = round(total["covered"] / total["lines"] * 100, 1) if total["lines"] else 0.0
    out = Path("evidence/coverage.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"coverage: {total['covered']}/{total['lines']} lines = {total['pct']}%  (evidence/coverage.json)")


if __name__ == "__main__":
    main()
