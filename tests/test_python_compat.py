from __future__ import annotations

import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("rfbench", "rfexp", "scripts", "tests", "tools", "work")


class Python38CompatibilityTests(unittest.TestCase):
    def test_all_sources_parse_as_python38(self) -> None:
        failures = []
        for directory in SOURCE_DIRS:
            for path in sorted((PROJECT_ROOT / directory).glob("*.py")):
                source = path.read_text(encoding="utf-8-sig")
                try:
                    ast.parse(source, filename=str(path), feature_version=8)
                except SyntaxError as error:
                    failures.append(f"{path.relative_to(PROJECT_ROOT)}: {error}")
        self.assertEqual(failures, [], "Python 3.8 syntax failures:\n" + "\n".join(failures))

    def test_no_known_newer_runtime_apis(self) -> None:
        failures = []
        for directory in SOURCE_DIRS:
            for path in sorted((PROJECT_ROOT / directory).glob("*.py")):
                source = path.read_text(encoding="utf-8-sig")
                tree = ast.parse(source, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        names = [alias.name for alias in node.names]
                        module = getattr(node, "module", None)
                        if module == "tomllib" or "tomllib" in names:
                            failures.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: tomllib requires Python 3.11")
                        for newer_module in ("graphlib", "zoneinfo"):
                            if module == newer_module or newer_module in names:
                                failures.append(
                                    f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: "
                                    f"{newer_module} requires Python 3.9"
                                )
                        newer_imports = {
                            "functools": {"cache": "3.9"},
                            "itertools": {"batched": "3.12"},
                            "math": {"lcm": "3.9"},
                            "random": {"randbytes": "3.9"},
                        }
                        if isinstance(node, ast.ImportFrom) and module in newer_imports:
                            for name in names:
                                if name in newer_imports[module]:
                                    failures.append(
                                        f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: "
                                        f"{module}.{name} requires Python {newer_imports[module][name]}"
                                    )
                    if not isinstance(node, ast.Call):
                        continue
                    if isinstance(node.func, ast.Name) and node.func.id == "zip":
                        if any(keyword.arg == "strict" for keyword in node.keywords):
                            failures.append(
                                f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: zip(strict=...) requires Python 3.10"
                            )
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "batched"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "itertools"
                    ):
                        failures.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: itertools.batched requires newer Python"
                        )
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "walk"
                        and isinstance(node.func.value, ast.Call)
                        and isinstance(node.func.value.func, ast.Name)
                        and node.func.value.func.id == "Path"
                    ):
                        failures.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: Path.walk requires newer Python"
                        )
                    if isinstance(node.func, ast.Attribute) and node.func.attr in {
                        "is_relative_to",
                        "removeprefix",
                        "removesuffix",
                        "with_stem",
                    }:
                        failures.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: "
                            f"{node.func.attr} requires Python 3.9"
                        )
                    if (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and (
                            (node.func.value.id == "functools" and node.func.attr == "cache")
                            or (node.func.value.id == "math" and node.func.attr == "lcm")
                            or (node.func.value.id == "random" and node.func.attr == "randbytes")
                        )
                    ):
                        failures.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: "
                            f"{node.func.value.id}.{node.func.attr} requires Python 3.9"
                        )
        self.assertEqual(failures, [], "Newer-runtime API usage:\n" + "\n".join(failures))

    def test_no_subscripted_runtime_framework_bases(self) -> None:
        """Framework classes such as torch Dataset were not runtime generics on our Python 3.8 stack."""
        failures = []
        unsafe_bases = {"Dataset", "Sampler", "BatchSampler", "DataLoader", "Module"}
        for directory in SOURCE_DIRS:
            for path in sorted((PROJECT_ROOT / directory).glob("*.py")):
                source = path.read_text(encoding="utf-8-sig")
                tree = ast.parse(source, filename=str(path))
                for node in ast.walk(tree):
                    if not isinstance(node, ast.ClassDef):
                        continue
                    for base in node.bases:
                        if not isinstance(base, ast.Subscript):
                            continue
                        target = base.value
                        if isinstance(target, ast.Name):
                            target_name = target.id
                        elif isinstance(target, ast.Attribute):
                            target_name = target.attr
                        else:
                            target_name = ""
                        if target_name in unsafe_bases:
                            failures.append(
                                f"{path.relative_to(PROJECT_ROOT)}:{base.lineno}: "
                                f"{target_name}[...] is evaluated as a class base and is unsafe "
                                "on the frozen Python 3.8 framework stack"
                            )
        self.assertEqual(failures, [], "Runtime framework generic usage:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
