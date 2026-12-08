"""
Auto-generate lj_sim/_core.pyi type stubs from the compiled Rust extension.

Usage (from anywhere, after ``maturin develop``):
    python tools/gen_stubs.py
    python tools/gen_stubs.py --check
"""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parent.parent  # repo root, one level above tools/
OUTPUT_PATH = ROOT / "lj_sim" / "_core.pyi"

FALLBACK_SIGNATURE = "(*args: Any, **kwargs: Any) -> Any"

# Field type hints for PyO3 #[pyo3(get)] / #[getter] descriptors, since PyO3
# descriptors do not expose Rust field types at runtime via __annotations__.
CLASS_FIELD_TYPES: dict[str, dict[str, str]] = {
    "SimulationResult": {
        "n_frames": "int",
        "n_particles": "int",
        "potential_energies": "list[float]",
        "virials": "list[float]",
        "acceptance_ratio": "float",
        "max_disp": "float",
        "step_size": "float",
        "trajectory_bytes": "bytes",
    },
}

# Typed signatures for PyO3 #[pyfunction] exports, since inspect.signature()
# exposes parameter names and defaults but not Rust-side types.
FUNCTION_SIGNATURES: dict[str, str] = {
    "pressure": "(n: int, box_len: float, temperature: float, virial: float) -> float",
    "run_simulation": (
        "(method: SimMethod, "
        "positions: NDArray[np.float64] | Sequence[Sequence[float]], "
        "params: object, "
        "shifted: bool = False, "
        "tail_correction: bool = True, "
        "progress: bool = True) -> SimulationResult"
    ),
}


def _format_docstring(doc: str | None, indent: str = "    ") -> list[str]:
    if not doc:
        return []
    out = [f'{indent}"""']
    for doc_line in doc.splitlines():
        out.append(f"{indent}{doc_line}" if doc_line else "")
    out.append(f'{indent}"""')
    return out


def _validate_override_signature(name: str, override: str, fn: object) -> None:
    """Verify that a typed signature override matches the runtime PyO3 signature."""
    try:
        runtime_sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return

    module = ast.parse(f"def {name}{override}: ...")
    fn_def = module.body[0]
    if not isinstance(fn_def, ast.FunctionDef):
        raise TypeError(f"Invalid signature override for {name!r}: {override}")

    override_params = [arg.arg for arg in fn_def.args.posonlyargs + fn_def.args.args]
    runtime_params = list(runtime_sig.parameters.keys())
    if override_params != runtime_params:
        raise ValueError(
            f"Signature override for {name!r} is out of sync with runtime: "
            f"override={override_params}, runtime={runtime_params}"
        )


def _emit_class(name: str, cls: type) -> list[str]:
    lines: list[str] = [f"class {name}:"]
    lines.extend(_format_docstring(inspect.getdoc(cls)))

    field_types = CLASS_FIELD_TYPES.get(name, {})
    annotations = getattr(cls, "__annotations__", {})
    body: list[str] = []

    for attr_name, attr_val in inspect.getmembers(cls):
        if attr_name.startswith("_"):
            continue

        # 1. PyO3 #[pyclass(eq, eq_int)] enum variants (instances of `cls`)
        if isinstance(attr_val, cls):
            body.append(f"    {attr_name}: {name}")

        # 2. PyO3 #[pyo3(get)] / #[getter] descriptors
        elif inspect.isdatadescriptor(attr_val):
            hint = field_types.get(attr_name) or annotations.get(attr_name, "Any")
            body.append(f"    {attr_name}: {hint}")

        # 3. Methods exposed via #[pymethods]
        elif inspect.isroutine(attr_val):
            try:
                sig = str(inspect.signature(attr_val))
            except (ValueError, TypeError):
                sig = "(self, *args: Any, **kwargs: Any) -> Any"
            body.append(f"    def {attr_name}{sig}:")
            body.extend(_format_docstring(inspect.getdoc(attr_val), indent="        "))
            body.append("        ...")

    if not body:
        body.append("    ...")

    lines.extend(body)
    lines.append("")
    return lines


def _emit_function(name: str, fn: object) -> list[str]:
    if name in FUNCTION_SIGNATURES:
        signature = FUNCTION_SIGNATURES[name]
        _validate_override_signature(name, signature, fn)
    else:
        try:
            signature = str(inspect.signature(fn))  # type: ignore[arg-type]
        except (ValueError, TypeError):
            signature = FALLBACK_SIGNATURE

    lines = [f"def {name}{signature}:"]
    lines.extend(_format_docstring(inspect.getdoc(fn)))
    lines.append("    ...\n")
    return lines


def _build_imports(body_text: str) -> list[str]:
    stdlib_imports: list[str] = []
    third_party_imports: list[str] = []

    if "Sequence[" in body_text:
        stdlib_imports.append("from collections.abc import Sequence")
    if ": Any" in body_text or "-> Any" in body_text:
        stdlib_imports.append("from typing import Any")

    if "np." in body_text:
        third_party_imports.append("import numpy as np")
    if "NDArray[" in body_text:
        third_party_imports.append("from numpy.typing import NDArray")

    imports: list[str] = []
    if stdlib_imports:
        imports.extend(stdlib_imports)
    if stdlib_imports and third_party_imports:
        imports.append("")
    if third_party_imports:
        imports.extend(third_party_imports)
    if imports:
        imports.append("")
    return imports


def render_stubs() -> str:
    try:
        from lj_sim import _core as engine
    except ImportError:
        print(
            "Error: Could not import 'lj_sim._core'. "
            "Did you run 'maturin develop --manifest-path engine/Cargo.toml' first?",
            file=sys.stderr,
        )
        raise SystemExit(1) from None

    members = [
        (name, obj)
        for name, obj in inspect.getmembers(object=engine)
        if not name.startswith("_")
    ]

    body_lines: list[str] = []

    # Emit classes before functions so function signatures can reference them cleanly
    for name, obj in members:
        if inspect.isclass(obj):
            body_lines.extend(_emit_class(name, obj))

    for name, obj in members:
        if inspect.isroutine(obj):
            body_lines.extend(_emit_function(name, obj))

    body_text = "\n".join(body_lines)
    header_lines: list[str] = [
        '"""Type stubs for the compiled Rust engine extension.',
        "",
        "Auto-generated by tools/gen_stubs.py. Do not edit manually.",
        '"""',
        "",
        *_build_imports(body_text),
    ]

    return "\n".join([*header_lines, *body_lines]).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify lj_sim/_core.pyi stubs."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that lj_sim/_core.pyi is up to date without modifying it.",
    )
    args = parser.parse_args(argv)

    rendered = render_stubs()

    if args.check:
        if not OUTPUT_PATH.exists():
            print(f"Stub file is missing: {OUTPUT_PATH}", file=sys.stderr)
            return 1
        current = OUTPUT_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print(
                f"Stubs at {OUTPUT_PATH} are out of date. Run 'python tools/gen_stubs.py'.",
                file=sys.stderr,
            )
            return 1
        print(f"Stubs are up to date: {OUTPUT_PATH}")
        return 0

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Successfully generated stubs at: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
