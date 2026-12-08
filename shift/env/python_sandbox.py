"""Isolated read-only Python CSV analysis sandbox (SHIFT 10th operator tool).

Executes agent-supplied analysis code in an isolated subprocess (`sys.executable -I`)
with strict read-only CSV directory sandboxing, an explicit import allowlist,
path-traversal rejection, execution timeout, and bounded stdout/stderr capture.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_OUTPUT_CHARS = 8_192
_TRUNCATION_SUFFIX = "\n... [truncated]"

# Runner script executed inside `sys.executable -I` (isolated mode).
# Receives JSON payload {"code": str, "csv_dir": str} on stdin.
_SANDBOX_RUNNER_SCRIPT = r'''
import ast
import builtins
import csv
import io
import json
import os
import pathlib
import sys
import traceback

BLOCKED_ATTRS = {
    "__globals__",
    "__closure__",
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__loader__",
    "__spec__",
    "__code__",
    "__builtins__",
}

ALLOWED_EXACT = {
    "math",
    "statistics",
    "csv",
    "json",
    "collections",
    "itertools",
    "functools",
    "datetime",
    "decimal",
    "fractions",
    "re",
    "numpy",
    "scipy",
    "scipy.stats",
    "scipy.optimize",
    "scipy.interpolate",
}

ALLOWED_PREFIXES = (
    "numpy.",
    "scipy.stats.",
    "scipy.optimize.",
    "scipy.interpolate.",
    "collections.",
)

BLOCKED_ROOTS = {
    "os",
    "subprocess",
    "socket",
    "http",
    "urllib",
    "shutil",
    "pathlib",
    "sys",
    "ctypes",
    "importlib",
    "multiprocessing",
    "signal",
    "pty",
    "fcntl",
    "posix",
    "nt",
    "builtins",
    "io",
    "tempfile",
    "glob",
    "pickle",
    "marshal",
    "shelve",
    "sqlite3",
    "webbrowser",
    "ftplib",
    "smtplib",
    "ssl",
    "asyncio",
    "concurrent",
    "threading",
    "resource",
    "inspect",
    "gc",
    "code",
    "runpy",
    "pkgutil",
    "zipimport",
    "distutils",
    "ensurepip",
    "venv",
    "pip",
    "site",
}

BLOCKED_SUBMODULE_PREFIXES = (
    "numpy.distutils",
    "numpy.f2py",
    "numpy.testing",
    "scipy.io",
)

READ_ONLY_MODES = {"r", "rt", "rb", "tr", "br"}


def main() -> None:
    payload = json.loads(sys.stdin.read())
    user_code = payload["code"]
    csv_dir_path = pathlib.Path(payload["csv_dir"]).resolve()

    real_import = builtins.__import__
    real_open = builtins.open
    real_io_open = io.open
    real_getframe = sys._getframe

    # Capture trusted stdlib / site-packages roots before lockdown so internal lazy
    # imports inside already-allowed libraries (e.g., scipy/numpy) work cleanly
    # while user code (<sandbox>) is strictly restricted to ALLOWED_EXACT.
    trusted_lib_prefixes = tuple(
        str(pathlib.Path(p).resolve()) + os.sep
        for p in sys.path
        if p and pathlib.Path(p).exists() and pathlib.Path(p).resolve() != csv_dir_path
    )

    import_depth = 0

    def _caller_is_trusted_library() -> bool:
        try:
            frame = real_getframe(2)
        except ValueError:
            return False
        fname = frame.f_code.co_filename
        if not fname or fname.startswith("<"):
            return False
        try:
            resolved = str(pathlib.Path(fname).resolve())
        except Exception:
            return False
        return resolved.startswith(trusted_lib_prefixes)

    def _is_module_allowed(name: str, fromlist) -> bool:
        if not name or not isinstance(name, str):
            return False
        root = name.split(".", 1)[0]
        if root in BLOCKED_ROOTS:
            return False
        for blocked_prefix in BLOCKED_SUBMODULE_PREFIXES:
            if name == blocked_prefix or name.startswith(blocked_prefix + "."):
                return False

        allowed = name in ALLOWED_EXACT or name.startswith(ALLOWED_PREFIXES)
        if not allowed:
            return False

        if fromlist:
            for item in fromlist:
                if not isinstance(item, str):
                    continue
                if item in BLOCKED_ROOTS or item.startswith("__"):
                    return False
                full = f"{name}.{item}"
                for blocked_prefix in BLOCKED_SUBMODULE_PREFIXES:
                    if full == blocked_prefix or full.startswith(blocked_prefix + "."):
                        return False
                if name == "scipy" and item not in {"stats", "optimize", "interpolate"}:
                    return False
        return True

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal import_depth
        if import_depth > 0:
            return real_import(name, globals, locals, fromlist, level)

        if _caller_is_trusted_library():
            import_depth += 1
            try:
                return real_import(name, globals, locals, fromlist, level)
            finally:
                import_depth -= 1

        if level != 0 or not _is_module_allowed(name, fromlist):
            raise ImportError(
                f"Import of '{name}' is not permitted in the read-only CSV analysis sandbox."
            )

        import_depth += 1
        try:
            return real_import(name, globals, locals, fromlist, level)
        finally:
            import_depth -= 1

    def _resolve_in_csv_dir(file_obj) -> pathlib.Path:
        if isinstance(file_obj, int):
            raise PermissionError("Raw file descriptor access is not permitted in sandbox.")
        if isinstance(file_obj, (bytes, bytearray)):
            raw = os.fsdecode(file_obj)
        elif isinstance(file_obj, os.PathLike):
            raw = os.fsdecode(file_obj)
        elif isinstance(file_obj, str):
            raw = file_obj
        else:
            raise PermissionError("Unsupported path type in read-only sandbox.")

        candidate = pathlib.Path(raw)
        if not candidate.is_absolute():
            resolved = (csv_dir_path / candidate).resolve()
        else:
            resolved = candidate.resolve()

        if not resolved.is_relative_to(csv_dir_path) or resolved == csv_dir_path:
            raise PermissionError(
                f"File access outside the read-only CSV directory is denied: {raw}"
            )
        return resolved

    def _guarded_open(file, mode="r", *args, **kwargs):
        if mode not in READ_ONLY_MODES:
            raise PermissionError(
                f"File mode '{mode}' is denied; sandbox only allows read-only access."
            )
        if import_depth > 0:
            return real_open(file, mode, *args, **kwargs)
        resolved = _resolve_in_csv_dir(file)
        return real_open(resolved, mode, *args, **kwargs)

    def _deny_write(*_args, **_kwargs):
        raise PermissionError("File system mutation is not permitted in the read-only sandbox.")

    def _guarded_path_open(self, mode="r", *args, **kwargs):
        return _guarded_open(self, mode, *args, **kwargs)

    def list_csv_files() -> list[str]:
        return sorted(
            p.name for p in csv_dir_path.iterdir()
            if p.is_file() and p.suffix.lower() == ".csv"
        )

    def load_csv(filename: str) -> list[dict[str, float]]:
        if not isinstance(filename, str) or not filename:
            raise PermissionError("Filename must be a non-empty string.")
        p = pathlib.Path(filename)
        if p.is_absolute() or ".." in p.parts:
            raise PermissionError(f"Path traversal or absolute path denied: {filename}")
        resolved = _resolve_in_csv_dir(filename)
        if not resolved.is_file():
            raise FileNotFoundError(f"CSV file not found in CSV_DIR: {filename}")
        rows: list[dict[str, float]] = []
        with real_open(resolved, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                parsed: dict[str, float] = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    try:
                        parsed[k] = float(v) if v not in (None, "") else float("nan")
                    except ValueError:
                        parsed[k] = float("nan")
                rows.append(parsed)
        return rows

    # Lock down pathlib write/mutation operations
    for attr in (
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "mkdir",
        "rename",
        "replace",
        "chmod",
        "lchmod",
        "touch",
        "symlink_to",
        "hardlink_to",
    ):
        if hasattr(pathlib.Path, attr):
            setattr(pathlib.Path, attr, _deny_write)
    pathlib.Path.open = _guarded_path_open

    # Neutralize direct OS destructive functions in case accessed indirectly
    for os_attr in (
        "system",
        "popen",
        "remove",
        "unlink",
        "rmdir",
        "mkdir",
        "makedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "symlink",
        "link",
        "fork",
        "kill",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnv",
        "spawnve",
    ):
        if hasattr(os, os_attr):
            setattr(os, os_attr, _deny_write)

    # Build restricted builtins dict
    safe_builtins = dict(vars(builtins))
    for removed in ("breakpoint", "input", "eval", "exec", "compile"):
        safe_builtins.pop(removed, None)
    safe_builtins["__import__"] = _guarded_import
    safe_builtins["open"] = _guarded_open

    user_globals = {
        "__builtins__": safe_builtins,
        "__name__": "__main__",
        "CSV_DIR": str(csv_dir_path),
        "load_csv": load_csv,
        "list_csv_files": list_csv_files,
    }

    # Install process-wide hooks on builtins & io before executing user code
    builtins.__import__ = _guarded_import
    builtins.open = _guarded_open
    io.open = _guarded_open

    exit_code = 0
    try:
        tree = ast.parse(user_code, filename="<sandbox>", mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
                raise PermissionError(
                    f"Access to restricted attribute '{node.attr}' is not permitted in sandbox."
                )
        compiled = compile(tree, "<sandbox>", "exec")
        exec(compiled, user_globals, user_globals)
    except BaseException:
        exit_code = 1
        builtins.__import__ = real_import
        builtins.open = real_open
        io.open = real_io_open
        traceback.print_exc(file=sys.stderr)
    finally:
        builtins.__import__ = real_import
        builtins.open = real_open
        io.open = real_io_open

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
'''


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap output string cleanly to `limit` characters."""
    if len(text) <= limit:
        return text
    keep = max(0, limit - len(_TRUNCATION_SUFFIX))
    return text[:keep] + _TRUNCATION_SUFFIX


def _list_available_csvs(csv_dir: Path) -> list[str]:
    if not csv_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in csv_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
    )


def _validate_csv_filenames(
    csv_dir_resolved: Path,
    csv_files: list[str] | None,
) -> str | None:
    """Return error message if any requested CSV filename is unsafe or missing."""
    if not csv_files:
        return None

    for fname in csv_files:
        if not isinstance(fname, str) or not fname.strip():
            return "Invalid empty CSV filename."
        p = Path(fname)
        if p.is_absolute() or ".." in p.parts or "/" in fname or "\\" in fname:
            return (
                f"Invalid CSV filename '{fname}': path traversal and absolute "
                "or nested paths are rejected."
            )
        candidate = (csv_dir_resolved / fname).resolve()
        if not candidate.is_relative_to(csv_dir_resolved) or candidate == csv_dir_resolved:
            return f"Invalid CSV filename '{fname}': resolves outside CSV directory."
        if not candidate.is_file():
            return f"Requested CSV file not found in CSV directory: '{fname}'."
    return None


def run_readonly_csv_analysis(
    code: str,
    csv_dir: Path,
    csv_files: list[str] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Execute read-only Python analysis over exported historian CSVs in a subprocess.

    Returns:
        dict with keys: `ok` (bool), `stdout` (str), `stderr` (str),
        `csv_files_available` (list[str]).
    """
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_dir_resolved = csv_dir.resolve()
    available = _list_available_csvs(csv_dir_resolved)

    validation_error = _validate_csv_filenames(csv_dir_resolved, csv_files)
    if validation_error is not None:
        return {
            "ok": False,
            "stdout": "",
            "stderr": validation_error,
            "csv_files_available": available,
        }

    payload = json.dumps({"code": code, "csv_dir": str(csv_dir_resolved)})

    # Minimal clean subprocess environment (limits BLAS thread contention)
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER_SCRIPT],
            input=payload,
            cwd=str(csv_dir_resolved),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raw_out = exc.stdout if isinstance(exc.stdout, str) else (
            exc.stdout.decode("utf-8", errors="replace") if exc.stdout else ""
        )
        return {
            "ok": False,
            "stdout": _truncate_output(raw_out),
            "stderr": _truncate_output(
                f"TimeoutError: sandbox execution exceeded {timeout_s:.1f} s limit."
            ),
            "csv_files_available": available,
        }

    return {
        "ok": proc.returncode == 0,
        "stdout": _truncate_output(proc.stdout or ""),
        "stderr": _truncate_output(proc.stderr or ""),
        "csv_files_available": available,
    }
