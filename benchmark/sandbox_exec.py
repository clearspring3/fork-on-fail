"""
Isolated Subprocess Python Test Runner & Error Classifier (`sandbox_exec.py`)
for real-world multi-turn debugging benchmarks:
  - `bigcode/bigcodebench-hard` (v0.1.4, real multi-library unittest suites)
  - `evalplus/humanevalplus` (test, hardened algorithmic assertions)
  - `nuprl/CanItEdit` (test, real human-written multi-function Python modules)

Hardened against reviewer-identified confounders:
  - Handles BOTH closed ```python ... ``` and unclosed trailing ```python fences
  - Strips Python 3.13 `~~~~^^^^^^` caret-spam lines before traceback truncation
  - Preserves up to 12 high-signal lines / 750 chars without leaking hidden test code
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Literal

ErrorClass = Literal["PASS", "SYNTAX", "RUNTIME", "ASSERTION", "TIMEOUT"]


@dataclass
class ExecResult:
    passed: bool
    error_class: ErrorClass
    traceback_short: str
    raw_stderr: str


def extract_python_code(text: str, entry_point: str | None = None, code_prompt: str | None = None) -> str:
    """
    Extract Python code from an LLM response cleanly:
      1. Prefer closed ```python ... ``` / ``` ... ``` blocks.
      2. If a ```python fence opens but was NOT closed (e.g., hit token cap), extract
         everything after the opening fence rather than falling back to English prose.
      3. Strip stray markdown fences if raw code was emitted directly.
    """
    if not text:
        return ""

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if entry_point:
            matching = [b for b in blocks if f"def {entry_point}" in b]
            code = matching[-1] if matching else max(blocks, key=len)
        else:
            code = max(blocks, key=len)
    else:
        # Handle unclosed opening fence cleanly (no prose passed to compile()!)
        m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
        if m_open:
            code = m_open.group(1)
        else:
            code = text

    code = code.strip("\r\n")
    # If the model output only an indented function body without `def`, prepend code_prompt
    if entry_point and f"def {entry_point}" not in code and code_prompt:
        lines = code.splitlines()
        if lines and (lines[0].startswith(" ") or lines[0].startswith("\t")):
            return code_prompt.rstrip() + "\n" + code + "\n"
        indented = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
        return code_prompt.rstrip() + "\n" + indented + "\n"
    return code + "\n"


def _classify_and_clean_error(stderr: str, stdout: str, timed_out: bool, timeout_s: float = 8.0) -> tuple[ErrorClass, str]:
    if timed_out:
        return "TIMEOUT", f"TimeoutError: Execution exceeded {timeout_s:.1f} seconds (possible infinite loop or excessive complexity)."
    combined = (stderr or "").strip() or (stdout or "").strip()
    if not combined:
        return "RUNTIME", "RuntimeError: Program exited with non-zero status and no error message."

    lines = [ln.rstrip() for ln in combined.splitlines() if ln.strip()]

    lower = combined.lower()
    if any(k in combined for k in ("SyntaxError:", "IndentationError:", "TabError:")):
        err_cls: ErrorClass = "SYNTAX"
    elif "AssertionError" in combined or "FAIL:" in combined or "!= " in combined or "failed test" in lower:
        err_cls = "ASSERTION"
    else:
        err_cls = "RUNTIME"

    cleaned: list[str] = []
    for ln in lines:
        # Strip Python 3.11–3.13 visual caret/tilde pointer lines (`~~~~^^^^^^`) that waste traceback budget
        if re.fullmatch(r"[\s~\^]+", ln):
            continue
        ln = re.sub(r'File "[^"]*solution\.py"', 'File "solution.py"', ln)
        ln = re.sub(r'File "[^"]*test_runner\.py"', 'File "tests.py"', ln)
        if len(ln) > 220:
            ln = ln[:217] + "..."
        cleaned.append(ln)

    tail = "\n".join(cleaned[-12:])
    if len(tail) > 750:
        tail = tail[-750:]
    return err_cls, tail


def run_bigcodebench_task(code: str, test_code: str, timeout_s: float = 8.0) -> ExecResult:
    """Execute a BigCodeBench solution against its unittest suite in an isolated temp dir."""
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        return ExecResult(
            passed=False,
            error_class="SYNTAX",
            traceback_short=f"{type(e).__name__}: {e.msg} (line {e.lineno})",
            raw_stderr=str(e),
        )

    runner_src = (
        "import sys, unittest, io\n"
        "try:\n"
        "    import matplotlib\n"
        "    matplotlib.use('Agg')\n"
        "except Exception:\n"
        "    pass\n"
        "from solution import *\n\n"
        + test_code
        + "\n\n"
        "if __name__ == '__main__':\n"
        "    loader = unittest.TestLoader()\n"
        "    suite = loader.loadTestsFromModule(sys.modules[__name__])\n"
        "    buf = io.StringIO()\n"
        "    res = unittest.TextTestRunner(stream=buf, verbosity=1, failfast=True).run(suite)\n"
        "    if res.wasSuccessful():\n"
        "        sys.exit(0)\n"
        "    if res.failures:\n"
        "        t, tb = res.failures[0]\n"
        "        sys.stderr.write(f'FAIL: {t.id()}\\n{tb}\\n')\n"
        "    elif res.errors:\n"
        "        t, tb = res.errors[0]\n"
        "        sys.stderr.write(f'ERROR: {t.id()}\\n{tb}\\n')\n"
        "    else:\n"
        "        sys.stderr.write(buf.getvalue())\n"
        "    sys.exit(1)\n"
    )

    with tempfile.TemporaryDirectory(prefix="bcb_") as tmpdir:
        sol_path = os.path.join(tmpdir, "solution.py")
        tst_path = os.path.join(tmpdir, "test_runner.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(tst_path, "w", encoding="utf-8") as f:
            f.write(runner_src)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.run(
                [sys.executable, tst_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return ExecResult(True, "PASS", "", "")
            err_cls, short_tb = _classify_and_clean_error(proc.stderr, proc.stdout, False, timeout_s)
            return ExecResult(False, err_cls, short_tb, proc.stderr[-1200:])
        except subprocess.TimeoutExpired:
            err_cls, short_tb = _classify_and_clean_error("", "", True, timeout_s)
            return ExecResult(False, err_cls, short_tb, "TIMEOUT")


def run_humanevalplus_task(code: str, test_code: str, entry_point: str, timeout_s: float = 6.0) -> ExecResult:
    """Execute a HumanEval+ solution against its hardened test suite in an isolated temp dir."""
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        return ExecResult(
            passed=False,
            error_class="SYNTAX",
            traceback_short=f"{type(e).__name__}: {e.msg} (line {e.lineno})",
            raw_stderr=str(e),
        )

    runner_src = (
        "import sys, traceback\n"
        "import solution\n"
        f"_orig_fn = getattr(solution, {entry_point!r}, None)\n"
        "if _orig_fn is None:\n"
        f"    sys.stderr.write('NameError: function {entry_point} not defined in solution.py\\n')\n"
        "    sys.exit(1)\n"
        "_last_call = [None, None]\n"
        "def _wrapped(*args, **kwargs):\n"
        "    _last_call[0] = (args, kwargs)\n"
        "    out = _orig_fn(*args, **kwargs)\n"
        "    _last_call[1] = out\n"
        "    return out\n\n"
        + test_code
        + "\n\n"
        "if __name__ == '__main__':\n"
        "    try:\n"
        "        check(_wrapped)\n"
        "    except AssertionError as e:\n"
        "        inp = repr(_last_call[0][0]) if _last_call[0] else 'unknown'\n"
        "        out = repr(_last_call[1])\n"
        "        if len(inp) > 160: inp = inp[:157] + '...'\n"
        "        if len(out) > 160: out = out[:157] + '...'\n"
        f"        sys.stderr.write(f'AssertionError on {entry_point}{{inp}} -> returned {{out}} (wrong answer: {{e}})\\n')\n"
        "        sys.exit(1)\n"
        "    except Exception as e:\n"
        "        inp = repr(_last_call[0][0]) if _last_call[0] else 'unknown'\n"
        "        if len(inp) > 160: inp = inp[:157] + '...'\n"
        f"        sys.stderr.write(f'{{type(e).__name__}} on {entry_point}{{inp}}: {{e}}\\n')\n"
        "        sys.exit(1)\n"
        "    sys.exit(0)\n"
    )

    with tempfile.TemporaryDirectory(prefix="hep_") as tmpdir:
        sol_path = os.path.join(tmpdir, "solution.py")
        tst_path = os.path.join(tmpdir, "test_runner.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(tst_path, "w", encoding="utf-8") as f:
            f.write(runner_src)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.run(
                [sys.executable, tst_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return ExecResult(True, "PASS", "", "")
            err_cls, short_tb = _classify_and_clean_error(proc.stderr, proc.stdout, False, timeout_s)
            return ExecResult(False, err_cls, short_tb, proc.stderr[-1200:])
        except subprocess.TimeoutExpired:
            err_cls, short_tb = _classify_and_clean_error("", "", True, timeout_s)
            return ExecResult(False, err_cls, short_tb, "TIMEOUT")


def run_canitedit_task(code: str, test_code: str, timeout_s: float = 8.0) -> ExecResult:
    """Execute a `nuprl/CanItEdit` edited human-written Python module against its test suite."""
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        return ExecResult(
            passed=False,
            error_class="SYNTAX",
            traceback_short=f"{type(e).__name__}: {e.msg} (line {e.lineno})",
            raw_stderr=str(e),
        )

    full_src = code.rstrip() + "\n\n" + test_code.lstrip() + "\n"
    with tempfile.TemporaryDirectory(prefix="cie_") as tmpdir:
        tst_path = os.path.join(tmpdir, "solution.py")
        with open(tst_path, "w", encoding="utf-8") as f:
            f.write(full_src)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.run(
                [sys.executable, tst_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return ExecResult(True, "PASS", "", "")
            err_cls, short_tb = _classify_and_clean_error(proc.stderr, proc.stdout, False, timeout_s)
            return ExecResult(False, err_cls, short_tb, proc.stderr[-1200:])
        except subprocess.TimeoutExpired:
            err_cls, short_tb = _classify_and_clean_error("", "", True, timeout_s)
            return ExecResult(False, err_cls, short_tb, "TIMEOUT")
