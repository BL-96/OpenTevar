"""
The machine paths read from the ``.env`` are honoured however the code is
started, not only through ``run_tevar.bat`` (which copies the ``.env`` into
the environment). Regression of 2026-11-13: a GUI started with
``python launch_gui.py`` ignored ``VMTK_PYTHON`` of the ``.env``.
And VMTK installed with pip in the pipeline environment is found without any
configuration (2026-11-28).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import paths, vmtk_runner  # noqa: E402


def _fake_dotenv(monkeypatch, values):
    monkeypatch.setattr(paths, "read_dotenv", lambda path=None: dict(values))


def test_vmtk_python_from_dotenv(monkeypatch, tmp_path):
    exe = tmp_path / "python.exe"
    exe.write_text("")
    monkeypatch.delenv("VMTK_PYTHON", raising=False)
    _fake_dotenv(monkeypatch, {"VMTK_PYTHON": str(exe)})
    assert vmtk_runner.vmtk_python() == exe


def test_environment_wins_over_dotenv(monkeypatch, tmp_path):
    env_exe, file_exe = tmp_path / "env.exe", tmp_path / "file.exe"
    env_exe.write_text("")
    file_exe.write_text("")
    monkeypatch.setenv("VMTK_PYTHON", str(env_exe))
    _fake_dotenv(monkeypatch, {"VMTK_PYTHON": str(file_exe)})
    assert vmtk_runner.vmtk_python() == env_exe


def test_vmtk_from_pip_is_the_current_interpreter(monkeypatch):
    monkeypatch.delenv("VMTK_PYTHON", raising=False)
    _fake_dotenv(monkeypatch, {})
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: object() if name == "vmtk" else real(name, *a))
    assert vmtk_runner.vmtk_python() == Path(sys.executable)
