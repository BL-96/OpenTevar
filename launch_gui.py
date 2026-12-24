#!/usr/bin/env python3
"""
launch_gui.py
=============
Launch the OpenTevar GUI with a dependency pre-check.

Usage:
    python3 launch_gui.py

If libraries are missing, it tells you which ones to install and how.
"""

import sys

REQUIRED = {
    "PyQt5":      "pip install PyQt5",
    "pyvista":    "pip install pyvista",
    "pyvistaqt":  "pip install pyvistaqt",
    "numpy":      "pip install numpy",
    "scipy":      "pip install scipy",
    "vtk":        "pip install vtk",
}


def check_deps():
    missing = []
    for mod, cmd in REQUIRED.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append((mod, cmd))
    return missing


def main():
    print("OpenTevar GUI - checking dependencies...")
    missing = check_deps()
    if missing:
        print("\n*** MISSING DEPENDENCIES ***\n")
        for mod, cmd in missing:
            print(f"  - {mod}  ({cmd})")
        print("\nInstall everything with:")
        print("    pip install -r requirements.txt")
        print()
        sys.exit(1)
    print("  OK, all present")
    print("Starting GUI...\n")

    # A crash inside VTK/OpenGL kills the process without a Python traceback
    # (exit 139 on 2026-09-18, after the Deploy of patient case A): with faulthandler
    # the thread stacks at least end up on stderr.
    import faulthandler
    faulthandler.enable()

    from tevar_gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
