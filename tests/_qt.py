"""Qt + VTK bootstrap shared by GUI test modules.

Importing this module configures ``QT_API="pyside6"`` and
``vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"`` before any panel or
``MainWindow`` import.
"""

from __future__ import annotations

import os

from _helpers import DATA_DIR, REPO  # noqa: F401  (ensures REPO on sys.path)

os.environ["QT_API"] = "pyside6"

import vtkmodules.qt  # noqa: E402

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

from PySide6.QtWidgets import QApplication  # noqa: E402

from theme import apply_theme  # noqa: E402

CT_PATH = str(DATA_DIR / "MousePhantomCT")


def _app() -> QApplication:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def _settle(app: QApplication, n: int = 5) -> None:
    for _ in range(n):
        app.processEvents()
