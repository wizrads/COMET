"""COMET — entry point.

Usage:
    python main.py [path]
    python main.py [path] --examples   # mount bundled example extension panels
    python main.py [path] --vtk        # pure-VTK fallback (needs local archive/, not in repo)
"""

import os
import sys

os.environ["QT_API"] = "pyside6"

import vtkmodules.qt  # noqa: E402

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

from PySide6.QtCore import QTimer, qInstallMessageHandler  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import icons  # noqa: E402
from main_window import (  # noqa: E402
    MainWindow,
    activate_macos_app,
    install_qt_message_filter,
    qt_message_filter,
)
from theme import apply_theme  # noqa: E402


def parse_cli_args(argv: list[str] | None = None) -> tuple[list[str], bool, bool]:
    """Extract ``--vtk`` and ``--examples`` flags and return ``(qt_argv, use_vtk, enable_examples)``."""
    args = list(sys.argv if argv is None else argv)
    use_vtk = "--vtk" in args
    if use_vtk:
        args = [a for a in args if a != "--vtk"]
    enable_examples = "--examples" in args
    if enable_examples:
        args = [a for a in args if a != "--examples"]
    return args, use_vtk, enable_examples


def main():
    sys.argv, use_vtk, enable_examples = parse_cli_args(sys.argv)
    if use_vtk:
        if len(sys.argv) < 2:
            print("Usage: python main.py <path> --vtk")
            sys.exit(1)
        try:
            from archive.vtk_ct_view import CTViewer
        except ImportError:
            print("--vtk needs the legacy archive/vtk_ct_view.py, which is not part of this repository.")
            sys.exit(1)

        CTViewer(sys.argv[1]).run()
        return

    install_qt_message_filter(qInstallMessageHandler(qt_message_filter))

    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the COMET icon instead of python.exe's.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("COMET.TPS")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("COMET")
    apply_theme(app)
    app.setWindowIcon(icons.get_app_icon())

    if sys.platform == "darwin":
        activate_macos_app()

    window = MainWindow(enable_examples=enable_examples)
    window.fit_to_screen()
    window.showFullScreen()
    window.raise_()
    window.activateWindow()
    window.ct_panel.vtk_widget.Initialize()
    window.ct_panel.render_window.Render()

    if len(sys.argv) > 1:
        QTimer.singleShot(100, lambda: window.ct_panel._load_path(sys.argv[1]))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
