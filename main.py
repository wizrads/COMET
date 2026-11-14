"""FLASH TPS — entry point.

Usage:
    python main.py [path]
    python main.py [path] --vtk    # pure-VTK fallback (legacy script)
"""

import os
import sys

os.environ["QT_API"] = "pyside6"

import vtkmodules.qt  # noqa: E402

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

from PySide6.QtCore import QTimer, qInstallMessageHandler  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from main_window import (  # noqa: E402
    MainWindow,
    activate_macos_app,
    install_qt_message_filter,
    qt_message_filter,
)
from theme import apply_theme  # noqa: E402


def main():
    if "--vtk" in sys.argv:
        sys.argv.remove("--vtk")
        if len(sys.argv) < 2:
            print("Usage: python main.py <path> --vtk")
            sys.exit(1)
        from archive.vtk_ct_view import CTViewer

        CTViewer(sys.argv[1]).run()
        return

    install_qt_message_filter(qInstallMessageHandler(qt_message_filter))

    app = QApplication(sys.argv)
    app.setApplicationName("FLASH TPS")
    apply_theme(app)

    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    if sys.platform == "darwin":
        activate_macos_app()

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    window.ct_panel.vtk_widget.Initialize()
    window.ct_panel.render_window.Render()

    if len(sys.argv) > 1:
        QTimer.singleShot(100, lambda: window.ct_panel._load_path(sys.argv[1]))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
