"""FLASH TPS — entry point.

Usage:
    python main.py [path]
    python main.py [path] --vtk    # pure-VTK fallback (legacy script)
"""

import os
import sys

os.environ["QT_API"] = "pyside6"

# Force QOpenGLWidget base — QWidget has no GL context on macOS.
import vtkmodules.qt

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

from PySide6.QtCore import QTimer, qInstallMessageHandler
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from main_window import (
    MainWindow,
    activate_macos_app,
    install_qt_message_filter,
    qt_message_filter,
)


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

    from theme import apply_theme
    apply_theme(app)

    _icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
    app.setWindowIcon(QIcon(_icon_path))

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
