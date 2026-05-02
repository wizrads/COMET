"""
gui_pyside.py — PySide6 GUI with VTK CT viewer.

Usage:
    python gui_pyside.py [path]
    python gui_pyside.py [path] --vtk   # pure VTK, no Qt
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

os.environ["QT_API"] = "pyside6"

# Force QOpenGLWidget base — QWidget has no GL context on macOS
import vtkmodules.qt

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

import numpy as np
import vtk
from PySide6.QtCore import Qt, QTimer, Signal, qInstallMessageHandler
from PySide6.QtGui import QAction, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils

# ---------------------------------------------------------------------------

WINDOWING_PRESETS = {
    "Soft Tissue": (40, 400),
    "Lung": (-600, 1500),
    "Bone": (400, 1800),
    "Brain": (40, 80),
}

VIEW_COLORS = {
    "Axial": (0.0, 0.0, 1.0),
    "Sagittal": (1.0, 0.0, 0.0),
    "Coronal": (0.0, 1.0, 0.0),
}

PRESET_KEYS = {"1": "Soft Tissue", "2": "Lung", "3": "Bone", "4": "Brain"}

RULER_COLOR = (0.5, 1.0, 0.5)

# Viewports for the 2x2 panel layout (xmin, ymin, xmax, ymax).
VIEWPORTS = {
    "Axial": (0.0, 0.5, 0.5, 1.0),
    "Coronal": (0.5, 0.5, 1.0, 1.0),
    "Sagittal": (0.0, 0.0, 0.5, 0.5),
    "3D": (0.5, 0.0, 1.0, 0.5),
}

_PREVIOUS_QT_MESSAGE_HANDLER = None
_SUPPRESSED_QT_WARNINGS = (
    "qt.qpa.drawing: Layer-backing is always enabled.",
    "QPainter::begin: Paint device returned engine == 0, type: 1",
)


def _qt_message_filter(mode, context, message):
    if any(fragment in message for fragment in _SUPPRESSED_QT_WARNINGS):
        return
    if _PREVIOUS_QT_MESSAGE_HANDLER is not None:
        _PREVIOUS_QT_MESSAGE_HANDLER(mode, context, message)
        return
    print(message, file=sys.stderr)


def _make_lut(lo, hi):
    lut = vtk.vtkLookupTable()
    lut.SetRange(lo, hi)
    lut.SetValueRange(0.0, 1.0)
    lut.SetSaturationRange(0.0, 0.0)
    lut.SetRampToLinear()
    lut.Build()
    return lut


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _make_ruler_axis():
    axis = vtk.vtkAxisActor2D()
    axis.GetPoint1Coordinate().SetCoordinateSystemToWorld()
    axis.GetPoint2Coordinate().SetCoordinateSystemToWorld()
    axis.GetProperty().SetColor(*RULER_COLOR)
    axis.GetLabelTextProperty().SetColor(*RULER_COLOR)
    axis.GetTitleTextProperty().SetColor(*RULER_COLOR)
    axis.SetTitle("mm")
    axis.SetLabelFormat("%.0f")
    axis.RulerModeOff()
    axis.SetTickLength(5)
    axis.SetFontFactor(0.6)
    axis.AdjustLabelsOff()
    return axis


class CenteredTabs(QTabWidget):
    """QTabWidget (native framed look) with the tab bar manually centered."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDocumentMode(False)
        self.tabBar().setExpanding(False)
        self.tabBar().setUsesScrollButtons(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._center_tab_bar()

    def tabInserted(self, index):
        super().tabInserted(index)
        self._center_tab_bar()

    def tabRemoved(self, index):
        super().tabRemoved(index)
        self._center_tab_bar()

    def _center_tab_bar(self):
        bar = self.tabBar()
        bar.adjustSize()
        bar_w = bar.sizeHint().width()
        x = max(0, (self.width() - bar_w) // 2)
        bar.move(x, bar.y())


class RecentFilesManager:
    """JSON-backed recent files tracker (mirrors app.py RecentFilesManager)."""

    CATEGORIES = ("ct", "dose", "rtstruct")

    def __init__(self, max_items=5):
        self.max_items = max_items
        self._storage = Path.home() / ".ct_viewer" / "recent_files.json"
        self.data: dict[str, list[str]] = {c: [] for c in self.CATEGORIES}
        self._load()

    def _load(self):
        try:
            payload = json.loads(self._storage.read_text())
            for c in self.CATEGORIES:
                vals = payload.get(c, [])
                if isinstance(vals, list):
                    self.data[c] = [str(v) for v in vals if v]
        except Exception:
            pass

    def _save(self):
        try:
            self._storage.parent.mkdir(parents=True, exist_ok=True)
            self._storage.write_text(json.dumps(self.data, indent=2))
        except OSError:
            pass

    def add(self, category, path):
        if category not in self.data or not path:
            return
        path = str(path)
        entries = self.data[category]
        if path in entries:
            entries.remove(path)
        entries.insert(0, path)
        del entries[self.max_items:]
        self._save()

    def get(self, category):
        return list(self.data.get(category, []))


class MonteCarloWidget(QWidget):
    """PySide6 port of to_refactor/monte_carlo_panel.py (was wxPython)."""

    _console_sig = Signal(str)
    _sim_done_sig = Signal(int)  # process exit code

    _CFG_PATH = Path.home() / ".ct_viewer" / "mc_config.json"

    def __init__(self, main_window):
        super().__init__()
        self._mw = main_window
        self._cfg = {"topas_path": "", "parameter_file": "", "aperture_file": ""}
        self._load_cfg()
        self.topas_path = self._cfg.get("topas_path", "")
        self.parameter_file = self._cfg.get("parameter_file", "")
        self.aperture_file = self._cfg.get("aperture_file", "")
        self.aperture_radius_cm = None
        self.topas_process = None

        self._build_ui()
        self._console_sig.connect(self._append_console)
        self._sim_done_sig.connect(self._on_sim_finished)
        self._update_labels()

    # ── Config ────────────────────────────────────────────────────────────

    def _load_cfg(self):
        try:
            data = json.loads(self._CFG_PATH.read_text())
            if isinstance(data, dict):
                self._cfg.update(data)
        except Exception:
            pass

    def _save_cfg(self):
        try:
            self._CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._CFG_PATH.write_text(json.dumps(self._cfg, indent=2))
        except OSError:
            pass

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # Left: console output (stretchy)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(8, 8, 8, 8)

        console_box = QGroupBox("TOPAS Console Output")
        cb = QVBoxLayout(console_box)
        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        f = self.console_output.font()
        f.setFamily("Menlo")
        f.setPointSize(9)
        self.console_output.setFont(f)
        cb.addWidget(self.console_output)
        lv.addWidget(console_box)

        root.addWidget(left, 1)

        # Right: scrollable controls
        right_inner = QWidget()
        rv = QVBoxLayout(right_inner)
        rv.setContentsMargins(8, 8, 8, 8)
        rv.setSpacing(6)

        ctrl_box = QGroupBox("TOPAS Controls")
        cv = QVBoxLayout(ctrl_box)

        self._btn_topas = QPushButton("Select TOPAS Executable…")
        self._lbl_topas = QLabel("None selected")
        self._lbl_topas.setWordWrap(True)
        self._btn_param = QPushButton("Select Parameter File…")
        self._lbl_param = QLabel("None selected")
        self._lbl_param.setWordWrap(True)
        self._btn_edit_param = QPushButton("Edit Parameter File")
        self._btn_edit_param.setEnabled(False)
        self._btn_load_ec = QPushButton("Load Electron Collimator…")
        self._lbl_aperture = QLabel("No aperture loaded")
        self._lbl_aperture.setWordWrap(True)
        self._btn_run = QPushButton("Run TOPAS Simulation")
        self._btn_stop = QPushButton("Stop Simulation")
        self._btn_stop.setEnabled(False)

        for w in (
            self._btn_topas, self._lbl_topas,
            self._btn_param, self._lbl_param, self._btn_edit_param,
            self._btn_load_ec, self._lbl_aperture,
            self._btn_run, self._btn_stop,
        ):
            cv.addWidget(w)
        cv.addStretch()
        rv.addWidget(ctrl_box)
        rv.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(260)
        scroll.setWidget(right_inner)

        root.addWidget(scroll)

        self._btn_topas.clicked.connect(self._on_select_topas)
        self._btn_param.clicked.connect(self._on_select_param)
        self._btn_edit_param.clicked.connect(self._on_edit_param)
        self._btn_load_ec.clicked.connect(self._on_load_ec)
        self._btn_run.clicked.connect(self._on_run_mc)
        self._btn_stop.clicked.connect(self._on_stop_mc)

    def _update_labels(self):
        self._lbl_topas.setText(
            f"Current: {Path(self.topas_path).name}" if self.topas_path and os.path.exists(self.topas_path)
            else "None selected"
        )
        param_ok = bool(self.parameter_file and os.path.exists(self.parameter_file))
        self._lbl_param.setText(
            f"Current: {Path(self.parameter_file).name}" if param_ok else "None selected"
        )
        self._btn_edit_param.setEnabled(param_ok)
        self._lbl_aperture.setText(
            f"Aperture: {Path(self.aperture_file).name}" if self.aperture_file and os.path.exists(self.aperture_file)
            else "No aperture loaded"
        )

    # ── File selection slots ──────────────────────────────────────────────

    def _on_select_topas(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select TOPAS Executable")
        if path:
            self.topas_path = path
            self._cfg["topas_path"] = path
            self._save_cfg()
            self._update_labels()

    def _on_select_param(self):
        start = os.path.dirname(self.parameter_file) if self.parameter_file else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select TOPAS Parameter File", start,
            "TOPAS files (*.txt);;All files (*)",
        )
        if path:
            self.parameter_file = path
            self._cfg["parameter_file"] = path
            self._save_cfg()
            self._update_labels()
            QMessageBox.information(self, "Parameter File Selected", f"Selected: {Path(path).name}")

    def _on_edit_param(self):
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            QMessageBox.warning(self, "File Missing", "Parameter file not found. Please re-select.")
            self._update_labels()
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", self.parameter_file])
            elif os.name == "nt":
                os.startfile(self.parameter_file)
            else:
                subprocess.Popen(["xdg-open", self.parameter_file])
        except OSError as err:
            QMessageBox.critical(self, "Open Failed", f"Could not open file:\n{err}")

    def _on_load_ec(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select TOPAS Aperture", "",
            "TOPAS aperture files (*.ap);;Text files (*.txt);;All files (*)",
        )
        if path:
            self.aperture_file = path
            self._cfg["aperture_file"] = path
            self._save_cfg()
            self._update_labels()
            self._apply_aperture(path)

    # ── Simulation ────────────────────────────────────────────────────────

    def _on_run_mc(self):
        if not self.topas_path:
            QMessageBox.warning(self, "TOPAS Not Set", "Please select a TOPAS executable first.")
            return
        if not self.parameter_file:
            QMessageBox.warning(self, "No Parameter File", "Please select a parameter file first.")
            return
        if not os.path.exists(self.topas_path):
            QMessageBox.critical(self, "Not Found", f"TOPAS executable not found:\n{self.topas_path}")
            return
        if not os.path.exists(self.parameter_file):
            QMessageBox.critical(self, "Not Found", f"Parameter file not found:\n{self.parameter_file}")
            return
        if self.topas_process and self.topas_process.poll() is None:
            QMessageBox.warning(self, "Already Running", "A TOPAS simulation is already running.")
            return

        self.console_output.clear()
        if not self._update_dicom_directory():
            return
        self._update_output_filenames()

        env = os.environ.copy()
        env["TOPAS_G4_DATA_DIR"] = "/Applications/G4Data"
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/Applications/topas/Frameworks"
        param_dir = os.path.dirname(self.parameter_file) or os.getcwd()

        try:
            self.topas_process = subprocess.Popen(
                [self.topas_path, self.parameter_file],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env, cwd=param_dir,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Launch Error", f"Could not start TOPAS:\n{exc}")
            return

        self._console_sig.emit(
            f"=== TOPAS Started (PID {self.topas_process.pid}) ===\n"
            f"Parameter: {Path(self.parameter_file).name}\n"
            f"Directory: {param_dir}\n{'=' * 60}\n\n"
        )
        self._btn_run.setEnabled(False)
        self._btn_stop.setEnabled(True)
        threading.Thread(target=self._read_output, daemon=True).start()

    def _on_stop_mc(self):
        if self.topas_process and self.topas_process.poll() is None:
            self.topas_process.kill()
            self._console_sig.emit(f"\n{'=' * 60}\n=== Simulation Stopped by User ===\n")

    def _read_output(self):
        try:
            for line in iter(self.topas_process.stdout.readline, ""):
                if not line:
                    break
                self._console_sig.emit(line)
            self.topas_process.wait()
            self._sim_done_sig.emit(self.topas_process.returncode)
        except Exception as exc:
            self._console_sig.emit(f"\nError reading TOPAS output: {exc}\n")
            self._sim_done_sig.emit(-1)

    def _append_console(self, text):
        self.console_output.appendPlainText(text.rstrip("\n"))

    def _on_sim_finished(self, rc):
        self._btn_run.setEnabled(True)
        self._btn_stop.setEnabled(False)
        if rc == 0:
            self._console_sig.emit(f"\n{'=' * 60}\n=== Simulation Completed Successfully ===\n{'=' * 60}\n")
        elif rc not in (-9, -15):  # user kills
            self._console_sig.emit(f"\n{'=' * 60}\n=== Simulation Failed (exit {rc}) ===\n{'=' * 60}\n")

    # ── Aperture injection ────────────────────────────────────────────────

    def _apply_aperture(self, aperture_path):
        if not os.path.exists(aperture_path):
            QMessageBox.warning(self, "Invalid Aperture", "Aperture file not found.")
            return
        if not self.parameter_file:
            QMessageBox.information(self, "Parameter File Required",
                                    "Select a TOPAS parameter file before loading an aperture.")
            return
        if not os.path.exists(self.parameter_file):
            QMessageBox.warning(self, "Missing Parameter File", "Parameter file path is invalid.")
            return
        try:
            self._ensure_param_copy()
        except (OSError, RuntimeError):
            return
        try:
            _, radius_cm = self._validate_aperture(aperture_path)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Aperture", f"Aperture file appears invalid:\n{exc}")
            return
        self.aperture_radius_cm = radius_cm
        try:
            self._inject_aperture(aperture_path)
        except RuntimeError as exc:
            QMessageBox.critical(self, "Insertion Failed", str(exc))
            return
        except OSError as exc:
            QMessageBox.critical(self, "File Error", f"Could not update parameter file:\n{exc}")
            return
        msg = f"Aperture '{Path(aperture_path).name}' inserted into {Path(self.parameter_file).name}."
        self._console_sig.emit(msg + "\n")
        QMessageBox.information(self, "Aperture Applied", msg)

    def _validate_aperture(self, path):
        with open(path, encoding="utf-8") as f:
            first = f.readline()
            if not first:
                raise ValueError("File is empty")
            try:
                count = int(first.strip())
            except ValueError:
                raise ValueError("First line must be the number of points")
            read, max_r = 0, 0.0
            while read < count:
                line = f.readline()
                if not line:
                    raise ValueError("File ended before all points were read")
                stripped = line.strip()
                if not stripped:
                    continue
                parts = [p.strip() for p in stripped.split(",")]
                if len(parts) != 2:
                    raise ValueError(f"Invalid coordinate on line {read + 2}: {line.strip()}")
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError:
                    raise ValueError(f"Non-numeric coordinate on line {read + 2}")
                max_r = max(max_r, math.hypot(x, y))
                read += 1
        if count <= 0:
            raise ValueError("Aperture must have at least one point")
        return count, max_r / 10.0 if max_r > 0 else 1.0

    def _ensure_param_copy(self):
        if not self.parameter_file:
            return
        base, ext = os.path.splitext(self.parameter_file)
        if base.endswith("_aperture"):
            return
        new_path = base + "_aperture" + ext
        try:
            shutil.copyfile(self.parameter_file, new_path)
        except OSError as exc:
            QMessageBox.critical(self, "Copy Failed", f"Could not copy parameter file:\n{exc}")
            raise
        self.parameter_file = new_path
        self._cfg["parameter_file"] = new_path
        self._save_cfg()
        self._update_labels()

    def _inject_aperture(self, aperture_path):
        with open(self.parameter_file, encoding="utf-8") as f:
            lines = f.read().splitlines()
        marker = next(
            (i for i, ln in enumerate(lines) if ln.strip().startswith("# CUSTOM SLIT HERE")), -1
        )
        if marker == -1:
            raise RuntimeError("Parameter file has no '# CUSTOM SLIT HERE' marker.")
        end = marker + 1
        while end < len(lines) and lines[end].strip():
            end += 1
        existing = {}
        for ln in lines[marker + 1:end]:
            s = ln.strip()
            if s and not s.startswith("#") and "=" in s:
                existing[s.split("=", 1)[0].strip()] = ln
        ap_line = self._format_ap_line(aperture_path)
        block = self._build_ap_block(existing, ap_line)
        lines[marker + 1:end] = block
        backup = self.parameter_file + ".bak"
        if not os.path.exists(backup):
            shutil.copyfile(self.parameter_file, backup)
        with open(self.parameter_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _format_ap_line(self, aperture_path):
        param_dir = os.path.dirname(self.parameter_file) or os.getcwd()
        try:
            rel = os.path.relpath(aperture_path, param_dir).replace("\\", "/")
        except ValueError:
            rel = aperture_path
        return f's:Ge/Slit/InputFile = "{rel}"'

    def _get_or(self, m, key, default, fallback=None):
        if key in m:
            return m[key]
        if fallback and fallback in m and "=" in m[fallback]:
            return f"{key} ={m[fallback].split('=', 1)[1]}"
        return default

    def _build_ap_block(self, m, ap_line):
        r = self.aperture_radius_cm or 5.0
        hl = self._get_or(m, "d:Ge/Slit/HL", None, "d:Ge/Slit/HLZ") or "d:Ge/Slit/HL = 1.5 cm"
        return [
            's:Ge/Slit/Type     = "TsAperture"',
            self._get_or(m, "s:Ge/Slit/Parent",       's:Ge/Slit/Parent   = "SlitCollimator"'),
            self._get_or(m, "s:Ge/Slit/Material",     's:Ge/Slit/Material = "Air"'),
            ap_line,
            self._get_or(m, "s:Ge/Slit/FileFormat",   's:Ge/Slit/FileFormat = "XYCoordinates"'),
            self._get_or(m, "d:Ge/Slit/RMax",         f"d:Ge/Slit/RMax    = {r:.3f} cm"),
            hl,
            self._get_or(m, "d:Ge/Slit/TransX",       "d:Ge/Slit/TransX   = 0. cm"),
            self._get_or(m, "d:Ge/Slit/TransY",       "d:Ge/Slit/TransY   = 0. cm"),
            self._get_or(m, "d:Ge/Slit/TransZ",       "d:Ge/Slit/TransZ   = 0. cm"),
            self._get_or(m, "d:Ge/Slit/RotX",         "d:Ge/Slit/RotX     = 0. deg"),
            self._get_or(m, "d:Ge/Slit/RotY",         "d:Ge/Slit/RotY     = 0. deg"),
            self._get_or(m, "d:Ge/Slit/RotZ",         "d:Ge/Slit/RotZ     = 0. deg"),
            self._get_or(m, "sc:Ge/Slit/Color",       'sc:Ge/Slit/Color   = "blue"'),
            self._get_or(m, "s:Ge/Slit/DrawingStyle", 's:Ge/Slit/DrawingStyle = "Solid"'),
            self._get_or(m, "b:Ge/Slit/PrintPoints",  'b:Ge/Slit/PrintPoints = "False"'),
        ]

    # ── DICOM directory update ────────────────────────────────────────────

    def _update_dicom_directory(self):
        dicom_path = getattr(self._mw, "dicom_series_path", None)
        if not dicom_path or not os.path.isdir(dicom_path):
            QMessageBox.warning(self, "CT Required",
                                "No DICOM CT loaded. Load a CT series in the CT Viewer first.")
            return False
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            return False
        try:
            dicom_path = os.path.abspath(dicom_path)
            param_dir = os.path.dirname(self.parameter_file) or os.getcwd()
            try:
                rel = os.path.relpath(dicom_path, param_dir)
                path_str = rel if len(rel) < len(dicom_path) else dicom_path
            except ValueError:
                path_str = dicom_path
            path_str = path_str.replace("\\", "/")
            with open(self.parameter_file, encoding="utf-8") as f:
                content = f.read()
            pattern = r's:Ge/Patient/DicomDirectory\s*=\s*"[^"]*"'
            replacement = f's:Ge/Patient/DicomDirectory = "{path_str}"'
            content = re.sub(pattern, replacement, content) if re.search(pattern, content) \
                else content + f"\n{replacement}\n"
            with open(self.parameter_file, "w", encoding="utf-8") as f:
                f.write(content)
            self._console_sig.emit(f"Updated DICOM directory: {path_str}\n\n")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to update DICOM directory:\n{exc}")
            return False

    def _update_output_filenames(self):
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            with open(self.parameter_file, encoding="utf-8") as f:
                content = f.read()
            content = re.sub(
                r'(s:Sc/\w+/OutputFile\s*=\s*")[^"]*(")',
                lambda m: f"{m.group(1)}dose_{ts}{m.group(2)}",
                content,
            )
            with open(self.parameter_file, "w", encoding="utf-8") as f:
                f.write(content)
            self._console_sig.emit(f"Output files will use timestamp: {ts}\n\n")
        except Exception as exc:
            self._console_sig.emit(f"Warning: could not update output filenames: {exc}\n")


class CTViewerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FLASH TPS")
        self.resize(1400, 900)

        self.image = None
        self.reader = None
        self.F = [1, 0, 0]
        self.G = [0, 1, 0]
        self.N = [0, 0, 1]
        self.views = {}
        self.slice_planes = {}
        self.image_style = None
        self.trackball_style = None
        self.show_rulers = True

        # RT overlays
        self.structures = {}   # {name: {color, vtk_mask, actor_3d, overlays: {view: {actor, reslice, lut}}, visible}}
        self.dose_image = None
        self.dose_reslices = {}   # {view_name: vtkImageReslice}
        self.dose_actors = {}     # {view_name: vtkImageActor}
        self.isodose_actors = {}  # {view_name: [vtkActor, ...]}
        self._max_dose = 1.0
        self.recents = RecentFilesManager()
        self.dicom_series_path = None  # exposed to MonteCarloWidget

        self._build_ui()
        self._build_menubar()

    # ------------------------------------------------------------------
    # Home page
    # ------------------------------------------------------------------

    def _build_placeholder_tab(self, name):
        page = QWidget()
        layout = QVBoxLayout(page)
        label = QLabel(f"{name} — coming soon")
        label.setAlignment(Qt.AlignCenter)
        f = label.font()
        f.setPointSize(18)
        label.setFont(f)
        label.setStyleSheet("color: gray;")
        layout.addStretch()
        layout.addWidget(label)
        layout.addStretch()
        return page

    def _build_home_page(self):
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(18)

        # ── Title ───────────────────────────────────────────────────────────
        title = QLabel("FLASH TPS")
        title.setAlignment(Qt.AlignCenter)
        f = title.font()
        f.setPointSize(28)
        f.setBold(True)
        title.setFont(f)
        root.addWidget(title)

        # ── Middle row: workspace status | recent files ─────────────────────
        mid = QHBoxLayout()
        mid.setSpacing(16)

        status_box = QGroupBox("Workspace Status")
        sg = QGridLayout(status_box)
        sg.setHorizontalSpacing(12)
        sg.setVerticalSpacing(8)

        rows = (
            ("CT Volume:", "_home_ct_status",     "Not loaded"),
            ("Dose:",      "_home_dose_status",   "Not loaded"),
            ("Structures:", "_home_struct_status", "Not loaded"),
            ("AI Model:",  "_home_ai_status",     "No model"),
        )
        for r, (caption, attr, default_text) in enumerate(rows):
            cap = QLabel(caption)
            cf = cap.font()
            cf.setBold(True)
            cap.setFont(cf)
            sg.addWidget(cap, r, 0)
            value = QLabel(default_text)
            setattr(self, attr, value)
            sg.addWidget(value, r, 1)
        sg.setColumnStretch(1, 1)
        sg.setRowStretch(len(rows), 1)

        mid.addWidget(status_box, 1)

        recent_box = QGroupBox("Recent Files")
        rh = QHBoxLayout(recent_box)
        rh.setSpacing(16)

        self._recent_btn_lists = {}
        for category, label in (("ct", "CT Data"), ("dose", "Dose Files"), ("rtstruct", "RT Structs")):
            col = QVBoxLayout()
            col.setSpacing(2)
            hdr = QLabel(label)
            hf = hdr.font()
            hf.setBold(True)
            hdr.setFont(hf)
            col.addWidget(hdr)
            btns = []
            for _ in range(self.recents.max_items):
                b = QPushButton()
                b.setFlat(True)
                b.setStyleSheet(
                    "QPushButton { text-align: left; color: palette(link); }"
                    "QPushButton:hover { text-decoration: underline; }"
                )
                b.setVisible(False)
                b.clicked.connect(self._make_recent_handler(category, b))
                col.addWidget(b)
                btns.append(b)
            col.addStretch()
            self._recent_btn_lists[category] = btns
            rh.addLayout(col, 1)

        mid.addWidget(recent_box, 2)
        root.addLayout(mid)

        # ── Quick Actions ────────────────────────────────────────────────────
        actions_box = QGroupBox("Quick Actions")
        ag = QGridLayout(actions_box)
        ag.setHorizontalSpacing(12)
        ag.setVerticalSpacing(8)

        def _go(key):
            return lambda: self.tabs.setCurrentIndex(self._tab_index[key])

        action_buttons = (
            (0, 0, "Load Recent Session", self._home_load_recent_session),
            (0, 1, "Load CT…",            self._home_load_ct),
            (1, 0, "Load Dose…",          self._on_load_rtdose),
            (1, 1, "Load RTSTRUCT…",      self._home_load_rtstruct),
            (2, 0, "Open CT Viewer",      _go("ct")),
            (2, 1, "Open Collimator",     _go("cc")),
            (3, 0, "Open Monte Carlo",    _go("mc")),
            (3, 1, "Open AI Panel",       _go("ai")),
        )
        for r, c, text, slot in action_buttons:
            b = QPushButton(text)
            b.clicked.connect(slot)
            ag.addWidget(b, r, c)
        ag.setColumnStretch(0, 1)
        ag.setColumnStretch(1, 1)

        root.addWidget(actions_box)
        root.addStretch()

        self._refresh_home_status()
        return page

    def _home_load_recent_session(self):
        entries = self.recents.get("ct")
        if not entries:
            QMessageBox.information(self, "No recent session", "No recent CT files found.")
            return
        path = entries[0]
        self._load_path(path)
        self.tabs.setCurrentIndex(self._tab_index["ct"])

    def _make_recent_handler(self, category, btn):
        def _handler():
            path = btn.toolTip()
            if not path:
                return
            ct_idx = self._tab_index["ct"]
            if category == "ct":
                self._load_path(path)
                self.tabs.setCurrentIndex(ct_idx)
                return
            if not self.image:
                QMessageBox.warning(self, "No CT", "Load a CT scan first.")
                return
            self.tabs.setCurrentIndex(ct_idx)
            if category == "rtstruct":
                if path.endswith((".nii", ".nii.gz")):
                    self._on_load_nifti_seg_path(path)
                else:
                    self._on_load_rtstruct_path(path)
            elif category == "dose":
                self._on_load_rtdose_path(path)
        return _handler

    def _refresh_home_status(self):
        """Update workspace status labels and recent file buttons on the home page."""
        loaded_style = "color: green;"
        empty_style = "color: gray;"

        if self.image:
            d = self.image.GetDimensions()
            sp = self.image.GetSpacing()
            self._home_ct_status.setText(
                f"{d[0]}×{d[1]}×{d[2]} vox  |  {sp[0]:.3f} mm"
            )
            self._home_ct_status.setStyleSheet(loaded_style)
        else:
            self._home_ct_status.setText("Not loaded")
            self._home_ct_status.setStyleSheet(empty_style)

        if self.dose_image:
            self._home_dose_status.setText(f"loaded (max {self._max_dose:.2f} Gy)")
            self._home_dose_status.setStyleSheet(loaded_style)
        else:
            self._home_dose_status.setText("Not loaded")
            self._home_dose_status.setStyleSheet(empty_style)

        n = len(self.structures)
        if n:
            self._home_struct_status.setText(
                f"{n} structure{'s' if n != 1 else ''} loaded"
            )
            self._home_struct_status.setStyleSheet(loaded_style)
        else:
            self._home_struct_status.setText("Not loaded")
            self._home_struct_status.setStyleSheet(empty_style)

        self._home_ai_status.setText("No model")
        self._home_ai_status.setStyleSheet(empty_style)

        for category, btns in self._recent_btn_lists.items():
            entries = self.recents.get(category)
            for i, btn in enumerate(btns):
                if i < len(entries):
                    path = entries[i]
                    label = Path(path).name or path
                    btn.setText(label)
                    btn.setToolTip(path)
                    btn.setVisible(True)
                else:
                    btn.setVisible(False)

    # Home-page loaders — load and jump to viewer
    def _home_load_ct(self):
        self.activateWindow()
        msg = QMessageBox(self)
        msg.setWindowTitle("Load CT")
        msg.setText("DICOM folder or NIfTI file?")
        btn_dicom = msg.addButton("DICOM Folder", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI File", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()
        path = None
        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select NIfTI file", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            self.recents.add("ct", path)
            self._load_path(path)
            self.tabs.setCurrentIndex(self._tab_index["ct"])

    def _home_load_nifti_seg(self):
        self.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open NIfTI Segmentation", "", "NIfTI (*.nii *.nii.gz);;All files (*)"
        )
        if path:
            self.recents.add("rtstruct", path)
            self._on_load_nifti_seg_path(path)
            self.tabs.setCurrentIndex(self._tab_index["ct"])

    def _home_load_rtstruct(self):
        self.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.recents.add("rtstruct", path)
            self._on_load_rtstruct_path(path)
            self.tabs.setCurrentIndex(self._tab_index["ct"])

    def _build_ui(self):
        self.tabs = CenteredTabs()

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 14, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.tabs)
        self.setCentralWidget(central)

        # Tab order: Home, CT, CC, MC, DVH, AI
        self._tab_index = {}
        self._tab_index["home"] = self.tabs.addTab(self._build_home_page(), "Home")

        viewer = QWidget()
        self._tab_index["ct"] = self.tabs.addTab(viewer, "CT")

        self._tab_index["cc"] = self.tabs.addTab(self._build_placeholder_tab("Collimator"), "CC")

        self.mc_widget = MonteCarloWidget(self)
        self._tab_index["mc"] = self.tabs.addTab(self.mc_widget, "MC")

        self._tab_index["dvh"] = self.tabs.addTab(self._build_placeholder_tab("DVH"), "DVH")
        self._tab_index["ai"] = self.tabs.addTab(self._build_placeholder_tab("AI Panel"), "AI")

        main_layout = QHBoxLayout(viewer)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- Sidebar ---
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(8, 8, 8, 8)

        btn_load = QPushButton("Open DICOM / NIfTI...")
        btn_load.clicked.connect(self._on_load)
        sb.addWidget(btn_load)
        sb.addWidget(self._separator())

        self.info_label = QLabel("No data loaded.")
        self.info_label.setWordWrap(True)
        sb.addWidget(self.info_label)
        sb.addWidget(self._separator())

        # View Controls \u2014 collapsible, contains windowing / slice / 3D surface / rulers
        _, vc = self._collapsible_section("View Controls", sb)

        vc.addWidget(QLabel("Windowing"))
        self.wl_window_slider = self._make_slider(1, 3000, 400)
        self.wl_level_slider = self._make_slider(-1024, 3000, 40)
        for slider in (self.wl_window_slider, self.wl_level_slider):
            slider.valueChanged.connect(self._on_wl_sliders_changed)
        vc.addLayout(self._labeled_slider("Window:", self.wl_window_slider))
        vc.addLayout(self._labeled_slider("Level:", self.wl_level_slider))
        btn_reset = QPushButton("Reset Windowing")
        btn_reset.clicked.connect(self._on_reset_windowing)
        vc.addWidget(btn_reset)
        vc.addWidget(self._separator())

        vc.addWidget(QLabel("Slice"))
        self.slice_axial = self._make_slider(0, 0, 0)
        self.slice_coronal = self._make_slider(0, 0, 0)
        self.slice_sagittal = self._make_slider(0, 0, 0)
        for slider in (self.slice_axial, self.slice_coronal, self.slice_sagittal):
            slider.setEnabled(False)
        self.slice_axial.valueChanged.connect(lambda v: self._on_slice_slider("Axial", v))
        self.slice_coronal.valueChanged.connect(lambda v: self._on_slice_slider("Coronal", v))
        self.slice_sagittal.valueChanged.connect(lambda v: self._on_slice_slider("Sagittal", v))
        vc.addLayout(self._labeled_slider("Axial:", self.slice_axial))
        vc.addLayout(self._labeled_slider("Coronal:", self.slice_coronal))
        vc.addLayout(self._labeled_slider("Sagittal:", self.slice_sagittal))
        vc.addWidget(self._separator())

        vc.addWidget(QLabel("3D Surface"))
        self.iso_slider = self._make_slider(-1000, 2000, 800)
        self.opacity_3d_slider = self._make_slider(0, 100, 20)
        self.iso_slider.valueChanged.connect(self._on_iso_changed)
        self.opacity_3d_slider.valueChanged.connect(self._on_3d_opacity_changed)
        vc.addLayout(self._labeled_slider("ISO (HU):", self.iso_slider))
        vc.addLayout(self._labeled_slider("3D Opacity %:", self.opacity_3d_slider))
        vc.addWidget(self._separator())

        btn_rulers = QPushButton("Toggle Rulers")
        btn_rulers.clicked.connect(self._on_toggle_rulers)
        vc.addWidget(btn_rulers)

        sb.addWidget(self._separator())

        # Flip / Rotate \u2014 collapsible
        _, flip_layout = self._collapsible_section("Flip / Rotate", sb)
        flip_row = QHBoxLayout()
        for axis in ("X", "Y", "Z"):
            btn = QPushButton(f"Flip {axis}")
            btn.clicked.connect(lambda checked=False, a=axis: self._on_flip(a))
            flip_row.addWidget(btn)
        flip_layout.addLayout(flip_row)

        rot_row = QHBoxLayout()
        for axis in ("X", "Y", "Z"):
            btn = QPushButton(f"Rot {axis}")
            btn.clicked.connect(lambda checked=False, a=axis: self._on_rotate(a))
            rot_row.addWidget(btn)
        flip_layout.addLayout(rot_row)

        self.orient_label = QLabel("F=  G=  N=")
        self.orient_label.setFont(QFont("Menlo", 9))
        flip_layout.addWidget(self.orient_label)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("Export"))
        btn_nifti = QPushButton("Save NIfTI (.nii.gz)")
        btn_nifti.clicked.connect(self._on_save_nifti)
        sb.addWidget(btn_nifti)
        btn_dicom = QPushButton("Save DICOM (for TOPAS/TPS)")
        btn_dicom.clicked.connect(self._on_save_dicom)
        sb.addWidget(btn_dicom)
        sb.addWidget(self._separator())

        # RT Overlays — collapsible
        _, rt = self._collapsible_section("RT Overlays", sb)

        btn_rtstruct = QPushButton("Load RTStruct (.dcm)")
        btn_rtstruct.clicked.connect(self._on_load_rtstruct)
        rt.addWidget(btn_rtstruct)
        btn_nifti_seg = QPushButton("Load NIfTI Seg (.nii/.nii.gz)")
        btn_nifti_seg.clicked.connect(self._on_load_nifti_seg)
        rt.addWidget(btn_nifti_seg)
        btn_rtdose = QPushButton("Load RTDose (.dcm)")
        btn_rtdose.clicked.connect(self._on_load_rtdose)
        rt.addWidget(btn_rtdose)
        rt.addWidget(self._separator())

        rt.addWidget(QLabel("Structures"))
        self.struct_list = QListWidget()
        self.struct_list.setMaximumHeight(120)
        self.struct_list.itemChanged.connect(self._on_struct_item_changed)
        rt.addWidget(self.struct_list)
        self.struct_opacity_slider = self._make_slider(0, 100, 50)
        self.struct_opacity_slider.valueChanged.connect(self._on_struct_opacity_changed)
        rt.addLayout(self._labeled_slider("Opacity %:", self.struct_opacity_slider))
        self.struct_fill_cb = QCheckBox("Show fill")
        self.struct_fill_cb.setChecked(True)
        self.struct_fill_cb.toggled.connect(self._on_struct_fill_toggled)
        rt.addWidget(self.struct_fill_cb)
        rt.addWidget(self._separator())

        self.dose_overlay_cb = QCheckBox("Show Dose Overlay")
        self.dose_overlay_cb.setChecked(False)
        self.dose_overlay_cb.toggled.connect(self._on_dose_overlay_toggled)
        rt.addWidget(self.dose_overlay_cb)
        self.dose_opacity_slider = self._make_slider(0, 100, 40)
        self.dose_opacity_slider.valueChanged.connect(self._on_dose_opacity_changed)
        rt.addLayout(self._labeled_slider("Dose Opacity:", self.dose_opacity_slider))
        self.isodose_cb = QCheckBox("Show Isodose Lines")
        self.isodose_cb.setChecked(False)
        self.isodose_cb.toggled.connect(self._on_isodose_toggled)
        rt.addWidget(self.isodose_cb)

        sb.addStretch()

        # --- VTK Widget ---
        self.vtk_widget = QVTKRenderWindowInteractor(viewer)
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.iren = self.render_window.GetInteractor()

        # Four renderers
        self.ren_axial = self._make_renderer(VIEWPORTS["Axial"])
        self.ren_coronal = self._make_renderer(VIEWPORTS["Coronal"])
        self.ren_sagittal = self._make_renderer(VIEWPORTS["Sagittal"])
        self.ren_3d = self._make_renderer(VIEWPORTS["3D"], bg=(0.05, 0.05, 0.12))

        # VTK interaction style — image style for 2D panels only;
        # 3D rotation is handled manually so drags can't escape their starting panel.
        self.image_style = vtk.vtkInteractorStyleImage()
        self.image_style.SetInteractionModeToImage2D()

        self._drag_renderer = None  # renderer where button was pressed
        self._drag_left = False
        self._drag_right = False
        self._last_xy = (0, 0)

        self.iren.SetInteractorStyle(self.image_style)
        # Priority 100 → our observers run before the style's built-in handlers.
        # Store tags so _abort_event() can call GetCommand(tag).AbortFlagOn().
        self._obs_tags = {}
        observers = [
            ("MouseWheelForwardEvent", self._on_scroll_forward),
            ("MouseWheelBackwardEvent", self._on_scroll_backward),
            ("MouseMoveEvent", self._on_mouse_move_3d),
            ("LeftButtonPressEvent", self._on_button_press),
            ("RightButtonPressEvent", self._on_button_press),
            ("MiddleButtonPressEvent", self._on_button_press),
            ("LeftButtonReleaseEvent", self._on_button_release),
            ("RightButtonReleaseEvent", self._on_button_release),
            ("MiddleButtonReleaseEvent", self._on_button_release),
        ]
        for event, callback in observers:
            self._obs_tags[event] = self.iren.AddObserver(event, callback, 100.0)
        self.iren.RemoveObservers("CharEvent")
        self.iren.RemoveObservers("KeyPressEvent")
        self.iren.AddObserver("KeyPressEvent", self._on_key_press)

        # Layout — sidebar on the right, scrollable
        sb.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(300)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(self.vtk_widget, 1)
        main_layout.addWidget(scroll)

        self.statusBar().showMessage(
            "Ready — click 'Open DICOM / NIfTI...' to load data"
        )

    def _collapsible_section(self, title, parent_layout):
        """Add a toggle button + collapsible body widget to parent_layout.
        Returns (body_widget, body_layout) so the caller can populate it."""
        btn = QToolButton()
        btn.setText(f"▶  {title}")
        btn.setCheckable(True)
        btn.setChecked(False)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setStyleSheet("QToolButton { text-align: left; font-weight: bold; }")
        parent_layout.addWidget(btn)

        body = QWidget()
        body.setVisible(False)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(8, 0, 0, 4)
        body_layout.setSpacing(4)
        parent_layout.addWidget(body)

        def _toggle(checked):
            body.setVisible(checked)
            btn.setText(f"{'▼' if checked else '▶'}  {title}")

        btn.toggled.connect(_toggle)
        return body, body_layout

    def _separator(self):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        return line

    def _make_slider(self, lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _labeled_slider(self, label, slider):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        row.addWidget(slider)
        return row

    def _build_menubar(self):
        mb = self.menuBar()

        # ── File ────────────────────────────────────────────────────────────
        file_menu = mb.addMenu("File")

        act = QAction("Open CT…", self)
        act.setShortcut(QKeySequence("Ctrl+L"))
        act.triggered.connect(self._on_load)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Load NIfTI Seg…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+N"))
        act.triggered.connect(self._on_load_nifti_seg)
        file_menu.addAction(act)

        act = QAction("Load RTStruct…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+R"))
        act.triggered.connect(self._on_load_rtstruct)
        file_menu.addAction(act)

        act = QAction("Load RTDose…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+D"))
        act.triggered.connect(self._on_load_rtdose)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Save NIfTI", self)
        act.setShortcut(QKeySequence("Ctrl+S"))
        act.triggered.connect(self._on_save_nifti)
        file_menu.addAction(act)

        act = QAction("Save DICOM", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act.triggered.connect(self._on_save_dicom)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Quit", self)
        act.setShortcut(QKeySequence("Ctrl+Q"))
        act.triggered.connect(self.close)
        file_menu.addAction(act)

        # ── View ────────────────────────────────────────────────────────────
        view_menu = mb.addMenu("View")

        for key, name in PRESET_KEYS.items():
            wl, ww = WINDOWING_PRESETS[name]
            act = QAction(name, self)
            act.setShortcut(QKeySequence(key))
            act.triggered.connect(
                lambda _checked=False, lvl=wl, w=ww: self._apply_preset(lvl, w)
            )
            view_menu.addAction(act)

        view_menu.addSeparator()

        act = QAction("Reset Windowing", self)
        act.setShortcut(QKeySequence("R"))
        act.triggered.connect(self._on_reset_windowing)
        view_menu.addAction(act)

        act = QAction("Toggle Rulers", self)
        act.setShortcut(QKeySequence("T"))
        act.triggered.connect(self._on_toggle_rulers)
        view_menu.addAction(act)

        # ── Navigate ────────────────────────────────────────────────────────
        nav_menu = mb.addMenu("Navigate")

        nav_entries = (
            ("Home", "home"),
            ("CT", "ct"),
            ("Collimator", "cc"),
            ("Monte Carlo", "mc"),
            ("DVH", "dvh"),
            ("AI Panel", "ai"),
        )
        for shortcut_idx, (label, key) in enumerate(nav_entries):
            act = QAction(label, self)
            act.setShortcut(QKeySequence(f"Ctrl+{shortcut_idx + 1}"))
            act.triggered.connect(
                lambda _checked=False, k=key: self.tabs.setCurrentIndex(self._tab_index[k])
            )
            nav_menu.addAction(act)

    # ------------------------------------------------------------------
    # Renderer / text helpers
    # ------------------------------------------------------------------

    def _make_renderer(self, viewport, bg=(0.08, 0.08, 0.08)):
        ren = vtk.vtkRenderer()
        ren.SetViewport(*viewport)
        ren.SetBackground(*bg)
        self.render_window.AddRenderer(ren)
        return ren

    def _text(
        self,
        text,
        nx,
        ny,
        size=13,
        color=(1, 1, 1),
        h_align="left",
        v_align="bottom",
        bold=False,
    ):
        actor = vtk.vtkTextActor()
        actor.SetInput(text)
        p = actor.GetTextProperty()
        p.SetFontSize(size)
        p.SetColor(*color)
        p.ShadowOn()
        p.SetBold(bold)
        {
            "left": p.SetJustificationToLeft,
            "center": p.SetJustificationToCentered,
            "right": p.SetJustificationToRight,
        }[h_align]()
        {
            "bottom": p.SetVerticalJustificationToBottom,
            "center": p.SetVerticalJustificationToCentered,
            "top": p.SetVerticalJustificationToTop,
        }[v_align]()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(nx, ny)
        return actor

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _on_load(self):
        # Return focus to Qt before opening any dialog — clicking the VTK
        # viewport steals focus and causes file dialogs to be unresponsive.
        self.vtk_widget.clearFocus()
        self.activateWindow()

        msg = QMessageBox(self)
        msg.setWindowTitle("Choose input type")
        msg.setText("Load a DICOM folder or a NIfTI file?")
        btn_dicom = msg.addButton("DICOM Folder", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI File", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()

        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
            if path:
                self._load_path(path)
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select NIfTI file", "", "NIfTI files (*.nii *.nii.gz)"
            )
            if path:
                self._load_path(path)

    def _load_path(self, path):
        self._clear_rt_overlays()
        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        self.slice_planes.clear()

        for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal, self.ren_3d):
            ren.RemoveAllViewProps()
        self.views.clear()

        if os.path.isdir(path):
            reader = vtk.vtkDICOMImageReader()
            reader.SetDirectoryName(path)
            self.dicom_series_path = path
        elif path.endswith((".nii", ".nii.gz")):
            reader = vtk.vtkNIFTIImageReader()
            reader.SetFileName(path)
        else:
            QMessageBox.critical(self, "Error", f"Unsupported: {path}")
            return

        reader.Update()
        self.reader = reader
        self.image = reader.GetOutput()
        self.F, self.G, self.N = utils.extract_orientation(reader)

        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        lo, hi = self.image.GetScalarRange()
        center = self.image.GetCenter()
        init_wl = (lo + hi) / 2.0
        init_ww = hi - lo

        self.info_label.setText(
            f"Dims: {dims[0]}x{dims[1]}x{dims[2]}\n"
            f"Spacing: {spacing[0]:.4f} x {spacing[1]:.4f} x {spacing[2]:.4f}\n"
            f"HU: [{lo:.0f}, {hi:.0f}]"
        )
        self._update_orient_label()

        mpr_renderers = {
            "Axial": self.ren_axial,
            "Coronal": self.ren_coronal,
            "Sagittal": self.ren_sagittal,
        }
        for view_name, renderer in mpr_renderers.items():
            self.views[view_name] = self._setup_mpr(
                renderer, view_name, center, init_wl, init_ww
            )

        self._update_mpr_orientations()
        self._setup_3d(self.ren_3d, lo, hi)
        self._setup_3d_surface()
        self._setup_slice_planes(init_wl, init_ww)
        self.ren_3d.AddActor2D(self._text("3D Slice Planes", 0.02, 0.94, size=13))

        self._init_slice_sliders()
        self._init_crosshairs()
        self._update_crosshairs()

        # Sync W/L sliders to initial windowing
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(True)
        self.wl_window_slider.setValue(int(init_ww))
        self.wl_level_slider.setValue(int(init_wl))
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(False)

        self.recents.add("ct", path)
        self._refresh_home_status()
        self.render_window.Render()
        self.statusBar().showMessage(f"Loaded: {path}")

    # ------------------------------------------------------------------
    # MPR pipeline
    # ------------------------------------------------------------------

    def _setup_mpr(self, renderer, label, init_origin, init_wl, init_ww):
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(self.image)
        reslice.SetOutputDimensionality(2)
        reslice.SetInterpolationModeToLinear()
        reslice.SetAutoCropOutput(True)
        reslice.SetResliceAxesOrigin(*init_origin)

        lut = _make_lut(init_wl - init_ww / 2.0, init_wl + init_ww / 2.0)
        color_map = vtk.vtkImageMapToColors()
        color_map.SetLookupTable(lut)
        color_map.SetInputConnection(reslice.GetOutputPort())

        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
        renderer.AddActor(actor)
        renderer.GetActiveCamera().ParallelProjectionOn()

        outline_source = vtk.vtkOutlineSource()
        outline_source.SetBounds(actor.GetBounds())
        outline_mapper = vtk.vtkPolyDataMapper()
        outline_mapper.SetInputConnection(outline_source.GetOutputPort())
        outline_actor = vtk.vtkActor()
        outline_actor.SetMapper(outline_mapper)
        outline_actor.GetProperty().SetColor(*VIEW_COLORS[label])
        outline_actor.GetProperty().SetLineWidth(3)
        outline_actor.GetProperty().SetOpacity(0.8)
        renderer.AddActor(outline_actor)

        renderer.AddActor2D(
            self._text(label, 0.02, 0.08, size=18, v_align="bottom", bold=True)
        )
        slice_actor = self._text("Slice ? / ?", 0.02, 0.03, size=14)
        renderer.AddActor2D(slice_actor)

        bottom_axis = _make_ruler_axis()
        left_axis = _make_ruler_axis()
        renderer.AddActor(bottom_axis)
        renderer.AddActor(left_axis)

        edge_specs = {
            "L": (0.02, 0.50, "left", "center"),
            "R": (0.98, 0.50, "right", "center"),
            "T": (0.50, 0.94, "center", "top"),
            "B": (0.50, 0.02, "center", "bottom"),
        }
        edge_actors = {}
        for side, (nx, ny, h, v) in edge_specs.items():
            edge_actors[side] = self._text(
                "?",
                nx,
                ny,
                size=30,
                color=RULER_COLOR,
                h_align=h,
                v_align=v,
                bold=True,
            )
            renderer.AddActor2D(edge_actors[side])

        return {
            "reslice": reslice,
            "image_actor": actor,
            "lut": lut,
            "color_map": color_map,
            "slice_actor": slice_actor,
            "edge_actors": edge_actors,
            "renderer": renderer,
            "bottom_axis": bottom_axis,
            "left_axis": left_axis,
            "outline_source": outline_source,
        }

    def _update_mpr_orientations(self):
        for view_name, d in self.views.items():
            params = utils.get_mpr_params(view_name, self.F, self.G, self.N, self.image)
            d["dc"] = params["dc"]
            d["axis"] = params["axis"]
            d["bounds_min"] = params["bounds_min"]
            d["bounds_max"] = params["bounds_max"]
            d["spacing"] = params["spacing_n"]
            d["n_img"] = params["n_img"]

            d["reslice"].SetResliceAxesDirectionCosines(*params["dc"])

            # Recompute output spacing to match the new orientation's voxel pitch.
            # Without this, a flip can swap which image axis maps to row vs column,
            # producing a near-zero output extent in one dimension.
            sp = self.image.GetSpacing()
            r_img = params["dc"][0:3]
            u_img = params["dc"][3:6]
            sp_r = abs(sp[0] * r_img[0]) + abs(sp[1] * r_img[1]) + abs(sp[2] * r_img[2])
            sp_u = abs(sp[0] * u_img[0]) + abs(sp[1] * u_img[1]) + abs(sp[2] * u_img[2])
            sp_r = max(sp_r, 1e-6)
            sp_u = max(sp_u, 1e-6)
            d["reslice"].SetOutputSpacing(sp_r, sp_u, 1.0)
            self._sync_mask_overlay_spacing(view_name)

            origin = list(d["reslice"].GetResliceAxesOrigin())

            proj = _dot(origin, params["n_img"])
            span = params["bounds_max"] - params["bounds_min"]
            total = max(1, round(span / params["spacing_n"])) + 1

            # Clamp projection to valid range; reset to center if outside bounds
            if proj < params["bounds_min"] or proj > params["bounds_max"]:
                center = self.image.GetCenter()
                proj = _dot(list(center), params["n_img"])
                proj = max(params["bounds_min"], min(params["bounds_max"], proj))
                d["reslice"].SetResliceAxesOrigin(*center)
                origin = list(center)

            current = min(
                total,
                max(1, round((proj - params["bounds_min"]) / params["spacing_n"]) + 1),
            )
            d["total"] = total
            d["slice_actor"].SetInput(f"Slice {current} / {total}")

            # Sync sidebar slice slider to new position
            slider = self._slider_for_view(view_name)
            if slider is not None:
                slider.blockSignals(True)
                slider.setRange(0, total - 1)
                slider.setValue(max(0, current - 1))
                slider.blockSignals(False)

            el = utils.edge_labels(params["dc"], self.F, self.G, self.N)
            for side, actor in d["edge_actors"].items():
                actor.SetInput(el[side])

            d["reslice"].Update()
            d["outline_source"].SetBounds(d["image_actor"].GetBounds())
            bounds = d["reslice"].GetOutput().GetBounds()
            utils.update_rulers(d["bottom_axis"], d["left_axis"], bounds)

            # Hide crosshairs before ResetCamera so stale line coords don't distort bounds
            for which in ("h", "v"):
                key = f"crosshair_{which}"
                if key in d:
                    d[key][1].VisibilityOff()

            d["renderer"].ResetCamera()
            d["renderer"].GetActiveCamera().Zoom(0.85)

            # Restore crosshair visibility
            for which in ("h", "v"):
                key = f"crosshair_{which}"
                if key in d:
                    d[key][1].VisibilityOn()

        self._sync_slice_planes()
        self._update_crosshairs()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # 3D volume
    # ------------------------------------------------------------------

    def _setup_3d(self, renderer, lo, hi):
        opacity = vtk.vtkPiecewiseFunction()
        opacity.AddPoint(lo, 0.00)
        opacity.AddPoint(max(lo, -1000), 0.00)
        opacity.AddPoint(max(lo, -800), 0.00)
        opacity.AddPoint(max(lo, -50), 0.05)
        opacity.AddPoint(min(hi, 40), 0.15)
        opacity.AddPoint(min(hi, 400), 0.40)
        opacity.AddPoint(min(hi, 600), 0.80)
        opacity.AddPoint(hi, 1.00)

        color = vtk.vtkColorTransferFunction()
        color.AddRGBPoint(lo, 0.00, 0.00, 0.00)
        color.AddRGBPoint(max(lo, -1000), 0.00, 0.00, 0.00)
        color.AddRGBPoint(max(lo, -50), 0.90, 0.80, 0.70)
        color.AddRGBPoint(min(hi, 40), 0.90, 0.50, 0.50)
        color.AddRGBPoint(min(hi, 400), 1.00, 0.90, 0.70)
        color.AddRGBPoint(hi, 1.00, 1.00, 1.00)

        gradient = vtk.vtkPiecewiseFunction()
        gradient.AddPoint(0, 0.0)
        gradient.AddPoint(50, 0.9)

        prop = vtk.vtkVolumeProperty()
        prop.SetScalarOpacity(opacity)
        prop.SetColor(color)
        prop.SetGradientOpacity(gradient)
        prop.ShadeOn()
        prop.SetAmbient(0.1)
        prop.SetDiffuse(0.9)
        prop.SetSpecular(0.2)
        prop.SetSpecularPower(10.0)
        prop.SetInterpolationTypeToLinear()

        mapper = vtk.vtkSmartVolumeMapper()
        mapper.SetInputData(self.image)
        mapper.SetBlendModeToComposite()

        self.volume_actor = vtk.vtkVolume()
        self.volume_actor.SetMapper(mapper)
        self.volume_actor.SetProperty(prop)
        renderer.AddVolume(self.volume_actor)
        renderer.SetBackground(0.05, 0.05, 0.12)

    def _slice_index_for_view(self, view_name):
        if not self.image or view_name not in self.views:
            return 0
        d = self.views[view_name]
        axis = d.get("axis", 0)
        spacing = self.image.GetSpacing()
        if spacing[axis] == 0:
            return 0
        image_origin = self.image.GetOrigin()
        plane_origin = d["reslice"].GetResliceAxesOrigin()
        dims = self.image.GetDimensions()
        idx = int(round((plane_origin[axis] - image_origin[axis]) / spacing[axis]))
        return max(0, min(dims[axis] - 1, idx))

    def _setup_slice_planes(self, level, window):
        if not self.image or not self.views:
            return

        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        self.slice_planes.clear()

        for view_name in ("Sagittal", "Coronal", "Axial"):
            d = self.views.get(view_name)
            if d is None:
                continue

            plane = vtk.vtkImagePlaneWidget()
            plane.SetInteractor(self.iren)
            plane.SetDefaultRenderer(self.ren_3d)
            plane.SetInputData(self.image)
            plane.SetPlaneOrientation(d["axis"])
            plane.SetSliceIndex(self._slice_index_for_view(view_name))
            plane.SetWindowLevel(window, level)
            plane.SetResliceInterpolateToLinear()
            plane.DisplayTextOff()
            plane.RestrictPlaneToVolumeOn()
            plane.TextureInterpolateOn()
            plane.GetPlaneProperty().SetColor(*VIEW_COLORS[view_name])
            plane.GetPlaneProperty().SetOpacity(0.30)
            try:
                plane.GetTexturePlaneProperty().SetOpacity(0.30)
            except Exception:
                pass
            plane.SetPriority(-1)
            plane.SetEnabled(True)

            self.slice_planes[view_name] = plane

        self.ren_3d.ResetCamera()
        self.ren_3d.ResetCameraClippingRange()

    def _sync_slice_plane(self, view_name):
        plane = self.slice_planes.get(view_name)
        d = self.views.get(view_name)
        if plane is None or d is None:
            return
        plane.SetPlaneOrientation(d["axis"])
        plane.SetSliceIndex(self._slice_index_for_view(view_name))

    def _sync_slice_planes(self):
        for view_name in self.slice_planes:
            self._sync_slice_plane(view_name)

    def _set_slice_plane_window_level(self, level, window):
        for plane in self.slice_planes.values():
            plane.SetWindowLevel(window, level)

    # ------------------------------------------------------------------
    # VTK interaction callbacks
    # ------------------------------------------------------------------

    def _abort_event(self, event):
        tag = self._obs_tags.get(event)
        if tag is None:
            return
        cmd = self.iren.GetCommand(tag)
        if cmd is not None:
            cmd.AbortFlagOn()

    def _on_button_press(self, obj, event):
        x, y = self.iren.GetEventPosition()
        self._drag_renderer = self.iren.FindPokedRenderer(x, y)
        self._last_xy = (x, y)
        if "Left" in event:
            self._drag_left = True
        elif "Right" in event:
            self._drag_right = True
        if self._drag_renderer is self.ren_3d:
            self._abort_event(event)

    def _on_button_release(self, obj, event):
        if self._drag_renderer is self.ren_3d:
            self._abort_event(event)
        if "Left" in event:
            self._drag_left = False
        elif "Right" in event:
            self._drag_right = False
        if not self._drag_left and not self._drag_right:
            self._drag_renderer = None

    def _on_mouse_move_3d(self, obj, event):
        if self._drag_renderer is not self.ren_3d:
            return
        x, y = self.iren.GetEventPosition()
        lx, ly = self._last_xy
        dx, dy = x - lx, y - ly
        self._last_xy = (x, y)
        if dx == 0 and dy == 0:
            return
        cam = self.ren_3d.GetActiveCamera()
        if self._drag_left:
            cam.Azimuth(-dx * 0.3)
            cam.Elevation(dy * 0.3)
            cam.OrthogonalizeViewUp()
        elif self._drag_right:
            factor = max(0.1, 1.0 + dy * 0.005)
            cam.Dolly(factor)
        self.ren_3d.ResetCameraClippingRange()
        self.render_window.Render()
        self._abort_event(event)

    def _on_scroll_forward(self, obj, event):
        self._handle_scroll(event, +1, 1.15)

    def _on_scroll_backward(self, obj, event):
        self._handle_scroll(event, -1, 1.0 / 1.15)

    def _handle_scroll(self, event, slice_delta, dolly_factor):
        if not self.image:
            return
        ren = self.iren.FindPokedRenderer(*self.iren.GetEventPosition())
        if ren is self.ren_3d:
            self.ren_3d.GetActiveCamera().Dolly(dolly_factor)
            self.ren_3d.ResetCameraClippingRange()
            self.render_window.Render()
        else:
            self._step_slice(ren, slice_delta)
        self._abort_event(event)

    def _step_slice(self, renderer, delta):
        view = {
            self.ren_axial: "Axial",
            self.ren_coronal: "Coronal",
            self.ren_sagittal: "Sagittal",
        }.get(renderer)
        if view is None:
            return
        d = self.views[view]
        origin = list(d["reslice"].GetResliceAxesOrigin())
        normal = d["n_img"]
        spacing = d["spacing"]

        proj = _dot(origin, normal)
        new_proj = proj + spacing * delta

        if new_proj < d["bounds_min"]:
            new_proj = d["bounds_min"]
            delta = (new_proj - proj) / spacing
        elif new_proj > d["bounds_max"]:
            new_proj = d["bounds_max"]
            delta = (new_proj - proj) / spacing

        if delta == 0:
            return

        for i in range(3):
            origin[i] += normal[i] * spacing * delta

        d["reslice"].SetResliceAxesOrigin(*origin)
        d["reslice"].Update()
        d["outline_source"].SetBounds(d["image_actor"].GetBounds())

        current = min(
            d["total"], max(1, round((new_proj - d["bounds_min"]) / spacing) + 1)
        )
        d["slice_actor"].SetInput(f'Slice {current} / {d["total"]}')
        self._sync_slice_plane(view)

        # Sync sidebar slice slider (0-based index)
        slider = self._slider_for_view(view)
        if slider is not None:
            idx = max(0, current - 1)
            slider.blockSignals(True)
            slider.setValue(idx)
            slider.blockSignals(False)

        bounds = d["reslice"].GetOutput().GetBounds()
        utils.update_rulers(d["bottom_axis"], d["left_axis"], bounds)
        self._update_crosshairs()
        self._update_rt_overlays(view)
        self.render_window.Render()

    def _on_key_press(self, _obj, _event):
        key = self.iren.GetKeySym()
        if key in PRESET_KEYS:
            wl, ww = WINDOWING_PRESETS[PRESET_KEYS[key]]
            self._apply_preset(wl, ww)
        elif key == "r":
            self._on_reset_windowing()
        elif key == "t":
            self._on_toggle_rulers()
        elif key == "s":
            utils.save_nifti(
                self.image, self.F, self.G, self.N, "reoriented_scan.nii.gz"
            )
            self.statusBar().showMessage("Saved: reoriented_scan.nii.gz")
        elif key == "d":
            if self.image:
                utils.save_dicom(
                    self.image, self.F, self.G, self.N, "dicom_export", self.reader
                )
                self.statusBar().showMessage("Saved: dicom_export/")
        elif key in ("q", "Q", "Escape"):
            self.close()

    # ------------------------------------------------------------------
    # Sidebar button handlers
    # ------------------------------------------------------------------

    def _apply_preset(self, level, window):
        if not self.views:
            return
        lo, hi = level - window / 2.0, level + window / 2.0
        for d in self.views.values():
            d["lut"].SetRange(lo, hi)
            d["lut"].Modified()
        self._set_slice_plane_window_level(level, window)
        # Sync sidebar sliders without re-triggering this method
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(True)
        self.wl_window_slider.setValue(int(round(window)))
        self.wl_level_slider.setValue(int(round(level)))
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(False)
        self.render_window.Render()
        self.statusBar().showMessage(f"Windowing: WL={level}  WW={window}")

    def _on_reset_windowing(self):
        if not self.image:
            return
        lo, hi = self.image.GetScalarRange()
        self._apply_preset((lo + hi) / 2.0, hi - lo)

    def _on_flip(self, axis):
        if not self.image:
            return
        if axis == "X":
            self.F = [-v for v in self.F]
        elif axis == "Y":
            self.G = [-v for v in self.G]
        elif axis == "Z":
            self.N = [-v for v in self.N]
        self._update_mpr_orientations()
        self._update_orient_label()

    def _on_rotate(self, axis):
        if not self.image:
            return
        if axis == "X":
            self.G, self.N = self.N, [-v for v in self.G]
        elif axis == "Y":
            self.F, self.N = [-v for v in self.N], self.F
        elif axis == "Z":
            self.F, self.G = self.G, [-v for v in self.F]
        self._update_mpr_orientations()
        self._update_orient_label()

    def _on_toggle_rulers(self):
        if not self.views:
            return
        self.show_rulers = not self.show_rulers
        for view in self.views.values():
            view["bottom_axis"].SetVisibility(self.show_rulers)
            view["left_axis"].SetVisibility(self.show_rulers)
        self.render_window.Render()
        self.statusBar().showMessage(f"Rulers: {'ON' if self.show_rulers else 'OFF'}")

    def _on_save_nifti(self):
        if not self.image:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save NIfTI", "reoriented_scan.nii.gz", "NIfTI (*.nii.gz)"
        )
        if path:
            utils.save_nifti(self.image, self.F, self.G, self.N, path)
            self.statusBar().showMessage(f"Saved NIfTI: {path}")

    def _on_save_dicom(self):
        if not self.image:
            return
        path = QFileDialog.getExistingDirectory(
            self, "Select output folder for DICOM series"
        )
        if path:
            utils.save_dicom(self.image, self.F, self.G, self.N, path, self.reader)
            self.statusBar().showMessage(f"Saved DICOM: {path}")
            QMessageBox.information(
                self,
                "Export Complete",
                f"DICOM series exported to:\n{path}\n\n"
                f"TOPAS usage:\n"
                f'  s:Ge/Patient/DicomDirectory = "{os.path.abspath(path)}"',
            )

    def _update_orient_label(self):
        f = [round(v, 2) for v in self.F]
        g = [round(v, 2) for v in self.G]
        n = [round(v, 2) for v in self.N]
        self.orient_label.setText(f"F={f}\nG={g}\nN={n}")

    # ------------------------------------------------------------------
    # New: W/L sliders
    # ------------------------------------------------------------------

    def _on_wl_sliders_changed(self):
        ww = self.wl_window_slider.value()
        wl = self.wl_level_slider.value()
        self._apply_preset(wl, ww)

    # ------------------------------------------------------------------
    # New: slice sliders
    # ------------------------------------------------------------------

    def _init_slice_sliders(self):
        dims = self.image.GetDimensions()
        pairs = [
            (self.slice_axial, "Axial", dims[2]),
            (self.slice_coronal, "Coronal", dims[1]),
            (self.slice_sagittal, "Sagittal", dims[0]),
        ]
        for slider, _view, dim in pairs:
            slider.blockSignals(True)
            slider.setRange(0, dim - 1)
            slider.setValue(dim // 2)
            slider.setEnabled(True)
            slider.blockSignals(False)

    def _on_slice_slider(self, view_name, index):
        if not self.image or view_name not in self.views:
            return
        d = self.views[view_name]
        axis = d["axis"]
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        new_origin = list(d["reslice"].GetResliceAxesOrigin())
        new_origin[axis] = origin[axis] + index * spacing[axis]
        d["reslice"].SetResliceAxesOrigin(*new_origin)
        d["reslice"].Update()
        d["outline_source"].SetBounds(d["image_actor"].GetBounds())
        d["slice_actor"].SetInput(f'Slice {index + 1} / {d["total"]}')
        self._sync_slice_plane(view_name)
        self._update_crosshairs()
        self._update_rt_overlays(view_name)
        self.render_window.Render()

    def _slider_for_view(self, view_name):
        return {"Axial": self.slice_axial, "Coronal": self.slice_coronal,
                "Sagittal": self.slice_sagittal}.get(view_name)

    # ------------------------------------------------------------------
    # New: crosshairs
    # ------------------------------------------------------------------

    def _init_crosshairs(self):
        _CROSSHAIR_COLORS = {
            "Axial":    {"h": (0.0, 1.0, 0.0), "v": (1.0, 0.0, 0.0)},
            "Coronal":  {"h": (0.0, 0.0, 1.0), "v": (1.0, 0.0, 0.0)},
            "Sagittal": {"h": (0.0, 1.0, 0.0), "v": (0.0, 0.0, 1.0)},
        }
        for name, d in self.views.items():
            for which in ("h", "v"):
                src = vtk.vtkLineSource()
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(src.GetOutputPort())
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetColor(*_CROSSHAIR_COLORS[name][which])
                actor.GetProperty().SetLineWidth(2)
                actor.GetProperty().SetOpacity(0.7)
                d["renderer"].AddActor(actor)
                d[f"crosshair_{which}"] = (src, actor)

    def _update_crosshairs(self):
        if not self.image or not self.views:
            return
        dims = self.image.GetDimensions()
        ax = self.slice_axial.value()
        cor = self.slice_coronal.value()
        sag = self.slice_sagittal.value()

        for name, d in self.views.items():
            if "crosshair_h" not in d:
                continue
            bounds = d["image_actor"].GetBounds()
            bx0, bx1, by0, by1 = bounds[0], bounds[1], bounds[2], bounds[3]

            if name == "Axial":
                # horizontal = coronal intersection (Y axis in display)
                cor_y = by0 + (cor / max(dims[1] - 1, 1)) * (by1 - by0)
                sag_x = bx0 + (sag / max(dims[0] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, cor_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, cor_y, 0)
                d["crosshair_v"][0].SetPoint1(sag_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(sag_x, by1, 0)

            elif name == "Coronal":
                # horizontal = axial intersection; vertical = sagittal
                ax_y = by0 + (ax / max(dims[2] - 1, 1)) * (by1 - by0)
                sag_x = bx0 + (sag / max(dims[0] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, ax_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, ax_y, 0)
                d["crosshair_v"][0].SetPoint1(sag_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(sag_x, by1, 0)

            elif name == "Sagittal":
                # horizontal = coronal intersection; vertical = axial
                cor_y = by0 + (cor / max(dims[1] - 1, 1)) * (by1 - by0)
                ax_x = bx0 + (ax / max(dims[2] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, cor_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, cor_y, 0)
                d["crosshair_v"][0].SetPoint1(ax_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(ax_x, by1, 0)

    # ------------------------------------------------------------------
    # New: 3D surface (marching cubes)
    # ------------------------------------------------------------------

    def _setup_3d_surface(self):
        try:
            self.surface_filter = vtk.vtkFlyingEdges3D()
        except AttributeError:
            self.surface_filter = vtk.vtkMarchingCubes()
        self.surface_filter.SetInputData(self.image)
        self.surface_filter.ComputeNormalsOn()
        self.surface_filter.SetValue(0, self.iso_slider.value())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self.surface_filter.GetOutputPort())
        mapper.ScalarVisibilityOff()
        self.surface_actor = vtk.vtkActor()
        self.surface_actor.SetMapper(mapper)
        self.surface_actor.GetProperty().SetColor(0.9, 0.9, 0.8)
        self.surface_actor.GetProperty().SetOpacity(self.opacity_3d_slider.value() / 100.0)
        self.ren_3d.AddActor(self.surface_actor)

    def _on_iso_changed(self, value):
        if hasattr(self, "surface_filter"):
            self.surface_filter.SetValue(0, value)
            self.render_window.Render()

    def _on_3d_opacity_changed(self, value):
        if hasattr(self, "surface_actor"):
            self.surface_actor.GetProperty().SetOpacity(value / 100.0)
            self.render_window.Render()

    # ------------------------------------------------------------------
    # RT Overlays — RTStruct + RTDose
    # ------------------------------------------------------------------

    _ISODOSE_LEVELS = [
        (1.10, (1.0, 0.0, 0.5)),   # 110% — pink
        (1.00, (1.0, 0.0, 0.0)),   # 100% — red
        (0.95, (1.0, 1.0, 0.0)),   # 95%  — yellow
        (0.80, (0.0, 1.0, 0.0)),   # 80%  — green
        (0.50, (0.0, 1.0, 1.0)),   # 50%  — cyan
        (0.20, (0.0, 0.0, 1.0)),   # 20%  — blue
    ]

    # Map MPR view name -> renderer (used by overlay helpers below)
    @property
    def _ren_map(self):
        return {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                "Sagittal": self.ren_sagittal}

    def _clear_rt_overlays(self):
        """Remove all RT actors from renderers and reset state."""
        for s in self.structures.values():
            if s.get("actor_3d"):
                self.ren_3d.RemoveActor(s["actor_3d"])
            for view_name, ov in s.get("overlays", {}).items():
                ren = self._ren_map.get(view_name)
                if ren:
                    for key in ("actor", "contour_actor"):
                        if ov.get(key):
                            ren.RemoveActor(ov[key])
        self.structures.clear()
        for view_name, actor in self.dose_actors.items():
            ren = {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                   "Sagittal": self.ren_sagittal}.get(view_name)
            if ren:
                ren.RemoveActor(actor)
        self.dose_actors.clear()
        self.dose_reslices.clear()
        for view_name, actors in self.isodose_actors.items():
            ren = {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                   "Sagittal": self.ren_sagittal}.get(view_name)
            if ren:
                for a in actors:
                    ren.RemoveActor(a)
        self.isodose_actors.clear()
        self.dose_image = None
        self._max_dose = 1.0
        if hasattr(self, "struct_list"):
            self.struct_list.blockSignals(True)
            self.struct_list.clear()
            self.struct_list.blockSignals(False)

    def _on_load_rtstruct(self):
        """Sidebar button: pick file then delegate to path loader."""
        self.vtk_widget.clearFocus()
        self.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.recents.add("rtstruct", path)
            self._on_load_rtstruct_path(path)

    def _on_load_rtstruct_path(self, path):
        """Load RTStruct via rt-utils → binary masks → 2D + 3D overlays."""
        if not isinstance(self.reader, vtk.vtkDICOMImageReader):
            QMessageBox.warning(
                self, "DICOM CT required",
                "RTStruct loading requires the CT to be loaded from a DICOM directory.",
            )
            return
        try:
            from rt_utils import RTStructBuilder
            rtstruct = RTStructBuilder.create_from(
                dicom_series_path=self.reader.GetDirectoryName(),
                rt_struct_path=path,
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load RTStruct:\n{e}")
            return

        names = rtstruct.get_roi_names()
        roi_colors = self._rtstruct_roi_colors(path)
        opacity = self.struct_opacity_slider.value() / 100.0
        new_structures = {}
        for i, name in enumerate(names):
            try:
                mask = rtstruct.get_roi_mask_by_name(name)
            except Exception:
                continue
            if not mask.any():
                continue
            color = roi_colors.get(name) or self._auto_color(i, len(names))
            mask_vtk = self._build_mask_vtk_image_from_rtutils(mask)
            actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
            self.ren_3d.AddActor(actor_3d)
            overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
            new_structures[name] = {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
            }

        if not new_structures:
            QMessageBox.information(self, "RTStruct", "No non-empty structures found.")
            return

        self._add_structures_to_list(new_structures)
        self.render_window.Render()
        self._refresh_home_status()
        self.statusBar().showMessage(f"Loaded {len(new_structures)} structures from {path}")

    def _rtstruct_roi_colors(self, rtstruct_path):
        """Read ROIDisplayColor from RTStruct directly (rt-utils doesn't expose it)."""
        try:
            import pydicom
            ds = pydicom.dcmread(rtstruct_path)
        except Exception:
            return {}
        num_to_name = {it.ROINumber: getattr(it, "ROIName", f"ROI_{it.ROINumber}")
                       for it in getattr(ds, "StructureSetROISequence", [])}
        colors = {}
        for rc in getattr(ds, "ROIContourSequence", []):
            name = num_to_name.get(rc.ReferencedROINumber)
            raw = getattr(rc, "ROIDisplayColor", None)
            if name and raw:
                colors[name] = tuple(float(c) / 255.0 for c in raw)
        return colors

    @staticmethod
    def _auto_color(i, n):
        import colorsys
        return colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 0.95)

    def _add_structures_to_list(self, new_structures):
        self.structures.update(new_structures)
        self.struct_list.blockSignals(True)
        for name, s in new_structures.items():
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            r, g, b = (int(c * 255) for c in s["color"])
            item.setForeground(QColor(r, g, b))
            self.struct_list.addItem(item)
        self.struct_list.blockSignals(False)

    def _build_mask_vtk_image_from_rtutils(self, mask):
        """Convert rt-utils mask (rows, cols, slices) bool -> vtkImageData aligned to CT."""
        # rt-utils sorts series by Z ascending; vtkDICOMImageReader does the same.
        # VTK stores x-fastest with dims (nx, ny, nz) → numpy shape (nz, ny, nx).
        # mask[y, x, z] → vol[z, y, x] = transpose(2, 0, 1).
        vol = np.ascontiguousarray(mask.transpose(2, 0, 1).astype(np.uint8))
        return self._build_mask_vtk_image(
            vol, self.image.GetDimensions(), self.image.GetSpacing(), self.image.GetOrigin()
        )

    def _build_mask_vtk_image(self, vol_uint8, dims, spacing, origin):
        """Build a uint8 binary vtkImageData from a (nz, ny, nx) numpy array."""
        img = vtk.vtkImageData()
        img.SetDimensions(*dims)
        img.SetSpacing(*spacing)
        img.SetOrigin(*origin)
        arr = numpy_to_vtk(vol_uint8.ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        img.GetPointData().SetScalars(arr)
        return img

    def _make_mask_3d_actor(self, mask_vtk, color, opacity):
        try:
            contour = vtk.vtkFlyingEdges3D()
        except AttributeError:
            contour = vtk.vtkMarchingCubes()
        contour.SetInputData(mask_vtk)
        contour.SetValue(0, 0.5)
        contour.ComputeNormalsOn()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(contour.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(opacity)
        actor.PickableOff()
        return actor

    def _make_mask_2d_overlays(self, mask_vtk, color, opacity):
        """Per-MPR-view: vtkImageReslice sharing CT axes matrix + semi-transparent fill
        + thick contour outline (TPS style)."""
        overlays = {}
        for view_name, d in self.views.items():
            ct_reslice = d["reslice"]
            renderer = d["renderer"]

            lut = vtk.vtkLookupTable()
            lut.SetNumberOfTableValues(2)
            lut.SetTableRange(0, 1)
            lut.SetTableValue(0, 0, 0, 0, 0)
            lut.SetTableValue(1, color[0], color[1], color[2], 1)
            lut.Build()

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(mask_vtk)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToNearestNeighbor()
            reslice.SetBackgroundLevel(0)
            # Share the CT's ResliceAxes matrix so origin/DC changes propagate automatically.
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
            reslice.Update()

            # Semi-transparent fill (30% of slider opacity)
            color_map = vtk.vtkImageMapToColors()
            color_map.SetInputConnection(reslice.GetOutputPort())
            color_map.SetLookupTable(lut)
            color_map.SetOutputFormatToRGBA()

            fill_actor = vtk.vtkImageActor()
            fill_actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
            fill_actor.SetOpacity(opacity * 0.3)
            fill_actor.SetVisibility(self.struct_fill_cb.isChecked())
            fill_actor.PickableOff()
            renderer.AddActor(fill_actor)

            # Thick contour outline — vtkContourFilter on the 2D resliced mask
            contour = vtk.vtkContourFilter()
            contour.SetInputConnection(reslice.GetOutputPort())
            contour.SetValue(0, 0.5)

            contour_mapper = vtk.vtkPolyDataMapper()
            contour_mapper.SetInputConnection(contour.GetOutputPort())
            contour_mapper.ScalarVisibilityOff()

            contour_actor = vtk.vtkActor()
            contour_actor.SetMapper(contour_mapper)
            contour_actor.GetProperty().SetColor(*color)
            contour_actor.GetProperty().SetLineWidth(3)
            contour_actor.GetProperty().SetRenderLinesAsTubes(True)
            contour_actor.PickableOff()
            renderer.AddActor(contour_actor)

            overlays[view_name] = {
                "actor": fill_actor, "contour_actor": contour_actor,
                "reslice": reslice, "lut": lut,
            }
        return overlays

    def _sync_mask_overlay_spacing(self, view_name):
        """Mirror CT reslice's output spacing onto all mask overlays for this view.
        (ResliceAxes matrix is shared, so origin/DC sync automatically.)"""
        if view_name not in self.views:
            return
        sp = self.views[view_name]["reslice"].GetOutputSpacing()
        for s in self.structures.values():
            ov = s.get("overlays", {}).get(view_name)
            if ov:
                ov["reslice"].SetOutputSpacing(*sp)

    def _on_struct_item_changed(self, item):
        name = item.text()
        if name not in self.structures:
            return
        visible = item.checkState() == Qt.Checked
        s = self.structures[name]
        s["visible"] = visible
        if s.get("actor_3d"):
            s["actor_3d"].SetVisibility(visible)
        fill_on = visible and self.struct_fill_cb.isChecked()
        for ov in s.get("overlays", {}).values():
            ov["actor"].SetVisibility(fill_on)
            if ov.get("contour_actor"):
                ov["contour_actor"].SetVisibility(visible)
        self.render_window.Render()

    def _on_struct_opacity_changed(self, value):
        opacity = value / 100.0
        for s in self.structures.values():
            if s.get("actor_3d"):
                s["actor_3d"].GetProperty().SetOpacity(opacity)
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetOpacity(opacity * 0.3)
        self.render_window.Render()

    def _on_struct_fill_toggled(self, checked):
        for s in self.structures.values():
            if not s.get("visible"):
                continue
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetVisibility(checked)
        self.render_window.Render()

    def _on_load_nifti_seg(self):
        """Sidebar button: pick file then delegate to path loader."""
        self.vtk_widget.clearFocus()
        self.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open NIfTI Segmentation", "",
            "NIfTI (*.nii *.nii.gz);;All files (*)"
        )
        if path:
            self.recents.add("rtstruct", path)
            self._on_load_nifti_seg_path(path)

    def _on_load_nifti_seg_path(self, path):
        """Load a NIfTI segmentation; per-label binary mask → 2D + 3D overlays."""
        try:
            reader = vtk.vtkNIFTIImageReader()
            reader.SetFileName(path)
            reader.Update()
            seg_img = reader.GetOutput()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read NIfTI:\n{e}")
            return

        from vtkmodules.util.numpy_support import vtk_to_numpy
        dims = seg_img.GetDimensions()
        raw = vtk_to_numpy(seg_img.GetPointData().GetScalars())
        arr = raw.reshape(dims[2], dims[1], dims[0])  # (nz, ny, nx)
        labels = [int(v) for v in np.unique(arr) if v != 0]
        if not labels:
            QMessageBox.information(self, "NIfTI Seg", "No non-zero labels found.")
            return

        spacing = seg_img.GetSpacing()
        origin = seg_img.GetOrigin()
        base = os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
        opacity = self.struct_opacity_slider.value() / 100.0

        new_structures = {}
        for idx, label in enumerate(labels):
            mask_vol = (arr == label).astype(np.uint8)
            if not mask_vol.any():
                continue
            color = self._auto_color(idx, len(labels))
            mask_vtk = self._build_mask_vtk_image(mask_vol, dims, spacing, origin)
            actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
            self.ren_3d.AddActor(actor_3d)
            overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
            name = f"{base}_L{label}"
            while name in self.structures:
                name += "_"
            new_structures[name] = {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
            }

        if not new_structures:
            QMessageBox.information(self, "NIfTI Seg", "No non-empty labels found.")
            return

        self._add_structures_to_list(new_structures)
        self.render_window.Render()
        self._refresh_home_status()
        self.statusBar().showMessage(f"Loaded {len(new_structures)} label(s) from {path}")

    def _on_load_rtdose(self):
        self.vtk_widget.clearFocus()
        self.activateWindow()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTDose DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if not path:
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        self.recents.add("dose", path)
        self._on_load_rtdose_path(path)

    def _on_load_rtdose_path(self, path):
        try:
            import pydicom
            ds = pydicom.dcmread(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read file:\n{e}")
            return

        try:
            scaling = float(ds.DoseGridScaling)
            raw = ds.pixel_array.astype(np.float32) * scaling  # shape: (frames, rows, cols)

            n_frames, n_rows, n_cols = raw.shape
            self._max_dose = float(raw.max()) if raw.max() > 0 else 1.0

            # DICOM patient-coordinate origin and row/col direction cosines
            dose_origin = np.array([float(v) for v in ds.ImagePositionPatient])
            iop = [float(v) for v in ds.ImageOrientationPatient]
            row_dir = np.array(iop[0:3])   # direction of increasing column index (x-axis of dose grid)
            col_dir = np.array(iop[3:6])   # direction of increasing row index   (y-axis of dose grid)
            normal_dir = np.cross(row_dir, col_dir)  # slice-stack direction

            spacing_xy = [float(v) for v in ds.PixelSpacing]  # [row_sp, col_sp]
            col_spacing = float(spacing_xy[0])   # mm per row increment  (y in grid)
            row_spacing = float(spacing_xy[1])   # mm per col increment  (x in grid)

            offsets = [float(v) for v in ds.GridFrameOffsetVector]
            spacing_z = (offsets[-1] - offsets[0]) / max(len(offsets) - 1, 1)

            # VTK vtkImageData stores scalars in x-fastest order.
            # We need array indexed as [col, row, frame] ravelled in Fortran (column-major) order,
            # which is equivalent to transposing to (cols, rows, frames) and ravelling C-order.
            arr = np.ascontiguousarray(np.transpose(raw, (2, 1, 0)))  # (cols, rows, frames)

            dose_vtk = vtk.vtkImageData()
            dose_vtk.SetDimensions(n_cols, n_rows, n_frames)
            dose_vtk.SetSpacing(row_spacing, col_spacing, abs(spacing_z))
            dose_vtk.SetOrigin(*dose_origin)
            vtk_arr = numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
            dose_vtk.GetPointData().SetScalars(vtk_arr)
            self.dose_image = dose_vtk

            # Store dose orientation for building aligned reslice matrices
            self._dose_iop = (row_dir, col_dir, normal_dir, dose_origin, spacing_z)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse RTDose:\n{e}")
            return

        # Build dose overlay reslices aligned to each MPR view
        self._setup_dose_overlays()
        self.dose_overlay_cb.setChecked(True)
        self.render_window.Render()
        self._refresh_home_status()
        self.statusBar().showMessage(f"RTDose loaded: max {self._max_dose:.3f} Gy — {path}")

    def _make_dose_lut(self):
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetRange(0, self._max_dose)
        # Transparent at zero, cool-to-hot above
        lut.SetTableValue(0, 0, 0, 0, 0)
        colors = [
            (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.0, 0.5, 1.0),
            (0.0, 1.0, 1.0), (0.5, 1.0, 0.5), (1.0, 1.0, 0.0),
            (1.0, 0.5, 0.0), (1.0, 0.0, 0.0),
        ]
        n = 255
        for i in range(1, 256):
            t = (i - 1) / (n - 1)
            seg = t * (len(colors) - 1)
            lo = int(seg)
            hi = min(lo + 1, len(colors) - 1)
            f = seg - lo
            r = colors[lo][0] * (1 - f) + colors[hi][0] * f
            g = colors[lo][1] * (1 - f) + colors[hi][1] * f
            b = colors[lo][2] * (1 - f) + colors[hi][2] * f
            lut.SetTableValue(i, r, g, b, 0.8)
        lut.Build()
        return lut

    def _make_dose_reslice_matrix(self, view_name):
        """Build a vtkMatrix4x4 that cuts the dose volume at the current CT slice plane.

        vtkImageReslice interprets the matrix columns as the output x-axis, y-axis,
        z-axis (slice normal) in the *input* data's coordinate system.  Because
        vtkImageData doesn't store an orientation matrix, the dose vtkImageData's
        "index space" must be mapped back to patient (LPS) space manually.

        The dose IOP tells us how dose indices map to patient coords:
          patient_pt = dose_origin + i * col_sp * row_dir + j * row_sp * col_dir + k * dz * normal_dir

        vtkImageReslice works in voxel index space for its input, but its reslice
        matrix is expressed in *data coordinates* (i.e. physical mm if we set origin
        + spacing correctly on the vtkImageData).  Since we set SetOrigin to
        dose_origin and SetSpacing correctly, the reslice matrix columns should be
        the slice plane axes expressed in patient-mm space — exactly the CT
        direction cosines converted to patient/LPS space.
        """
        d = self.views[view_name]
        ct_reslice = d["reslice"]
        origin = ct_reslice.GetResliceAxesOrigin()

        # d["dc"] is the direction cosines in VTK *image-index* space.
        # We need patient-space direction cosines to properly index into the dose grid.
        # Convert via the orientation vectors (F=image-X→patient, G=image-Y→patient, N=image-Z→patient).
        dc = d["dc"]
        F, G, N = self.F, self.G, self.N

        def to_patient(v_img):
            return [
                v_img[0] * F[0] + v_img[1] * G[0] + v_img[2] * N[0],
                v_img[0] * F[1] + v_img[1] * G[1] + v_img[2] * N[1],
                v_img[0] * F[2] + v_img[1] * G[2] + v_img[2] * N[2],
            ]

        r_pat = to_patient(dc[0:3])   # x-axis of output slice in patient space
        u_pat = to_patient(dc[3:6])   # y-axis of output slice in patient space
        n_pat = to_patient(dc[6:9])   # normal of output slice in patient space

        # If the dose has non-trivial IOP, we need to map patient coords into dose
        # voxel index space for vtkImageReslice.  Since vtkImageData stores the dose
        # with SetOrigin(dose_origin) and SetSpacing(col_sp, row_sp, dz), but with
        # no orientation matrix, the reslice treats axes as aligned with patient XYZ.
        # So we must express the slice axes in terms of the dose data axes.
        if hasattr(self, "_dose_iop"):
            row_dir, col_dir, nrm_dir, dose_origin, _ = self._dose_iop
            # Build dose→patient matrix (columns are the dose axes in patient space)
            M_dose = np.column_stack((row_dir, col_dir, nrm_dir))
            try:
                M_dose_inv = np.linalg.inv(M_dose)
            except np.linalg.LinAlgError:
                M_dose_inv = M_dose.T
            r_dose = M_dose_inv @ np.array(r_pat)
            u_dose = M_dose_inv @ np.array(u_pat)
            n_dose = M_dose_inv @ np.array(n_pat)
            # Express origin in the dose data's axis-aligned coord system
            origin_local = M_dose_inv @ (np.array(origin) - dose_origin) + dose_origin
        else:
            r_dose, u_dose, n_dose = r_pat, u_pat, n_pat
            origin_local = origin

        mat = vtk.vtkMatrix4x4()
        for i, v in enumerate(r_dose):
            mat.SetElement(i, 0, v)
        for i, v in enumerate(u_dose):
            mat.SetElement(i, 1, v)
        for i, v in enumerate(n_dose):
            mat.SetElement(i, 2, v)
        mat.SetElement(0, 3, origin_local[0])
        mat.SetElement(1, 3, origin_local[1])
        mat.SetElement(2, 3, origin_local[2])
        mat.SetElement(3, 3, 1.0)
        return mat

    def _setup_dose_overlays(self):
        """Create dose reslice + actor for each MPR view."""
        if not self.dose_image or not self.views:
            return
        lut = self._make_dose_lut()
        opacity = self.dose_opacity_slider.value() / 100.0
        show = self.dose_overlay_cb.isChecked()

        ren_map = {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                   "Sagittal": self.ren_sagittal}
        for view_name, d in self.views.items():
            old = self.dose_actors.get(view_name)
            if old:
                ren_map[view_name].RemoveActor(old)

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(self.dose_image)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToLinear()
            reslice.SetBackgroundLevel(0)
            reslice.SetResliceAxes(self._make_dose_reslice_matrix(view_name))
            # Use CT output extent/spacing so the dose actor occupies the same pixels as the CT
            ct_reslice = d["reslice"]
            reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
            reslice.Update()

            color_map = vtk.vtkImageMapToColors()
            color_map.SetInputConnection(reslice.GetOutputPort())
            color_map.SetLookupTable(lut)
            color_map.SetOutputFormatToRGBA()

            actor = vtk.vtkImageActor()
            actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
            actor.SetOpacity(opacity)
            actor.PickableOff()
            actor.SetVisibility(show)
            ren_map[view_name].AddActor(actor)

            self.dose_reslices[view_name] = reslice
            self.dose_actors[view_name] = actor

        self._setup_isodose_actors()

    def _setup_isodose_actors(self):
        """Create per-level isodose contour actors for each MPR view."""
        if not self.dose_image or not self.views:
            return
        ren_map = {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                   "Sagittal": self.ren_sagittal}
        show = self.isodose_cb.isChecked()

        for view_name in ("Axial", "Coronal", "Sagittal"):
            # Remove old
            for a in self.isodose_actors.get(view_name, []):
                ren_map[view_name].RemoveActor(a)
            self.isodose_actors[view_name] = []

            for fraction, color in self._ISODOSE_LEVELS:
                level_gy = fraction * self._max_dose
                actor = vtk.vtkActor()
                actor.GetProperty().SetColor(*color)
                actor.GetProperty().SetLineWidth(2)
                actor.PickableOff()
                actor.SetVisibility(show)
                ren_map[view_name].AddActor(actor)
                # Store level on actor for update
                actor._isodose_level = level_gy
                self.isodose_actors[view_name].append(actor)

    def _update_dose_overlay(self, view_name):
        """Sync dose reslice plane to current CT slice."""
        if view_name not in self.dose_reslices or view_name not in self.views:
            return
        reslice = self.dose_reslices[view_name]
        reslice.SetResliceAxes(self._make_dose_reslice_matrix(view_name))
        reslice.Update()

    def _update_isodose_overlay(self, view_name):
        """Recompute isodose contours for the current slice."""
        if view_name not in self.dose_reslices:
            return
        if not self.isodose_cb.isChecked():
            return
        dose_reslice = self.dose_reslices[view_name]
        ren_map = {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                   "Sagittal": self.ren_sagittal}

        for actor in self.isodose_actors.get(view_name, []):
            level_gy = actor._isodose_level
            contour = vtk.vtkContourFilter()
            contour.SetInputConnection(dose_reslice.GetOutputPort())
            contour.SetValue(0, level_gy)
            contour.Update()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(contour.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor.SetMapper(mapper)

    def _update_rt_overlays(self, view_name):
        # Structure mask reslices share the CT reslice's axes matrix,
        # so origin/DC changes propagate automatically — nothing to do here.
        self._update_dose_overlay(view_name)
        self._update_isodose_overlay(view_name)

    def _on_dose_overlay_toggled(self, checked):
        for actor in self.dose_actors.values():
            actor.SetVisibility(checked)
        self.render_window.Render()

    def _on_dose_opacity_changed(self, value):
        opacity = value / 100.0
        for actor in self.dose_actors.values():
            actor.SetOpacity(opacity)
        self.render_window.Render()

    def _on_isodose_toggled(self, checked):
        for actors in self.isodose_actors.values():
            for a in actors:
                a.SetVisibility(checked)
        self.render_window.Render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.render_window.Render()

    def closeEvent(self, event):
        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        self.vtk_widget.Finalize()
        event.accept()


# ---------------------------------------------------------------------------


def _activate_macos_app():
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        NSApp = objc.objc_msgSend(
            objc.objc_getClass(b"NSApplication"),
            objc.sel_registerName(b"sharedApplication"),
        )
        objc.objc_msgSend(
            NSApp, objc.sel_registerName(b"activateIgnoringOtherApps:"), True
        )
    except Exception:
        pass


def main():
    # Check for --vtk flag before Qt touches sys.argv
    if "--vtk" in sys.argv:
        sys.argv.remove("--vtk")
        if len(sys.argv) < 2:
            print("Usage: python gui_pyside.py <path> --vtk")
            sys.exit(1)
        from archive.vtk_ct_view import CTViewer

        CTViewer(sys.argv[1]).run()
        return

    global _PREVIOUS_QT_MESSAGE_HANDLER
    _PREVIOUS_QT_MESSAGE_HANDLER = qInstallMessageHandler(_qt_message_filter)

    app = QApplication(sys.argv)
    app.setApplicationName("FLASH TPS")

    if sys.platform == "darwin":
        _activate_macos_app()

    window = CTViewerWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    window.vtk_widget.Initialize()
    window.render_window.Render()

    if len(sys.argv) > 1:
        QTimer.singleShot(100, lambda: window._load_path(sys.argv[1]))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
