"""Monte Carlo panel — TOPAS simulation control + console output.

Ported from to_refactor/monte_carlo_panel.py (originally wxPython).
Reads the current DICOM directory from ``self.app.ct_panel.dicom_series_path``.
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

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from panels.base import BasePanel


def _set_topas(content, key, rhs):
    """Replace the right-hand side of ``key = …`` in a TOPAS .params text.

    Matches the assignment regardless of leading-whitespace or alignment
    spaces around ``=``. Appends a fresh line if the key isn't present.
    """
    pattern = re.compile(
        r"^([ \t]*" + re.escape(key) + r")[ \t]*=[ \t]*[^\n]*$",
        re.MULTILINE,
    )
    if pattern.search(content):
        return pattern.sub(lambda m: f"{m.group(1)} = {rhs}", content, count=1)
    return content.rstrip() + f"\n{key} = {rhs}\n"


class MonteCarloPanel(BasePanel):
    """Run TOPAS simulations and stream stdout to a console widget."""

    title = "MC"

    _console_sig = Signal(str)
    _sim_done_sig = Signal(int)  # process exit code

    _CFG_PATH = Path.home() / ".ct_viewer" / "mc_config.json"

    def __init__(self, app):
        # Init state before _build() runs
        self._cfg = {"topas_path": "", "parameter_file": "", "aperture_file": ""}
        self._load_cfg()
        self.topas_path = self._cfg.get("topas_path", "")
        self.parameter_file = self._cfg.get("parameter_file", "")
        self.aperture_file = self._cfg.get("aperture_file", "")
        self.aperture_radius_cm = None
        self.topas_process = None
        super().__init__(app)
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

    def _build(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ---- Console (left, stretchy) ----
        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        f = self.console_output.font()
        f.setFamily("Menlo")
        f.setPointSize(9)
        self.console_output.setFont(f)

        # ---- Sidebar ----
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(8, 8, 8, 8)

        sb.addWidget(QLabel("TOPAS"))
        self._btn_topas = QPushButton("Select Executable…")
        self._btn_topas.clicked.connect(self._on_select_topas)
        sb.addWidget(self._btn_topas)
        self._lbl_topas = QLabel("None selected")
        self._lbl_topas.setWordWrap(True)
        sb.addWidget(self._lbl_topas)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("Parameter File"))
        self._btn_param = QPushButton("Select…")
        self._btn_param.clicked.connect(self._on_select_param)
        sb.addWidget(self._btn_param)
        self._lbl_param = QLabel("None selected")
        self._lbl_param.setWordWrap(True)
        sb.addWidget(self._lbl_param)
        self._btn_edit_param = QPushButton("Edit Parameter File")
        self._btn_edit_param.setEnabled(False)
        self._btn_edit_param.clicked.connect(self._on_edit_param)
        sb.addWidget(self._btn_edit_param)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("Aperture"))
        self._btn_load_ec = QPushButton("Load .ap…")
        self._btn_load_ec.clicked.connect(self._on_load_ec)
        sb.addWidget(self._btn_load_ec)
        self._lbl_aperture = QLabel("No aperture loaded")
        self._lbl_aperture.setWordWrap(True)
        sb.addWidget(self._lbl_aperture)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("Simulation"))
        self._btn_run = QPushButton("Run TOPAS")
        self._btn_run.clicked.connect(self._on_run_mc)
        sb.addWidget(self._btn_run)
        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop_mc)
        sb.addWidget(self._btn_stop)

        sb.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(300)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(self.console_output, 1)
        main_layout.addWidget(scroll)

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
            self.set_aperture_file(path)

    def set_aperture_file(self, path, dicom_shift_cm=None):
        """Public entry point: register a .ap path, persist it, inject into TOPAS.

        ``dicom_shift_cm`` (optional): (TransX, TransY) in cm written into
        ``d:Ge/Patient/TransX`` and ``d:Ge/Patient/TransY`` so the DICOM
        slides to align the ROI centroid with the (centred) aperture's CAX.
        ``None`` keeps the existing values. The shift only affects where
        the patient sits in TOPAS world for the simulation; DoseOnCTGrid
        scores on the patient's voxel grid in the patient's own frame, so
        the output RTDOSE's IPP/IOP match the source CT and overlay
        directly with no compensation needed.
        """
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        self._save_cfg()
        self._update_labels()
        self._apply_aperture(path, dicom_shift_cm=dicom_shift_cm)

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

    def _apply_aperture(self, aperture_path, dicom_shift_cm=None):
        if not os.path.exists(aperture_path):
            QMessageBox.warning(self, "Invalid Aperture", "Aperture file not found.")
            return
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            QMessageBox.information(self, "Parameter File Required",
                                    "Select a TOPAS parameter file before loading an aperture.")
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
            names = self._inject_aperture(aperture_path, dicom_shift_cm=dicom_shift_cm)
        except RuntimeError as exc:
            QMessageBox.critical(self, "Insertion Failed", str(exc))
            return
        except OSError as exc:
            QMessageBox.critical(self, "File Error", f"Could not update parameter file:\n{exc}")
            return
        msg = (f"Aperture '{Path(aperture_path).name}' applied to "
               f"{len(names)} TsAperture component(s): {', '.join(names)}.")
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

    def _inject_aperture(self, aperture_path, dicom_shift_cm=None):
        """Update every TsAperture component in the .params to reference
        ``aperture_path``. Returns the list of component names touched.

        TOPAS docs: TsAperture takes ``InputFile`` (path) +
        ``FileFormat = "XYCoordinates"`` (first line = N, then N lines of
        ``x,y`` in millimeters).

        ``dicom_shift_cm`` (optional): (TransX, TransY) in cm written into
        ``d:Ge/Patient/TransX`` and ``d:Ge/Patient/TransY`` so the DICOM
        volume slides in the BEV plane to align the ROI centroid with the
        aperture's CAX. The aperture geometry stays fixed at the origin.
        """
        with open(self.parameter_file, encoding="utf-8") as f:
            content = f.read()
        names = re.findall(r's:Ge/(\w+)/Type\s*=\s*"TsAperture"', content)
        if not names:
            raise RuntimeError(
                "No TsAperture components found in parameter file. "
                "The beam model must define at least one s:Ge/<Name>/Type = \"TsAperture\"."
            )
        rel = self._relative_to_param(aperture_path)
        for name in names:
            content = _set_topas(content, f's:Ge/{name}/InputFile', f'"{rel}"')
            content = _set_topas(content, f's:Ge/{name}/FileFormat', '"XYCoordinates"')
        if dicom_shift_cm is not None:
            dx, dy = dicom_shift_cm
            content = _set_topas(content, 'd:Ge/Patient/TransX', f'{dx:.4f} cm')
            content = _set_topas(content, 'd:Ge/Patient/TransY', f'{dy:.4f} cm')
            self._console_sig.emit(
                f"  [DICOM shift] Patient/TransX = {dx:.4f} cm, "
                f"Patient/TransY = {dy:.4f} cm "
                f"(written to {os.path.basename(self.parameter_file)})\n"
            )
        backup = self.parameter_file + ".bak"
        if not os.path.exists(backup):
            shutil.copyfile(self.parameter_file, backup)
        with open(self.parameter_file, "w", encoding="utf-8") as f:
            f.write(content)
        return names

    def _relative_to_param(self, path):
        param_dir = os.path.dirname(self.parameter_file) or os.getcwd()
        try:
            rel = os.path.relpath(os.path.abspath(path), param_dir)
        except ValueError:
            return os.path.abspath(path).replace("\\", "/")
        return rel.replace("\\", "/")

    # ── DICOM directory update ────────────────────────────────────────────

    def _update_dicom_directory(self):
        """Export the orientation-corrected CT as DICOM and point TOPAS at it.

        The aperture was designed from the CT viewer's current orientation
        (F/G/N). We save that orientation to a DICOM series so TOPAS loads
        the same geometry the collimator used, then zero out the patient
        rotation parameters (orientation is now baked into the DICOM files).
        """
        ct = self.app.ct_panel
        if not getattr(ct, "image", None):
            QMessageBox.warning(self, "CT Required",
                                "Load a CT series in the CT Viewer first.")
            return False
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            return False

        import numpy as np
        is_identity = (
            np.allclose(ct.F, [1, 0, 0]) and
            np.allclose(ct.G, [0, 1, 0]) and
            np.allclose(ct.N, [0, 0, 1])
        )

        if is_identity:
            dicom_path = getattr(ct, "dicom_series_path", None)
            if not dicom_path or not os.path.isdir(dicom_path):
                QMessageBox.warning(self, "CT Required",
                                    "No DICOM series path found. Load a DICOM CT first.")
                return False
            dicom_dir = dicom_path
            clear_rot = False
            self._console_sig.emit("Orientation unchanged — using original DICOM.\n\n")
        else:
            param_dir = os.path.dirname(self.parameter_file) or os.getcwd()
            dicom_dir = os.path.join(param_dir, "dicom_export")
            try:
                self._console_sig.emit(
                    f"Exporting orientation-corrected DICOM to {dicom_dir}/ ...\n"
                )
                from utils import save_dicom
                save_dicom(ct.image, ct.F, ct.G, ct.N, dicom_dir,
                           getattr(ct, "reader", None))
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed",
                                     f"Could not write reoriented DICOM:\n{exc}")
                return False
            clear_rot = True

        try:
            rel = self._relative_to_param(dicom_dir)
            with open(self.parameter_file, encoding="utf-8") as f:
                content = f.read()
            content = _set_topas(content, "s:Ge/Patient/DicomDirectory", f'"{rel}"')
            if clear_rot:
                # Orientation baked into exported DICOM — no additional rotation needed.
                for ax in ("X", "Y", "Z"):
                    content = _set_topas(content, f"d:Ge/Patient/Rot{ax}", "0. deg")
            with open(self.parameter_file, "w", encoding="utf-8") as f:
                f.write(content)
            self._console_sig.emit(f"Updated DICOM directory: {rel}\n\n")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to update parameter file:\n{exc}")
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
