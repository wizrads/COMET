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

    def set_aperture_file(self, path, cax_offset_cm=None):
        """Public entry point: register a .ap path, persist it, inject into TOPAS.

        ``cax_offset_cm`` (optional): (TransX, TransY) in cm to write into the
        slit's TOPAS block. ``None`` keeps the existing values (typically 0).
        """
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        self._save_cfg()
        self._update_labels()
        self._apply_aperture(path, cax_offset_cm=cax_offset_cm)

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

    def _apply_aperture(self, aperture_path, cax_offset_cm=None):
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
            self._inject_aperture(aperture_path, cax_offset_cm=cax_offset_cm)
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

    def _inject_aperture(self, aperture_path, cax_offset_cm=None):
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
        if cax_offset_cm is not None:
            dx, dy = cax_offset_cm
            existing["d:Ge/Slit/TransX"] = f"d:Ge/Slit/TransX   = {dx:.4f} cm"
            existing["d:Ge/Slit/TransY"] = f"d:Ge/Slit/TransY   = {dy:.4f} cm"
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
        dicom_path = getattr(self.app.ct_panel, "dicom_series_path", None)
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
