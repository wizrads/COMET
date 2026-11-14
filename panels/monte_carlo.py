"""Monte Carlo panel — TOPAS simulation configuration, execution, and console output.

Composes run-ready and Qt-preview TOPAS parameter files next to the user's
loaded template without modifying the template itself, streams TOPAS stdout
live to a monospace console, and feeds simulated DICOM dose back into the CT
and DVH tabs on completion.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from panels.base import BasePanel, NoScrollDoubleSpinBox


def _set_topas(content: str, key: str, rhs: str) -> str:
    """Replace ``key = ...`` in TOPAS parameter text, or append if absent."""
    pattern = re.compile(
        r"^([ \t]*" + re.escape(key) + r")[ \t]*=[ \t]*[^\n]*$",
        re.MULTILINE,
    )
    if pattern.search(content):
        return pattern.sub(lambda m: f"{m.group(1)} = {rhs}", content, count=1)
    return content.rstrip() + f"\n{key} = {rhs}\n"


def _muted(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setObjectName("mutedLabel")
    return lbl


class MonteCarloPanel(BasePanel):
    """Run TOPAS simulations and stream stdout to a console widget."""

    title = "Monte Carlo"

    _console_sig = Signal(str)
    _sim_done_sig = Signal(int)

    _CFG_PATH = Path.home() / ".ct_viewer" / "mc_config.json"
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    _DEFAULT_TEMPLATE = (
        _PROJECT_ROOT / "data" / "topas_templates" / "phsp_template_default.txt"
    )

    def __init__(self, app):
        self._cfg = {
            "topas_path": "",
            "parameter_file": "",
            "aperture_file": "",
            "phsp_file": "",
            "template_file": "",
            "aperture_dir": "",
            "apply_position": False,
            "num_histories": 1_000_000,
            "beam_source_mode": "param",
            "trans_x": 0.0,
            "trans_y": 0.0,
            "trans_z": 0.0,
        }
        self._load_cfg()

        self.topas_path = self._cfg.get("topas_path", "")
        self.parameter_file = self._cfg.get("parameter_file", "")
        self.aperture_file = self._cfg.get("aperture_file", "")
        self.aperture_sent = False
        self.aperture_radius_cm = None
        self.topas_process = None
        self.preview_process = None

        self.beam_source_mode = self._cfg.get("beam_source_mode", "param") or "param"
        self.phsp_file = self._cfg.get("phsp_file", "")
        self.template_file = self._cfg.get("template_file", "")
        if not self.template_file and self._DEFAULT_TEMPLATE.exists():
            self.template_file = str(self._DEFAULT_TEMPLATE)
            self._cfg["template_file"] = self.template_file

        self.num_histories = int(
            self._cfg.get("num_histories", 1_000_000) or 1_000_000
        )
        self._trans_x = float(self._cfg.get("trans_x", 0.0))
        self._trans_y = float(self._cfg.get("trans_y", 0.0))
        self._phsp_temp_run_file = None
        self._qt_preview_file = None
        self._ap_library = []

        super().__init__(app)
        self._console_sig.connect(self._append_console)
        self._sim_done_sig.connect(self._on_sim_finished)
        self._update_labels()

    # ── Config ───────────────────────────────────────────────────────────

    def _load_cfg(self):
        try:
            data = json.loads(self._CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._cfg.update(data)
        except Exception:
            pass

    def _save_cfg(self):
        try:
            self._CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._CFG_PATH.write_text(
                json.dumps(self._cfg, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    # ── UI ───────────────────────────────────────────────────────────────

    _HISTORIES_PRESETS = (
        ("Default (1e6)", 1_000_000),
        ("Quick (100)", 100),
        ("Fast (1e5)", 100_000),
        ("Fine (1e7)", 10_000_000),
    )

    def _build(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setMaximumBlockCount(5000)
        self.console_output.setPlaceholderText("TOPAS console output will appear here.")
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(11)
        self.console_output.setFont(mono)

        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)

        exe_row = QHBoxLayout()
        exe_row.addWidget(QLabel("TOPAS Executable"))
        exe_row.addStretch()
        self._btn_topas = QPushButton("Select…")
        self._btn_topas.setMaximumWidth(90)
        self._btn_topas.clicked.connect(self._on_select_topas)
        exe_row.addWidget(self._btn_topas)
        sb.addLayout(exe_row)
        self._lbl_topas = _muted("Not configured")
        sb.addWidget(self._lbl_topas)

        # Beam source / TOPAS template
        _, s1 = self._collapsible_section("Beam Source", sb, expanded=True)
        s1.addWidget(
            _muted("Templates are read-only; each run writes a new file next to the source.")
        )

        self._rb_phsp_mode = QRadioButton("Template + Phase Space")
        self._rb_param_mode = QRadioButton("Parameter File")
        self._beam_source_group = QButtonGroup(self)
        self._beam_source_group.addButton(self._rb_param_mode, 0)
        self._beam_source_group.addButton(self._rb_phsp_mode, 1)
        self._beam_source_group.setExclusive(True)
        s1.addWidget(self._rb_phsp_mode)
        s1.addWidget(self._rb_param_mode)
        self._rb_param_mode.toggled.connect(self._on_beam_source_changed)

        self._phsp_template_widget = QWidget()
        tpl = QVBoxLayout(self._phsp_template_widget)
        tpl.setContentsMargins(0, 0, 0, 0)
        tpl.setSpacing(4)
        self._btn_template = QPushButton("Load Template…")
        self._btn_template.clicked.connect(self._on_select_template)
        tpl.addWidget(self._btn_template)
        self._lbl_template = _muted("None selected")
        tpl.addWidget(self._lbl_template)
        s1.addWidget(self._phsp_template_widget)

        self._param_mode_widget = QWidget()
        pml = QVBoxLayout(self._param_mode_widget)
        pml.setContentsMargins(0, 0, 0, 0)
        pml.setSpacing(4)
        self._btn_param = QPushButton("Load Parameter File…")
        self._btn_param.clicked.connect(self._on_select_param)
        pml.addWidget(self._btn_param)
        self._lbl_param = _muted("None selected")
        pml.addWidget(self._lbl_param)
        s1.addWidget(self._param_mode_widget)

        self._btn_edit_param = QPushButton("Open in Editor")
        self._btn_edit_param.setToolTip(
            "Open the loaded file in your system editor. FLASH TPS never modifies it."
        )
        self._btn_edit_param.setEnabled(False)
        self._btn_edit_param.clicked.connect(self._on_edit_param)
        s1.addWidget(self._btn_edit_param)

        # Phase space
        self._phsp_section_body, s2 = self._collapsible_section(
            "Phase Space", sb, expanded=True
        )
        self._btn_phsp = QPushButton("Load Phase Space…")
        self._btn_phsp.setToolTip("Select a TOPAS phase space source file (.phsp).")
        self._btn_phsp.clicked.connect(self._on_select_phsp)
        s2.addWidget(self._btn_phsp)
        self._lbl_phsp = _muted("None selected")
        s2.addWidget(self._lbl_phsp)

        hist_form = QFormLayout()
        hist_form.setContentsMargins(0, 2, 0, 0)
        hist_form.setSpacing(4)
        self._cb_histories = QComboBox()
        for label, _val in self._HISTORIES_PRESETS:
            self._cb_histories.addItem(label)
        self._cb_histories.addItem("Custom…")
        self._cb_histories.setToolTip(
            "Number of phase-space histories injected into the generated run file."
        )
        hist_form.addRow("Histories:", self._cb_histories)
        s2.addLayout(hist_form)
        self._lbl_histories = _muted("")
        s2.addWidget(self._lbl_histories)
        self._sync_histories_ui()
        self._cb_histories.currentIndexChanged.connect(self._on_histories_changed)

        # Aperture
        _, s3 = self._collapsible_section("Aperture", sb, expanded=True)
        lib_row = QHBoxLayout()
        lib_row.addWidget(QLabel("Library:"))
        lib_row.addStretch()
        self._btn_ap_dir = QPushButton("Folder…")
        self._btn_ap_dir.setMaximumWidth(90)
        self._btn_ap_dir.setToolTip("Choose folder scanned for .ap aperture files.")
        self._btn_ap_dir.clicked.connect(self._on_choose_aperture_dir)
        lib_row.addWidget(self._btn_ap_dir)
        s3.addLayout(lib_row)

        self._cb_premade = QComboBox()
        self._cb_premade.setToolTip("Aperture files (*.ap) found in the library folder.")
        self._cb_premade.currentIndexChanged.connect(self._on_premade_changed)
        s3.addWidget(self._cb_premade)

        self._btn_load_ec = QPushButton("Load Aperture…")
        self._btn_load_ec.setToolTip("Load a TOPAS aperture file (.ap).")
        self._btn_load_ec.clicked.connect(self._on_load_ec)
        s3.addWidget(self._btn_load_ec)

        self._lbl_aperture = _muted("No aperture loaded")
        s3.addWidget(self._lbl_aperture)
        self._lbl_ap_dir = _muted("")
        s3.addWidget(self._lbl_ap_dir)

        # Patient alignment
        _, s4 = self._collapsible_section("Patient Alignment", sb)
        self._apply_pos_cb = QCheckBox("Override patient position")
        self._apply_pos_cb.setChecked(bool(self._cfg.get("apply_position", False)))
        self._apply_pos_cb.setToolTip(
            "Off: keep Ge/Patient/Trans* from the template.\n"
            "On: substitute TransX and TransY into the generated run file."
        )
        self._apply_pos_cb.toggled.connect(self._on_apply_position_toggled)
        s4.addWidget(self._apply_pos_cb)

        self._pos_form_widget = QWidget()
        pos_form = QFormLayout(self._pos_form_widget)
        pos_form.setContentsMargins(0, 0, 0, 0)
        pos_form.setSpacing(4)

        def _trans_spin(init_val: float):
            sp = NoScrollDoubleSpinBox()
            sp.setRange(-50.0, 50.0)
            sp.setDecimals(3)
            sp.setSingleStep(0.05)
            sp.setValue(init_val)
            sp.setMaximumWidth(130)
            return sp

        self._trans_x_spin = _trans_spin(self._trans_x)
        self._trans_y_spin = _trans_spin(self._trans_y)
        pos_form.addRow("TransX (cm):", self._trans_x_spin)
        pos_form.addRow("TransY (cm):", self._trans_y_spin)
        self._trans_x_spin.valueChanged.connect(self._on_trans_changed)
        self._trans_y_spin.valueChanged.connect(self._on_trans_changed)
        s4.addWidget(self._pos_form_widget)

        self._lbl_pos_state = _muted("")
        s4.addWidget(self._lbl_pos_state)

        # Geometry preview
        _, s5 = self._collapsible_section("Geometry Preview", sb, expanded=True)
        self._btn_preview = QPushButton("Preview Geometry (Qt)")
        self._btn_preview.setToolTip(
            "Launch TOPAS Qt OpenGL viewer (20 histories) to inspect beam and aperture."
        )
        self._btn_preview.clicked.connect(self._on_preview_geometry)
        s5.addWidget(self._btn_preview)

        # Simulation
        _, s6 = self._collapsible_section("Simulation", sb, expanded=True)
        self._btn_run = QPushButton("Run Simulation")
        self._btn_run.setObjectName("primaryButton")
        self._btn_run.clicked.connect(self._on_run_mc)
        s6.addWidget(self._btn_run)

        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop_mc)
        s6.addWidget(self._btn_stop)

        self._lbl_run_state = _muted("")
        s6.addWidget(self._lbl_run_state)

        sb.addStretch()

        if self.beam_source_mode == "phsp":
            self._rb_phsp_mode.setChecked(True)
        else:
            self._rb_param_mode.setChecked(True)
        self._apply_beam_source_visibility()
        self._refresh_aperture_library()
        self._on_apply_position_toggled(self._apply_pos_cb.isChecked())

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(self._make_sidebar_splitter(self.console_output, scroll))

    def on_theme_changed(self):
        """Refresh console viewport after a light/dark theme toggle."""
        self.console_output.viewport().update()

    @staticmethod
    def _file_caption(path: str, prefix: str = "Current", empty: str = "None selected") -> str:
        return f"{prefix}: {Path(path).name}" if path and os.path.exists(path) else empty

    def _update_labels(self):
        self._lbl_topas.setText(self._file_caption(self.topas_path))
        self._lbl_param.setText(self._file_caption(self.parameter_file))
        self._lbl_phsp.setText(self._file_caption(self.phsp_file))
        self._lbl_template.setText(self._file_caption(self.template_file))
        self._lbl_aperture.setText(
            self._file_caption(self.aperture_file, "Aperture", "No aperture loaded")
        )
        active = self._active_param_path()
        self._btn_edit_param.setEnabled(bool(active and os.path.exists(active)))

    # ── File selection slots ─────────────────────────────────────────────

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
            self,
            "Select TOPAS Parameter File",
            start,
            "TOPAS files (*.txt);;All files (*)",
        )
        if path:
            self.parameter_file = path
            self._cfg["parameter_file"] = path
            self._save_cfg()
            self._update_labels()
            self._refresh_run_state()
            QMessageBox.information(
                self, "Parameter File Selected", f"Selected: {Path(path).name}"
            )

    def _on_edit_param(self):
        target = self._active_param_path()
        if not target or not os.path.exists(target):
            QMessageBox.warning(
                self, "File Missing", "The loaded file could not be found. Please re-select."
            )
            self._update_labels()
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", target])
            elif os.name == "nt":
                os.startfile(target)
            else:
                subprocess.Popen(["xdg-open", target])
        except OSError as err:
            QMessageBox.critical(self, "Open Failed", f"Could not open file:\n{err}")

    def _on_load_ec(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select TOPAS Aperture",
            "",
            "TOPAS aperture files (*.ap);;Text files (*.txt);;All files (*)",
        )
        if path:
            self.set_aperture_file(path)

    # ── Aperture library ─────────────────────────────────────────────────

    def _aperture_library_dir(self) -> str:
        candidates = (
            self._cfg.get("aperture_dir") or "",
            str(self._PROJECT_ROOT / "data" / "apertures_templates"),
            str(self._PROJECT_ROOT),
        )
        for c in candidates:
            if c and os.path.isdir(c):
                return c
        return str(self._PROJECT_ROOT)

    def _refresh_aperture_library(self):
        if not hasattr(self, "_cb_premade"):
            return
        folder = self._aperture_library_dir()
        try:
            files = sorted(
                (f for f in os.listdir(folder) if f.lower().endswith(".ap")),
                key=str.lower,
            )
        except OSError:
            files = []

        self._ap_library = [os.path.join(folder, f) for f in files]
        self._cb_premade.blockSignals(True)
        self._cb_premade.clear()
        if files:
            self._cb_premade.addItem(f"({len(files)} aperture{'s' if len(files) != 1 else ''} available)")
            for f in files:
                self._cb_premade.addItem(Path(f).stem.replace("_", " "))
        else:
            self._cb_premade.addItem("(No apertures in folder)")
        self._cb_premade.setEnabled(bool(files))
        self._cb_premade.setCurrentIndex(0)
        self._cb_premade.blockSignals(False)
        self._lbl_ap_dir.setText(f"Library: {folder}")

    def _on_choose_aperture_dir(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Aperture library folder", self._aperture_library_dir()
        )
        if not folder:
            return
        self._cfg["aperture_dir"] = folder
        self._save_cfg()
        self._refresh_aperture_library()
        if not self._ap_library:
            QMessageBox.information(
                self,
                "No Apertures",
                f"No .ap files found in:\n{folder}\n\n"
                "Export one from the Collimator tab or choose another folder.",
            )

    def _on_premade_changed(self, idx: int):
        if idx <= 0 or idx > len(self._ap_library):
            return
        path = self._ap_library[idx - 1]
        if not os.path.exists(path):
            QMessageBox.warning(
                self,
                "Aperture Missing",
                f"File no longer exists:\n{path}",
            )
            self._refresh_aperture_library()
            return
        self.set_aperture_file(path)

    # ── Beam-source mode & position state ────────────────────────────────

    def _apply_beam_source_visibility(self):
        is_phsp = self.beam_source_mode == "phsp"
        self._param_mode_widget.setVisible(not is_phsp)
        self._phsp_template_widget.setVisible(is_phsp)
        body = self._phsp_section_body
        body.setVisible(is_phsp and body._section_btn.isChecked())
        body._section_btn.setVisible(is_phsp)

    def _on_beam_source_changed(self, _checked=None):
        if self._rb_param_mode.isChecked():
            self.beam_source_mode = "param"
        else:
            self.beam_source_mode = "phsp"
            if not self.template_file and self._DEFAULT_TEMPLATE.exists():
                self.template_file = str(self._DEFAULT_TEMPLATE)
                self._cfg["template_file"] = self.template_file
                self._update_labels()
        self._apply_beam_source_visibility()
        self._cfg["beam_source_mode"] = self.beam_source_mode
        self._save_cfg()
        self._refresh_run_state()

    def _sync_histories_ui(self):
        if not hasattr(self, "_cb_histories"):
            return
        preset_map = {val: i for i, (_lbl, val) in enumerate(self._HISTORIES_PRESETS)}
        idx = preset_map.get(int(self.num_histories), len(self._HISTORIES_PRESETS))
        self._cb_histories.blockSignals(True)
        self._cb_histories.setCurrentIndex(idx)
        self._cb_histories.blockSignals(False)
        self._lbl_histories.setText(f"Active: {int(self.num_histories):,} histories")

    def set_num_histories(self, count: int, save: bool = True):
        self.num_histories = max(1, int(count))
        self._cfg["num_histories"] = self.num_histories
        if save:
            self._save_cfg()
        self._sync_histories_ui()

    def _on_histories_changed(self, idx: int):
        if 0 <= idx < len(self._HISTORIES_PRESETS):
            self.set_num_histories(self._HISTORIES_PRESETS[idx][1])
            return
        val, ok = QInputDialog.getInt(
            self,
            "Phase Space Histories",
            "Number of histories in run:",
            int(self.num_histories),
            1,
            2_000_000_000,
            100_000,
        )
        if ok:
            self.set_num_histories(val)
        else:
            self._sync_histories_ui()

    def _on_select_phsp(self):
        start = os.path.dirname(self.phsp_file) if self.phsp_file else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Phase Space File",
            start,
            "Phase Space (*.phsp);;All files (*)",
        )
        if path:
            self.phsp_file = path
            self._cfg["phsp_file"] = path
            self._save_cfg()
            self._update_labels()
            self._refresh_run_state()

    def _on_select_template(self):
        if self.template_file:
            start = os.path.dirname(self.template_file)
        else:
            default_dir = self._PROJECT_ROOT / "data" / "topas_templates"
            start = str(default_dir) if default_dir.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select TOPAS Template",
            start,
            "TOPAS files (*.txt);;All files (*)",
        )
        if path:
            self.template_file = path
            self._cfg["template_file"] = path
            self._save_cfg()
            self._update_labels()
            self._refresh_run_state()

    def _on_trans_changed(self):
        self._cfg["trans_x"] = self._trans_x_spin.value()
        self._cfg["trans_y"] = self._trans_y_spin.value()
        self._save_cfg()
        self._refresh_position_state()

    def _apply_position_requested(self) -> bool:
        return bool(
            getattr(self, "_apply_pos_cb", None) and self._apply_pos_cb.isChecked()
        )

    def _on_apply_position_toggled(self, checked: bool):
        self._pos_form_widget.setEnabled(checked)
        self._cfg["apply_position"] = bool(checked)
        self._save_cfg()
        self._refresh_position_state()

    def _refresh_position_state(self):
        if not hasattr(self, "_lbl_pos_state") or not hasattr(self, "_btn_run"):
            return
        if self._apply_position_requested():
            self._lbl_pos_state.setText(
                f"Override: TransX = {self._trans_x_spin.value():.3f} cm, "
                f"TransY = {self._trans_y_spin.value():.3f} cm."
            )
        else:
            self._lbl_pos_state.setText("Using patient position from template.")
        self._refresh_run_state()

    def _refresh_run_state(self):
        if not hasattr(self, "_btn_run"):
            return
        running = self.topas_process is not None and self.topas_process.poll() is None
        target = self._active_param_path()
        ready = bool(target and os.path.exists(target))
        if self.beam_source_mode == "phsp":
            ready = ready and bool(self.phsp_file and os.path.exists(self.phsp_file))
        self._btn_run.setEnabled(ready and not running)
        self._btn_preview.setEnabled(ready and not running)
        self._btn_stop.setEnabled(running)

        if hasattr(self, "_lbl_run_state"):
            if running:
                msg = "Simulation running…"
            elif not target or not os.path.exists(target):
                msg = "Load a TOPAS template or parameter file."
            elif self.beam_source_mode == "phsp" and not (
                self.phsp_file and os.path.exists(self.phsp_file)
            ):
                msg = "Load a phase space file (.phsp)."
            else:
                msg = f"Ready — run file written next to {Path(target).name}."
            self._lbl_run_state.setText(msg)

    # ── Aperture hand-off & validation ───────────────────────────────────

    def set_aperture_file(self, path: str, silent: bool = False):
        """Register and validate a .ap file without modifying the source template."""
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        self._save_cfg()
        self.aperture_sent = True
        self._update_labels()

        try:
            _, radius_cm = self._validate_aperture(path)
            self.aperture_radius_cm = radius_cm
        except (ValueError, OSError) as exc:
            self._notify(
                "Invalid Aperture",
                f"Aperture file appears invalid:\n{exc}",
                silent,
                "critical",
            )
        else:
            self._notify(
                "Aperture Loaded",
                f"'{Path(path).name}' ready — injected when previewing or running.",
                silent,
            )
        self._refresh_run_state()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _notify(self, title: str, message: str, silent: bool, level: str = "info"):
        if silent:
            self._console_sig.emit(f"[{title}] {message}\n")
            try:
                self.app.statusBar().showMessage(message, 8000)
            except Exception:
                pass
            return
        if level == "critical":
            QMessageBox.critical(self, title, message)
        elif level == "warning":
            QMessageBox.warning(self, title, message)
        else:
            QMessageBox.information(self, title, message)

    @staticmethod
    def _validate_aperture(path: str):
        with open(path, encoding="utf-8") as f:
            first = f.readline()
            if not first:
                raise ValueError("File is empty")
            try:
                count = int(first.strip())
            except ValueError as exc:
                raise ValueError("First line must be the number of points") from exc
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
                    raise ValueError(f"Invalid coordinate on line {read + 2}: {stripped}")
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError as exc:
                    raise ValueError(f"Non-numeric coordinate on line {read + 2}") from exc
                max_r = max(max_r, math.hypot(x, y))
                read += 1
        if count <= 0:
            raise ValueError("Aperture must have at least one point")
        return count, max_r / 10.0 if max_r > 0 else 1.0

    # ── Run-file composition ─────────────────────────────────────────────

    def _active_param_path(self) -> str:
        if self.beam_source_mode == "phsp" and self.template_file:
            return self.template_file
        return self.parameter_file

    def _cleanup_phsp_temp(self):
        self._phsp_temp_run_file = None

    def _compose_topas_text(self, preview: bool = False) -> str | None:
        source = self._active_param_path()
        if not source or not os.path.exists(source):
            QMessageBox.warning(
                self, "Template Required", "Load a TOPAS template or parameter file first."
            )
            return None
        try:
            content = Path(source).read_text(encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Read Failed", f"Could not read:\n{exc}")
            return None

        if self.beam_source_mode == "phsp":
            if not self.phsp_file or not os.path.exists(self.phsp_file):
                QMessageBox.warning(
                    self, "Phase Space Required", "Load a phase space file (.phsp) first."
                )
                return None
            phsp_stem = os.path.splitext(os.path.abspath(self.phsp_file))[0]
            block = (
                's:So/PhaseSpaceSource/Component = "World"\n'
                's:So/PhaseSpaceSource/Type = "PhaseSpace"\n'
                f's:So/PhaseSpaceSource/PhaseSpaceFileName = "{phsp_stem}"\n'
                'b:So/PhaseSpaceSource/EnableUncertaintyScoring = "true"'
            )
            hist = (
                f"i:So/PhaseSpaceSource/NumberOfHistoriesInRun = {int(self.num_histories)}"
            )
            content, n_phsp = re.subn(
                r"^[ \t]*#[ \t]*PHASESPACE_FILE_PLACEHOLDER[ \t]*$",
                block.replace("\\", "\\\\"),
                content,
                flags=re.MULTILINE,
            )
            content, n_hist = re.subn(
                r"^[ \t]*#[ \t]*HISTORIES_PLACEHOLDER[ \t]*$",
                hist,
                content,
                flags=re.MULTILINE,
            )
            if not n_phsp:
                content = _set_topas(
                    content, "s:So/PhaseSpaceSource/PhaseSpaceFileName", f'"{phsp_stem}"'
                )
            if not n_hist:
                content = _set_topas(
                    content,
                    "i:So/PhaseSpaceSource/NumberOfHistoriesInRun",
                    str(int(self.num_histories)),
                )

        if self.aperture_file and os.path.exists(self.aperture_file):
            names = re.findall(r's:Ge/(\w+)/Type\s*=\s*"TsAperture"', content)
            if names:
                ap = os.path.abspath(self.aperture_file).replace("\\", "/")
                for name in names:
                    content = _set_topas(content, f"s:Ge/{name}/InputFile", f'"{ap}"')
                    content = _set_topas(
                        content, f"s:Ge/{name}/FileFormat", '"XYCoordinates"'
                    )
                self._console_sig.emit(
                    f"  [Aperture] {Path(self.aperture_file).name} → {', '.join(names)}\n"
                )
            else:
                self._console_sig.emit(
                    "  [Aperture] no TsAperture component in template — skipped.\n"
                )

        if self._apply_position_requested():
            dx = self._trans_x_spin.value()
            dy = self._trans_y_spin.value()
            content = _set_topas(content, "d:Ge/Patient/TransX", f"{dx:.4f} cm")
            content = _set_topas(content, "d:Ge/Patient/TransY", f"{dy:.4f} cm")
            self._console_sig.emit(
                f"  [Patient position] override TransX={dx:.4f} cm, TransY={dy:.4f} cm\n"
            )
        else:
            self._console_sig.emit("  [Patient position] using template defaults\n")

        content = self._apply_dicom_directory(content, os.path.dirname(source))
        if content is None:
            return None
        return (
            self._apply_preview_settings(content)
            if preview
            else self._apply_output_names(content)
        )

    def _write_generated(self, content: str, suffix: str) -> Path | None:
        source = Path(self._active_param_path())
        out = source.with_name(f"{source.stem}{suffix}")
        try:
            out.write_text(content, encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(
                self, "Write Failed", f"Could not write run file:\n{exc}"
            )
            return None
        return out

    @staticmethod
    def _apply_preview_settings(content: str) -> str:
        uncomment_re = re.compile(
            r"^[ \t]*#[ \t]?(.*?(?:Gr/|Ts/UseQt|Ts/PauseBeforeQuit).*)$",
            re.MULTILINE,
        )
        content = uncomment_re.sub(r"\1", content)
        content = _set_topas(content, "i:Ts/NumberOfThreads", "1")
        content = _set_topas(
            content, "sv:Ph/Default/Modules", '1 "g4em-standard_opt3"'
        )
        content = _set_topas(content, "b:Ge/CheckForUnusedComponents", '"False"')

        prepend = []
        if not re.search(r"^\s*b?:?\s*Ts/UseQt\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/UseQt = "True"')
        if not re.search(r"^\s*b?:?\s*Ts/PauseBeforeQuit\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/PauseBeforeQuit = "True"')
        if not re.search(r"^\s*s:\s*Gr/\S+/Type\s*=", content, re.MULTILINE):
            prepend += [
                's:Gr/QtPreview/Type             = "OpenGL"',
                "i:Gr/QtPreview/WindowSizeX      = 1024",
                "i:Gr/QtPreview/WindowSizeY      = 768",
                'b:Gr/QtPreview/IncludeAxes      = "True"',
                "dc:GrQtPreviewA/Theta            = 90 deg",
                "dc:GrQtPreviewA/Phi              = 0 deg",
                "d:Gr/QtPreview/PerspectiveAngle = 0 deg",
                's:Gr/QtPreview/Projection       = "Perspective"',
                "u:Gr/QtPreview/Zoom             = 50",
                "d:Gr/QtPreview/AxesSize         = 30 cm",
            ]
        header = ("\n".join(prepend) + "\n") if prepend else ""

        pattern = re.compile(
            r"^\s*i:[^\s=]*?/NumberOfHistoriesInRun\s*=.*$", re.MULTILINE
        )
        if pattern.search(content):
            content = pattern.sub(
                "i:Ts/NumberOfHistoriesInRun = 20", content, count=1
            )
        else:
            content = content.rstrip() + "\ni:Ts/NumberOfHistoriesInRun = 20\n"
        return header + content

    def _apply_output_names(self, content: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        content = re.sub(
            r'(s:Sc/\w+/OutputFile\s*=\s*")[^"]*(")',
            lambda m: f"{m.group(1)}dose_{ts}{m.group(2)}",
            content,
        )
        self._last_output_ts = ts
        self._console_sig.emit(f"  [Output] tagged {ts}\n")
        return content

    def _apply_dicom_directory(self, content: str, out_dir: str) -> str | None:
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            self._console_sig.emit(
                "  [CT] no CT loaded — keeping template DicomDirectory\n"
            )
            return content

        is_identity = (
            np.allclose(ct.F, [1, 0, 0])
            and np.allclose(ct.G, [0, 1, 0])
            and np.allclose(ct.N, [0, 0, 1])
        )
        src_dicom_dir = getattr(ct, "dicom_series_path", None)
        has_source_dicom = bool(src_dicom_dir and os.path.isdir(src_dicom_dir))

        if is_identity and has_source_dicom:
            dicom_dir = src_dicom_dir
            self._console_sig.emit("  [CT] orientation unchanged — using source DICOM\n")
        else:
            dicom_dir = os.path.join(out_dir or os.getcwd(), "dicom_export")
            reason = "reoriented" if not is_identity else "NIfTI"
            try:
                self._console_sig.emit(
                    f"  [CT] exporting {reason} CT as DICOM → {dicom_dir}/\n"
                )
                from utils import save_dicom

                save_dicom(
                    ct.image,
                    ct.F,
                    ct.G,
                    ct.N,
                    dicom_dir,
                    getattr(ct, "reader", None),
                    dicom_series_path=src_dicom_dir if has_source_dicom else None,
                )
            except Exception as exc:
                QMessageBox.critical(
                    self, "Export Failed", f"Could not write DICOM series:\n{exc}"
                )
                return None

        # Never alter Ge/Patient/RotX,Y,Z: beamline templates use RotX/Y/Z
        # (e.g. RotX = 90 deg) to orient the LPS patient grid to a horizontal
        # beam along -Z.
        rel = os.path.abspath(dicom_dir).replace("\\", "/")
        return _set_topas(content, "s:Ge/Patient/DicomDirectory", f'"{rel}"')

    # ── Execution & output streaming ─────────────────────────────────────

    @staticmethod
    def _topas_env(preview: bool = False) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("TOPAS_G4_DATA_DIR", "/Applications/GEANT4/G4DATA")
        env.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", "/Applications/topas/Frameworks")
        if preview:
            env["QT_LOGGING_RULES"] = "qt.qpa.window=false"
        return env

    def _require_topas_executable(self) -> bool:
        if not self.topas_path:
            QMessageBox.warning(
                self, "TOPAS Not Set", "Select a TOPAS executable first."
            )
            return False
        if not os.path.exists(self.topas_path):
            QMessageBox.critical(
                self, "Not Found", f"TOPAS executable not found:\n{self.topas_path}"
            )
            return False
        return True

    def _on_run_mc(self):
        if not self._require_topas_executable():
            return
        if self.topas_process and self.topas_process.poll() is None:
            QMessageBox.warning(
                self, "Already Running", "A TOPAS simulation is already running."
            )
            return

        self.console_output.clear()
        self._console_sig.emit("Building run file from template…\n")
        content = self._compose_topas_text(preview=False)
        if content is None:
            return
        stamp = getattr(self, "_last_output_ts", None) or datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        out = self._write_generated(content, f"_run_{stamp}.txt")
        if out is None:
            return

        param_for_run = str(out)
        self._phsp_temp_run_file = None
        param_dir = os.path.dirname(param_for_run) or os.getcwd()
        self._run_dir = param_dir

        try:
            proc = subprocess.Popen(
                [self.topas_path, param_for_run],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=self._topas_env(preview=False),
                cwd=param_dir,
            )
            self.topas_process = proc
        except Exception as exc:
            QMessageBox.critical(self, "Launch Error", f"Could not start TOPAS:\n{exc}")
            self._cleanup_phsp_temp()
            return

        self._console_sig.emit(
            f"--- TOPAS Started (PID {proc.pid}) ---\n"
            f"Run file:  {Path(param_for_run).name} (template untouched)\n"
            f"Directory: {param_dir}\n\n"
        )
        self._refresh_run_state()
        threading.Thread(target=self._read_output, args=(proc,), daemon=True).start()

    def _on_preview_geometry(self):
        if self.preview_process is not None and self.preview_process.poll() is None:
            reply = QMessageBox.question(
                self,
                "Preview Already Running",
                "A preview is already running. Close it and start a new one?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self.preview_process.kill()
            self.preview_process = None

        if not self._require_topas_executable():
            return

        self._console_sig.emit("Building preview file from template…\n")
        content = self._compose_topas_text(preview=True)
        if content is None:
            return
        preview_path = self._write_generated(content, "_preview.txt")
        if preview_path is None:
            return
        self._qt_preview_file = preview_path

        try:
            self.preview_process = subprocess.Popen(
                [self.topas_path, str(preview_path)],
                cwd=str(preview_path.parent),
                env=self._topas_env(preview=True),
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Launch Error", f"Could not start TOPAS preview:\n{exc}"
            )
            self.preview_process = None
            return

        self._console_sig.emit(
            f"--- Preview Launched (PID {self.preview_process.pid}) ---\n"
            f"Preview file: {preview_path}\n"
            "Close via 'exit' in the TOPAS command prompt or File → Quit.\n\n"
        )

    def _on_stop_mc(self):
        if self.topas_process and self.topas_process.poll() is None:
            self.topas_process.kill()
            self._console_sig.emit("\n--- Simulation Stopped by User ---\n")

    def _read_output(self, proc: subprocess.Popen):
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    if not line:
                        break
                    self._console_sig.emit(line)
            proc.wait()
            self._sim_done_sig.emit(proc.returncode)
        except Exception as exc:
            self._console_sig.emit(f"\nError reading TOPAS output: {exc}\n")
            self._sim_done_sig.emit(-1)

    def _append_console(self, text: str):
        self.console_output.appendPlainText(text.rstrip("\n"))

    def _on_sim_finished(self, rc: int):
        self._refresh_run_state()
        self._cleanup_phsp_temp()
        if rc == 0:
            self._console_sig.emit("\n--- Simulation Completed Successfully ---\n")
            self._offer_dose_feedback()
        elif rc not in (-9, -15):
            self._console_sig.emit(f"\n--- Simulation Failed (exit {rc}) ---\n")

    def _offer_dose_feedback(self):
        """Locate the simulated DICOM dose output and load it into the CT & DVH tabs."""
        run_dir = getattr(self, "_run_dir", None)
        ts = getattr(self, "_last_output_ts", None)
        if not run_dir or not os.path.isdir(run_dir):
            return

        pattern = (
            os.path.join(run_dir, "**", f"*{ts}*.dcm")
            if ts
            else os.path.join(run_dir, "**", "dose_*.dcm")
        )
        candidates = sorted(
            glob.glob(pattern, recursive=True),
            key=os.path.getmtime,
            reverse=True,
        )
        if not candidates:
            other = glob.glob(os.path.join(run_dir, f"*{ts}*")) if ts else []
            if other:
                self._console_sig.emit(
                    "Output files:\n"
                    + "\n".join(f"  {p}" for p in other)
                    + "\n(No DICOM RT Dose found — load manually via CT → Data.)\n"
                )
            return

        dose_path = candidates[0]
        reply = QMessageBox.question(
            self,
            "Simulation Complete",
            "Load the simulated RT Dose into the CT viewer to review the plan?\n\n"
            f"{Path(dose_path).name}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            self._console_sig.emit(
                f"Dose output ready: {dose_path}\n"
                "(Load later via CT → Data → Load RT Dose…)\n"
            )
            return

        ct = self.app.ct_panel
        self.app.navigate_to("ct")
        try:
            ct._on_load_rtdose_path(dose_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "RT Dose Load Failed", f"Could not load RT Dose:\n{exc}"
            )
            return

        self.app.recents.add("dose", dose_path)
        try:
            ct.dose_display_combo.setCurrentText("Color Wash")
        except Exception:
            pass
        ct.open_section("dose")

        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        self.app.statusBar().showMessage(
            "RT Dose loaded into CT and DVH — normalize in Dose, then review DVH"
        )
