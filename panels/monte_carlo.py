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
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from panels.base import BasePanel, NoScrollDoubleSpinBox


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


def _stub_patient_for_preview(content):
    """Replace a TsDicomPatient with a placeholder TsBox so the Qt
    visualizer can launch without spending 30–60s reading DICOM,
    expanding the Schneider HU LUT, and building cross-section tables
    for ~1000 voxel materials.

    Keeps the original Patient transforms (TransX/Y/Z, RotX/Y/Z) so the
    beam line, apertures, and jaws still aim at where the patient would
    be. Only the material composition is gone — the visualizer just sees
    a uniform box.
    """
    if "TsDicomPatient" not in content:
        return content

    # 1) Retype Patient as a TsBox (last setter wins, but we rewrite the line directly).
    content = re.sub(
        r'^([ \t]*s:Ge/Patient/Type[ \t]*=[ \t]*)"TsDicomPatient"[^\n]*$',
        r'\1"TsBox"',
        content,
        flags=re.MULTILINE,
    )

    # 2) Comment out parameters only valid for TsDicomPatient.
    skip_re = re.compile(
        r"^([ \t]*)((?:s:|iv:|sv:|uv:|dv:|d:|b:|i:)Ge/Patient/"
        r"(?:Dicom|ShowSpecific|Schneider|HUToMaterial|ImagingToMaterial|"
        r"DensityCorrection|MinimumDensityDifference)[^\n]*)$",
        re.MULTILINE,
    )
    content = skip_re.sub(r"\1# \2", content)

    # 3) Comment out the HU-LUT includeFile line so its Schneider params don't load.
    content = re.sub(
        r"^([ \t]*)(includeFile[ \t]*=[ \t]*[^\n]*HUtoMaterial[^\n]*)$",
        r"\1# \2",
        content,
        flags=re.MULTILINE,
    )

    # 4) Provide TsBox half-lengths if the template didn't already have them.
    if not re.search(r"^[ \t]*d:Ge/Patient/HLX[ \t]*=", content, re.MULTILINE):
        content = content.rstrip() + (
            "\nd:Ge/Patient/HLX = 5 cm\n"
            "d:Ge/Patient/HLY = 5 cm\n"
            "d:Ge/Patient/HLZ = 7 cm\n"
        )
    return content


class MonteCarloPanel(BasePanel):
    """Run TOPAS simulations and stream stdout to a console widget."""

    title = "MC"

    _console_sig = Signal(str)
    _sim_done_sig = Signal(int)  # process exit code

    _CFG_PATH = Path.home() / ".ct_viewer" / "mc_config.json"

    _DEFAULT_TEMPLATE = (
        Path(__file__).resolve().parent.parent
        / "data" / "topas_templates" / "phsp_template_default.txt"
    )

    def __init__(self, app):
        # Init state before _build() runs
        self._cfg = {
            "topas_path": "",
            "parameter_file": "",
            "aperture_file": "",
            "phsp_file": "",
            "template_file": "",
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
        self.aperture_radius_cm = None
        self.topas_process = None
        self.beam_source_mode = self._cfg.get("beam_source_mode", "param") or "param"
        self.phsp_file = self._cfg.get("phsp_file", "")
        self.template_file = self._cfg.get("template_file", "")
        # Auto-load bundled default template when none has been set yet
        if not self.template_file and self._DEFAULT_TEMPLATE.exists():
            self.template_file = str(self._DEFAULT_TEMPLATE)
            self._cfg["template_file"] = self.template_file
        self.num_histories = int(self._cfg.get("num_histories", 1_000_000) or 1_000_000)
        self._trans_x = float(self._cfg.get("trans_x", 0.0))
        self._trans_y = float(self._cfg.get("trans_y", 0.0))
        self._trans_z = float(self._cfg.get("trans_z", 0.0))
        self._phsp_temp_run_file = None
        self.preview_process = None
        self._qt_preview_file = None
        self._histories_prev_idx = 0
        self._aperture_source = "premade"  # "premade" | "custom"
        self._premade_dir = (
            Path(__file__).resolve().parent.parent / "data" / "apertures_templates"
        )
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
        f.setPointSize(13)
        self.console_output.setFont(f)

        # ---- Sidebar ----
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(8, 8, 8, 8)

        sb.addWidget(QLabel("Beam Source"))
        self._rb_param_mode = QRadioButton("Parameter File")
        self._rb_phsp_mode = QRadioButton("Phase Space File")
        self._beam_source_group = QButtonGroup(self)
        self._beam_source_group.addButton(self._rb_param_mode, 0)
        self._beam_source_group.addButton(self._rb_phsp_mode, 1)
        self._beam_source_group.setExclusive(True)
        sb.addWidget(self._rb_param_mode)
        sb.addWidget(self._rb_phsp_mode)
        self._rb_param_mode.toggled.connect(self._on_beam_source_changed)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("TOPAS"))
        self._btn_topas = QPushButton("Select Executable…")
        self._btn_topas.clicked.connect(self._on_select_topas)
        sb.addWidget(self._btn_topas)
        self._lbl_topas = QLabel("None selected")
        self._lbl_topas.setWordWrap(True)
        sb.addWidget(self._lbl_topas)
        sb.addWidget(self._separator())

        # ---- Parameter File container (Mode A) ----
        self._param_mode_widget = QWidget()
        pml = QVBoxLayout(self._param_mode_widget)
        pml.setContentsMargins(0, 0, 0, 0)
        pml.setSpacing(4)
        pml.addWidget(QLabel("Parameter File"))
        self._btn_param = QPushButton("Select…")
        self._btn_param.clicked.connect(self._on_select_param)
        pml.addWidget(self._btn_param)
        self._lbl_param = QLabel("None selected")
        self._lbl_param.setWordWrap(True)
        pml.addWidget(self._lbl_param)
        self._btn_edit_param = QPushButton("Edit Parameter File")
        self._btn_edit_param.setEnabled(False)
        self._btn_edit_param.clicked.connect(self._on_edit_param)
        pml.addWidget(self._btn_edit_param)
        sb.addWidget(self._param_mode_widget)

        # ---- Phase Space container (Mode B) ----
        self._phsp_mode_widget = QWidget()
        psl = QVBoxLayout(self._phsp_mode_widget)
        psl.setContentsMargins(0, 0, 0, 0)
        psl.setSpacing(4)
        psl.addWidget(QLabel("Phase Space File (.phsp)"))
        self._btn_phsp = QPushButton("Select…")
        self._btn_phsp.clicked.connect(self._on_select_phsp)
        psl.addWidget(self._btn_phsp)
        self._lbl_phsp = QLabel("None selected")
        self._lbl_phsp.setWordWrap(True)
        psl.addWidget(self._lbl_phsp)
        psl.addWidget(QLabel("Histories"))
        self._cb_histories = QComboBox()
        self._cb_histories.addItems(
            ["Default (1e6)", "Quick (100)", "Fine (1e7)", "Custom…"]
        )
        self._cb_histories.currentIndexChanged.connect(self._on_histories_changed)
        psl.addWidget(self._cb_histories)
        self._lbl_histories = QLabel(f"Histories: {self.num_histories}")
        self._lbl_histories.setWordWrap(True)
        psl.addWidget(self._lbl_histories)
        psl.addWidget(QLabel("TOPAS Template"))
        self._btn_template = QPushButton("Select…")
        self._btn_template.clicked.connect(self._on_select_template)
        psl.addWidget(self._btn_template)
        self._lbl_template = QLabel("None selected")
        self._lbl_template.setWordWrap(True)
        psl.addWidget(self._lbl_template)
        sb.addWidget(self._phsp_mode_widget)

        sb.addWidget(self._separator())

        # Apply persisted mode (visibility + radio state)
        if self.beam_source_mode == "phsp":
            self._rb_phsp_mode.setChecked(True)
            self._param_mode_widget.setVisible(False)
            self._phsp_mode_widget.setVisible(True)
        else:
            self._rb_param_mode.setChecked(True)
            self._param_mode_widget.setVisible(True)
            self._phsp_mode_widget.setVisible(False)

        # ---- Collimator / Aperture ----
        ap_box = QGroupBox("Collimator / Aperture")
        apl = QVBoxLayout(ap_box)
        apl.setContentsMargins(8, 8, 8, 8)
        apl.setSpacing(4)

        apl.addWidget(QLabel("Source:"))
        self._rb_premade = QRadioButton("Premade Collimator")
        self._rb_custom = QRadioButton("Custom Aperture File")
        self._aperture_group = QButtonGroup(self)
        self._aperture_group.addButton(self._rb_premade, 0)
        self._aperture_group.addButton(self._rb_custom, 1)
        self._aperture_group.setExclusive(True)
        apl.addWidget(self._rb_premade)
        apl.addWidget(self._rb_custom)
        self._rb_premade.toggled.connect(self._on_aperture_source_changed)

        self._aperture_stack = QStackedWidget()

        # Page 0 — Premade
        page_premade = QWidget()
        ppl = QVBoxLayout(page_premade)
        ppl.setContentsMargins(0, 0, 0, 0)
        ppl.setSpacing(4)
        self._cb_premade = QComboBox()
        # (label, filename); index 0 is a sentinel that doesn't apply
        self._premade_catalog = [
            ("— Select premade —", None),
            ("Whole Abdomen", "whole_abdomen.ap"),
            ("Whole Brain", "whole_brain.ap"),
            ("Bilateral Lung", "bilateral_lung.ap"),
            ("Unilateral Lung (Left)", "unilateral_lung_left.ap"),
            ("Unilateral Lung (Right)", "unilateral_lung_right.ap"),
            ("Subcutaneous", "subcutaneous.ap"),
        ]
        for label, _ in self._premade_catalog:
            self._cb_premade.addItem(label)
        self._cb_premade.currentIndexChanged.connect(self._on_premade_changed)
        ppl.addWidget(self._cb_premade)
        self._aperture_stack.addWidget(page_premade)

        # Page 1 — Custom file
        page_custom = QWidget()
        pcl = QVBoxLayout(page_custom)
        pcl.setContentsMargins(0, 0, 0, 0)
        pcl.setSpacing(4)
        self._btn_load_ec = QPushButton("Load .ap…")
        self._btn_load_ec.clicked.connect(self._on_load_ec)
        pcl.addWidget(self._btn_load_ec)
        self._aperture_stack.addWidget(page_custom)

        apl.addWidget(self._aperture_stack)

        self._lbl_aperture = QLabel("No aperture loaded")
        self._lbl_aperture.setWordWrap(True)
        apl.addWidget(self._lbl_aperture)

        sb.addWidget(ap_box)
        sb.addWidget(self._separator())

        # Default: Premade page visible
        self._rb_premade.setChecked(True)
        self._aperture_stack.setCurrentIndex(0)

        # ---- Patient Position ----
        pos_box = QGroupBox("Patient Position (cm)")
        pos_form = QFormLayout(pos_box)
        pos_form.setContentsMargins(8, 8, 8, 8)
        pos_form.setSpacing(4)

        def _trans_spin(init_val):
            sp = NoScrollDoubleSpinBox()
            sp.setRange(-50.0, 50.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.1)
            sp.setValue(init_val)
            sp.setMaximumWidth(130)
            return sp

        self._trans_x_spin = _trans_spin(self._trans_x)
        self._trans_y_spin = _trans_spin(self._trans_y)
        self._trans_z_spin = _trans_spin(self._trans_z)
        pos_form.addRow("TransX:", self._trans_x_spin)
        pos_form.addRow("TransY:", self._trans_y_spin)
        pos_form.addRow("TransZ:", self._trans_z_spin)
        self._trans_x_spin.valueChanged.connect(self._on_trans_changed)
        self._trans_y_spin.valueChanged.connect(self._on_trans_changed)
        self._trans_z_spin.valueChanged.connect(self._on_trans_changed)
        sb.addWidget(pos_box)
        sb.addWidget(self._separator())

        sb.addWidget(QLabel("Simulation"))
        self._btn_preview = QPushButton("Preview Geometry")
        self._btn_preview.clicked.connect(self._on_preview_geometry)
        sb.addWidget(self._btn_preview)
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
            f"Current: {Path(self.topas_path).name}"
            if self.topas_path and os.path.exists(self.topas_path)
            else "None selected"
        )
        param_ok = bool(self.parameter_file and os.path.exists(self.parameter_file))
        self._lbl_param.setText(
            f"Current: {Path(self.parameter_file).name}"
            if param_ok
            else "None selected"
        )
        self._btn_edit_param.setEnabled(param_ok)
        self._lbl_aperture.setText(
            f"Aperture: {Path(self.aperture_file).name}"
            if self.aperture_file and os.path.exists(self.aperture_file)
            else "No aperture loaded"
        )
        self._lbl_phsp.setText(
            f"Current: {Path(self.phsp_file).name}"
            if self.phsp_file and os.path.exists(self.phsp_file)
            else "None selected"
        )
        self._lbl_template.setText(
            f"Current: {Path(self.template_file).name}"
            if self.template_file and os.path.exists(self.template_file)
            else "None selected"
        )
        self._lbl_histories.setText(f"Histories: {self.num_histories:,}")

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
            QMessageBox.information(
                self, "Parameter File Selected", f"Selected: {Path(path).name}"
            )

    def _on_edit_param(self):
        if not self.parameter_file or not os.path.exists(self.parameter_file):
            QMessageBox.warning(
                self, "File Missing", "Parameter file not found. Please re-select."
            )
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
            self,
            "Select TOPAS Aperture",
            "",
            "TOPAS aperture files (*.ap);;Text files (*.txt);;All files (*)",
        )
        if path:
            self.set_aperture_file(path)

    def _on_aperture_source_changed(self, _checked=None):
        if self._rb_premade.isChecked():
            self._aperture_source = "premade"
            self._aperture_stack.setCurrentIndex(0)
        else:
            self._aperture_source = "custom"
            self._aperture_stack.setCurrentIndex(1)

    def _on_premade_changed(self, idx):
        if idx <= 0 or idx >= len(self._premade_catalog):
            return
        _, fname = self._premade_catalog[idx]
        path = str(self._premade_dir / fname)
        if not os.path.exists(path):
            QMessageBox.warning(
                self,
                "Premade Missing",
                f"Premade aperture file not found:\n{path}",
            )
            self._cb_premade.blockSignals(True)
            self._cb_premade.setCurrentIndex(0)
            self._cb_premade.blockSignals(False)
            return
        self.set_aperture_file(path)

    # ── Beam-source mode (Parameter File ↔ Phase Space) ───────────────────

    def _on_beam_source_changed(self, _checked=None):
        if self._rb_param_mode.isChecked():
            self.beam_source_mode = "param"
            self._param_mode_widget.setVisible(True)
            self._phsp_mode_widget.setVisible(False)
        else:
            self.beam_source_mode = "phsp"
            self._param_mode_widget.setVisible(False)
            self._phsp_mode_widget.setVisible(True)
            # Auto-load bundled default template on first switch to phsp mode
            if not self.template_file and self._DEFAULT_TEMPLATE.exists():
                self.template_file = str(self._DEFAULT_TEMPLATE)
                self._cfg["template_file"] = self.template_file
                self._update_labels()
        self._cfg["beam_source_mode"] = self.beam_source_mode
        self._save_cfg()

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

    def _on_select_template(self):
        if self.template_file:
            start = os.path.dirname(self.template_file)
        else:
            default_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data",
                "topas_templates",
            )
            start = default_dir if os.path.isdir(default_dir) else ""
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

    def _on_histories_changed(self, idx):
        presets = {0: 1_000_000, 1: 100, 2: 10_000_000}
        if idx in presets:
            self.num_histories = presets[idx]
            self._histories_prev_idx = idx
        elif idx == 3:
            value, ok = QInputDialog.getInt(
                self,
                "Histories",
                "Number of histories:",
                value=self.num_histories,
                minValue=1,
                maxValue=10**12,
            )
            if not ok:
                # revert without re-firing the dialog
                self._cb_histories.blockSignals(True)
                self._cb_histories.setCurrentIndex(self._histories_prev_idx)
                self._cb_histories.blockSignals(False)
                return
            self.num_histories = int(value)
            self._histories_prev_idx = idx
        self._cfg["num_histories"] = self.num_histories
        self._save_cfg()
        self._update_labels()

    def _on_trans_changed(self):
        self._cfg["trans_x"] = self._trans_x_spin.value()
        self._cfg["trans_y"] = self._trans_y_spin.value()
        self._cfg["trans_z"] = self._trans_z_spin.value()
        self._save_cfg()

    def set_aperture_file(self, path):
        """Public entry point: register a .ap path, persist it, inject into TOPAS.

        Patient translation (TransX/Y/Z) is taken from the Patient Position
        spinboxes — set those before calling this method if you need to shift
        the patient. The shift only affects where the patient sits in TOPAS
        world; DoseOnCTGrid scores on the patient's voxel grid so the output
        RTDOSE overlays the source CT directly with no compensation needed.
        """
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        self._save_cfg()
        self._update_labels()
        self._apply_aperture(path)

    # ── Simulation ────────────────────────────────────────────────────────

    def _active_param_path(self):
        """Long-lived parameter file for the current beam-source mode.

        In phsp mode the template is the artifact aperture injection and
        DICOM-directory updates persist into; the run-time temp file is
        rendered from it on each run.
        """
        if self.beam_source_mode == "phsp" and self.template_file:
            return self.template_file
        return self.parameter_file

    def _render_phsp_template(self):
        """Materialize the template into a temp run-file with placeholders
        substituted. Returns the temp path, or None on validation failure
        (after showing a MessageBox)."""
        if not self.phsp_file or not os.path.exists(self.phsp_file):
            QMessageBox.warning(
                self, "Phase Space File Required", "Please select a .phsp file first."
            )
            return None
        if not self.template_file or not os.path.exists(self.template_file):
            QMessageBox.warning(
                self, "Template Required", "Please select a TOPAS template file first."
            )
            return None
        try:
            with open(self.template_file, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError as exc:
            QMessageBox.critical(
                self, "Read Failed", f"Could not read template:\n{exc}"
            )
            return None

        phsp_abs = os.path.abspath(self.phsp_file)
        phsp_stem, _ = os.path.splitext(phsp_abs)
        phsp_block = (
            f's:So/PhaseSpaceSource/Component = "World"\n'
            f's:So/PhaseSpaceSource/Type = "PhaseSpace"\n'
            f's:So/PhaseSpaceSource/PhaseSpaceFileName = "{phsp_stem}"\n'
            f'b:So/PhaseSpaceSource/EnableUncertaintyScoring = "true"\n'
        )
        histories_line = f"i:So/PhaseSpaceSource/NumberOfHistoriesInRun = {int(self.num_histories)}\n"

        out_lines = []
        seen_phsp = seen_hist = False
        for line in lines:
            if "# PHASESPACE_FILE_PLACEHOLDER" in line:
                out_lines.append(phsp_block)
                seen_phsp = True
            elif "# HISTORIES_PLACEHOLDER" in line:
                out_lines.append(histories_line)
                seen_hist = True
            else:
                out_lines.append(line)
        if not seen_phsp or not seen_hist:
            missing = []
            if not seen_phsp:
                missing.append("# PHASESPACE_FILE_PLACEHOLDER")
            if not seen_hist:
                missing.append("# HISTORIES_PLACEHOLDER")
            QMessageBox.critical(
                self,
                "Template Missing Placeholders",
                "Template is missing required placeholder line(s):\n  "
                + "\n  ".join(missing),
            )
            return None

        template_path = Path(self.template_file)
        out_path = str(
            template_path.with_name(f"{template_path.stem}_phasespace_run.txt")
        )
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.writelines(out_lines)
        except OSError as exc:
            QMessageBox.critical(
                self, "Write Failed", f"Could not write rendered template:\n{exc}"
            )
            return None
        return out_path

    def _cleanup_phsp_temp(self):
        if self._phsp_temp_run_file:
            try:
                os.remove(self._phsp_temp_run_file)
            except OSError:
                pass
            self._phsp_temp_run_file = None

    def _on_run_mc(self):
        if not self.topas_path:
            QMessageBox.warning(
                self, "TOPAS Not Set", "Please select a TOPAS executable first."
            )
            return
        if not os.path.exists(self.topas_path):
            QMessageBox.critical(
                self, "Not Found", f"TOPAS executable not found:\n{self.topas_path}"
            )
            return
        if self.topas_process and self.topas_process.poll() is None:
            QMessageBox.warning(
                self, "Already Running", "A TOPAS simulation is already running."
            )
            return

        if self.beam_source_mode == "phsp":
            run_file = self._render_phsp_template()
            if run_file is None:
                return
            self._phsp_temp_run_file = run_file
            param_for_run = run_file
        else:
            if not self.parameter_file:
                QMessageBox.warning(
                    self, "No Parameter File", "Please select a parameter file first."
                )
                return
            if not os.path.exists(self.parameter_file):
                QMessageBox.critical(
                    self,
                    "Not Found",
                    f"Parameter file not found:\n{self.parameter_file}",
                )
                return
            param_for_run = self.parameter_file

        self.console_output.clear()
        if not self._update_dicom_directory(param_path=param_for_run):
            self._cleanup_phsp_temp()
            return
        self._update_output_filenames(param_path=param_for_run)

        env = os.environ.copy()
        env["TOPAS_G4_DATA_DIR"] = '/Applications/GEANT4/G4DATA'
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/Applications/topas/Frameworks"
        param_dir = os.path.dirname(param_for_run) or os.getcwd()

        try:
            self.topas_process = subprocess.Popen(
                [self.topas_path, param_for_run],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                cwd=param_dir,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Launch Error", f"Could not start TOPAS:\n{exc}")
            self._cleanup_phsp_temp()
            return

        self._console_sig.emit(
            f"=== TOPAS Started (PID {self.topas_process.pid}) ===\n"
            f"Parameter: {Path(param_for_run).name}\n"
            f"Directory: {param_dir}\n{'=' * 60}\n\n"
        )
        self._btn_run.setEnabled(False)
        self._btn_preview.setEnabled(False)
        self._btn_stop.setEnabled(True)
        threading.Thread(target=self._read_output, daemon=True).start()

    def _on_preview_geometry(self):
        if self.preview_process is not None and self.preview_process.poll() is None:
            reply = QMessageBox.question(
                self,
                "Preview Already Running",
                "A preview is already running. Kill it and start a new one?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self.preview_process.kill()
            self.preview_process = None

        if not self.topas_path:
            QMessageBox.warning(
                self, "TOPAS Not Set", "Please select a TOPAS executable first."
            )
            return
        if not Path(self.topas_path).exists():
            QMessageBox.critical(
                self, "Not Found", f"TOPAS executable not found:\n{self.topas_path}"
            )
            return

        if self.beam_source_mode == "phsp":
            rendered = self._render_phsp_template()
            if rendered is None:
                return
            source_path = Path(rendered)
        else:
            if not self.parameter_file:
                QMessageBox.warning(
                    self, "No Parameter File", "Please select a parameter file first."
                )
                return
            source_path = Path(self.parameter_file)
            if not source_path.exists():
                QMessageBox.critical(
                    self, "Not Found", f"Parameter file not found:\n{source_path}"
                )
                return

        try:
            content = source_path.read_text()
        except OSError as exc:
            QMessageBox.critical(
                self, "Read Failed", f"Could not read parameter file:\n{exc}"
            )
            if self.beam_source_mode == "phsp":
                source_path.unlink(missing_ok=True)
            return
        if self.beam_source_mode == "phsp":
            source_path.unlink(missing_ok=True)

        # Uncomment any commented-out viewer/Qt directives the template author
        # already provided (Gr/..., Ts/UseQt, Ts/PauseBeforeQuit).
        uncomment_re = re.compile(
            r"^[ \t]*#[ \t]?(.*?(?:Gr/|Ts/UseQt|Ts/PauseBeforeQuit).*)$",
            re.MULTILINE,
        )
        content = uncomment_re.sub(r"\1", content)

        # Fast-preview transforms: stub the DICOM patient and switch to the
        # cheapest physics list / single-thread so the Qt window opens in ~5s
        # instead of waiting on the Schneider HU material map.
        content = _stub_patient_for_preview(content)
        content = _set_topas(content, "i:Ts/NumberOfThreads", "1")
        content = _set_topas(
            content, "sv:Ph/Default/Modules", '1 "g4em-standard_opt0"'
        )
        content = _set_topas(
            content, "b:Ge/CheckForUnusedComponents", '"False"'
        )

        # Inject only what the file is still missing after uncommenting.
        prepend_lines = []
        if not re.search(r"^\s*b?:?\s*Ts/UseQt\s*=", content, re.MULTILINE):
            prepend_lines.append('b:Ts/UseQt = "True"')
        if not re.search(r"^\s*b?:?\s*Ts/PauseBeforeQuit\s*=", content, re.MULTILINE):
            prepend_lines.append('b:Ts/PauseBeforeQuit = "True"')
        if not re.search(r"^\s*s:\s*Gr/\S+/Type\s*=", content, re.MULTILINE):
            prepend_lines += [
                's:Gr/QtPreview/Type = "OpenGL"',
                "i:Gr/QtPreview/WindowSizeX = 1024",
                "i:Gr/QtPreview/WindowSizeY = 768",
                'b:Gr/QtPreview/IncludeAxes = "True"',
                "d:Gr/QtPreview/AxesSize = 30 cm",
            ]
        header = ("\n".join(prepend_lines) + "\n") if prepend_lines else ""

        pattern = re.compile(
            r"^\s*i:[^\s=]*?/NumberOfHistoriesInRun\s*=.*$", re.MULTILINE
        )
        if pattern.search(content):
            new_body = pattern.sub("i:Ts/NumberOfHistoriesInRun = 20", content, count=1)
        else:
            new_body = content.rstrip() + "\ni:Ts/NumberOfHistoriesInRun = 20\n"
        new_content = header + new_body

        if self._qt_preview_file is not None:
            self._qt_preview_file.unlink(missing_ok=True)
        preview_path = source_path.with_name(f"{source_path.stem}_qt_preview.txt")
        preview_path.unlink(missing_ok=True)
        try:
            preview_path.write_text(new_content)
        except OSError as exc:
            QMessageBox.critical(
                self, "Write Failed", f"Could not write preview file:\n{exc}"
            )
            return
        self._qt_preview_file = preview_path

        env = os.environ.copy()
        env["TOPAS_G4_DATA_DIR"] = '/Applications/GEANT4/G4DATA'
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/Applications/topas/Frameworks"
        env["QT_LOGGING_RULES"] = "qt.qpa.window=false"
        try:
            self.preview_process = subprocess.Popen(
                [self.topas_path, str(preview_path)],
                cwd=str(preview_path.parent),
                env=env,
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Launch Error", f"Could not start TOPAS preview:\n{exc}"
            )
            self.preview_process = None
            return

        self._console_sig.emit(
            f"=== Preview Launched (PID {self.preview_process.pid}) ===\n"
            f"Preview file: {preview_path}\n"
            f"To close: type 'exit' in the TOPAS command box, or use File → Quit.\n"
            f"{'=' * 60}\n\n"
        )

    def _on_stop_mc(self):
        if self.topas_process and self.topas_process.poll() is None:
            self.topas_process.kill()
            self._console_sig.emit(
                f"\n{'=' * 60}\n=== Simulation Stopped by User ===\n"
            )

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
        self._btn_preview.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._cleanup_phsp_temp()
        if rc == 0:
            self._console_sig.emit(
                f"\n{'=' * 60}\n=== Simulation Completed Successfully ===\n{'=' * 60}\n"
            )
        elif rc not in (-9, -15):  # user kills
            self._console_sig.emit(
                f"\n{'=' * 60}\n=== Simulation Failed (exit {rc}) ===\n{'=' * 60}\n"
            )

    # ── Aperture injection ────────────────────────────────────────────────

    def _apply_aperture(self, aperture_path):
        if not os.path.exists(aperture_path):
            QMessageBox.warning(self, "Invalid Aperture", "Aperture file not found.")
            return
        target = self._active_param_path()
        if not target or not os.path.exists(target):
            if self.beam_source_mode == "phsp":
                QMessageBox.information(
                    self,
                    "Template Required",
                    "Select a TOPAS template before loading an aperture.",
                )
            else:
                QMessageBox.information(
                    self,
                    "Parameter File Required",
                    "Select a TOPAS parameter file before loading an aperture.",
                )
            return
        try:
            self._ensure_param_copy()
        except (OSError, RuntimeError):
            return
        try:
            _, radius_cm = self._validate_aperture(aperture_path)
        except ValueError as exc:
            QMessageBox.critical(
                self, "Invalid Aperture", f"Aperture file appears invalid:\n{exc}"
            )
            return
        self.aperture_radius_cm = radius_cm
        try:
            names = self._inject_aperture(aperture_path)
        except RuntimeError as exc:
            QMessageBox.critical(self, "Insertion Failed", str(exc))
            return
        except OSError as exc:
            QMessageBox.critical(
                self, "File Error", f"Could not update parameter file:\n{exc}"
            )
            return
        msg = (
            f"Aperture '{Path(aperture_path).name}' applied to "
            f"{len(names)} TsAperture component(s): {', '.join(names)}."
        )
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
                    raise ValueError(
                        f"Invalid coordinate on line {read + 2}: {line.strip()}"
                    )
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
        # Templates are never copied — the rendered run-file is the scratch copy.
        if self.beam_source_mode == "phsp":
            return
        if not self.parameter_file:
            return
        base, ext = os.path.splitext(self.parameter_file)
        if base.endswith("_aperture"):
            return
        new_path = base + "_aperture" + ext
        try:
            shutil.copyfile(self.parameter_file, new_path)
        except OSError as exc:
            QMessageBox.critical(
                self, "Copy Failed", f"Could not copy parameter file:\n{exc}"
            )
            raise
        self.parameter_file = new_path
        self._cfg["parameter_file"] = new_path
        self._save_cfg()
        self._update_labels()

    def _inject_aperture(self, aperture_path):
        """Update every TsAperture component in the .params to reference
        ``aperture_path``. Returns the list of component names touched.

        TOPAS docs: TsAperture takes ``InputFile`` (path) +
        ``FileFormat = "XYCoordinates"`` (first line = N, then N lines of
        ``x,y`` in millimeters).

        Patient translation (TransX/Y/Z) is always written from the Patient
        Position spinboxes so aperture injection and manual positioning stay
        in sync.
        """
        target = self._active_param_path()
        with open(target, encoding="utf-8") as f:
            content = f.read()
        names = re.findall(r's:Ge/(\w+)/Type\s*=\s*"TsAperture"', content)
        if not names:
            raise RuntimeError(
                "No TsAperture components found in parameter file. "
                'The beam model must define at least one s:Ge/<Name>/Type = "TsAperture".'
            )
        rel = self._relative_to_param(aperture_path)
        for name in names:
            content = _set_topas(content, f"s:Ge/{name}/InputFile", f'"{rel}"')
            content = _set_topas(content, f"s:Ge/{name}/FileFormat", '"XYCoordinates"')
        dx = self._trans_x_spin.value()
        dy = self._trans_y_spin.value()
        dz = self._trans_z_spin.value()
        content = _set_topas(content, "d:Ge/Patient/TransX", f"{dx:.4f} cm")
        content = _set_topas(content, "d:Ge/Patient/TransY", f"{dy:.4f} cm")
        content = _set_topas(content, "d:Ge/Patient/TransZ", f"{dz:.4f} cm")
        self._console_sig.emit(
            f"  [Patient position] TransX={dx:.4f} cm, TransY={dy:.4f} cm, "
            f"TransZ={dz:.4f} cm (written to {os.path.basename(target)})\n"
        )
        backup = target + ".bak"
        if not os.path.exists(backup):
            shutil.copyfile(target, backup)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
        return names

    def _relative_to_param(self, path):
        target = self._active_param_path()
        param_dir = os.path.dirname(target) if target else os.getcwd()
        param_dir = param_dir or os.getcwd()
        try:
            rel = os.path.relpath(os.path.abspath(path), param_dir)
        except ValueError:
            return os.path.abspath(path).replace("\\", "/")
        return rel.replace("\\", "/")

    # ── DICOM directory update ────────────────────────────────────────────

    def _update_dicom_directory(self, param_path=None):
        """Export the orientation-corrected CT as DICOM and point TOPAS at it.

        The aperture was designed from the CT viewer's current orientation
        (F/G/N). We save that orientation to a DICOM series so TOPAS loads
        the same geometry the collimator used, then zero out the patient
        rotation parameters (orientation is now baked into the DICOM files).
        """
        ct = self.app.ct_panel
        if not getattr(ct, "image", None):
            QMessageBox.warning(
                self, "CT Required", "Load a CT series in the CT Viewer first."
            )
            return False
        target = param_path or self.parameter_file
        if not target or not os.path.exists(target):
            return False

        import numpy as np

        is_identity = (
            np.allclose(ct.F, [1, 0, 0])
            and np.allclose(ct.G, [0, 1, 0])
            and np.allclose(ct.N, [0, 0, 1])
        )

        if is_identity:
            dicom_path = getattr(ct, "dicom_series_path", None)
            if not dicom_path or not os.path.isdir(dicom_path):
                QMessageBox.warning(
                    self,
                    "CT Required",
                    "No DICOM series path found. Load a DICOM CT first.",
                )
                return False
            dicom_dir = dicom_path
            clear_rot = False
            self._console_sig.emit("Orientation unchanged — using original DICOM.\n\n")
        else:
            param_dir = os.path.dirname(target) or os.getcwd()
            dicom_dir = os.path.join(param_dir, "dicom_export")
            try:
                self._console_sig.emit(
                    f"Exporting orientation-corrected DICOM to {dicom_dir}/ ...\n"
                )
                from utils import save_dicom

                save_dicom(
                    ct.image, ct.F, ct.G, ct.N, dicom_dir, getattr(ct, "reader", None)
                )
            except Exception as exc:
                QMessageBox.critical(
                    self, "Export Failed", f"Could not write reoriented DICOM:\n{exc}"
                )
                return False
            clear_rot = True

        try:
            rel = self._relative_to_param(dicom_dir)
            with open(target, encoding="utf-8") as f:
                content = f.read()
            content = _set_topas(content, "s:Ge/Patient/DicomDirectory", f'"{rel}"')
            if clear_rot:
                # Orientation baked into exported DICOM — no additional rotation needed.
                for ax in ("X", "Y", "Z"):
                    content = _set_topas(content, f"d:Ge/Patient/Rot{ax}", "0. deg")
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            self._console_sig.emit(f"Updated DICOM directory: {rel}\n\n")
            return True
        except Exception as exc:
            QMessageBox.critical(
                self, "Error", f"Failed to update parameter file:\n{exc}"
            )
            return False

    def _update_output_filenames(self, param_path=None):
        target = param_path or self.parameter_file
        if not target or not os.path.exists(target):
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            with open(target, encoding="utf-8") as f:
                content = f.read()
            content = re.sub(
                r'(s:Sc/\w+/OutputFile\s*=\s*")[^"]*(")',
                lambda m: f"{m.group(1)}dose_{ts}{m.group(2)}",
                content,
            )
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            self._console_sig.emit(f"Output files will use timestamp: {ts}\n\n")
        except Exception as exc:
            self._console_sig.emit(
                f"Warning: could not update output filenames: {exc}\n"
            )
