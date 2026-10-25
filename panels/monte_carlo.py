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
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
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

    _PROJECT_ROOT = Path(__file__).resolve().parent.parent

    _DEFAULT_TEMPLATE = (
        _PROJECT_ROOT / "data" / "topas_templates" / "phsp_template_default.txt"
    )

    def __init__(self, app):
        # Init state before _build() runs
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
        # Session-scoped: True once an aperture was handed to this panel
        # (Collimator → "Send to Monte Carlo →"). Drives the MC tab's ready
        # check, so a stale path in the config never pre-greens the tab.
        self.aperture_sent = False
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
        self._ap_library = []          # .ap paths found in the library folder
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

        # ---- TOPAS executable (one-time setup, above the numbered steps) ----
        exe_row = QHBoxLayout()
        exe_row.addWidget(QLabel("TOPAS executable"))
        exe_row.addStretch()
        self._btn_topas = QPushButton("Select…")
        self._btn_topas.setMaximumWidth(90)
        self._btn_topas.clicked.connect(self._on_select_topas)
        exe_row.addWidget(self._btn_topas)
        sb.addLayout(exe_row)
        self._lbl_topas = QLabel("None selected")
        self._lbl_topas.setWordWrap(True)
        self._lbl_topas.setObjectName("mutedLabel")
        sb.addWidget(self._lbl_topas)

        # ── 1 · TOPAS template ──────────────────────────────────────────────
        _, s1 = self._collapsible_section("1 · TOPAS Template", sb, expanded=True)
        s1.addWidget(QLabel(
            "The template is read only — every run writes a new file next to it."
        ))

        self._rb_phsp_mode = QRadioButton("Template + phase space source")
        self._rb_param_mode = QRadioButton("Self-contained parameter file")
        self._beam_source_group = QButtonGroup(self)
        self._beam_source_group.addButton(self._rb_param_mode, 0)
        self._beam_source_group.addButton(self._rb_phsp_mode, 1)
        self._beam_source_group.setExclusive(True)
        s1.addWidget(self._rb_phsp_mode)
        s1.addWidget(self._rb_param_mode)
        self._rb_param_mode.toggled.connect(self._on_beam_source_changed)

        # Phase-space mode → template_file; parameter mode → parameter_file.
        self._phsp_template_widget = QWidget()
        tpl = QVBoxLayout(self._phsp_template_widget)
        tpl.setContentsMargins(0, 0, 0, 0)
        tpl.setSpacing(4)
        self._btn_template = QPushButton("Load Template…")
        self._btn_template.clicked.connect(self._on_select_template)
        tpl.addWidget(self._btn_template)
        self._lbl_template = QLabel("None selected")
        self._lbl_template.setWordWrap(True)
        tpl.addWidget(self._lbl_template)
        s1.addWidget(self._phsp_template_widget)

        self._param_mode_widget = QWidget()
        pml = QVBoxLayout(self._param_mode_widget)
        pml.setContentsMargins(0, 0, 0, 0)
        pml.setSpacing(4)
        self._btn_param = QPushButton("Load Parameter File…")
        self._btn_param.clicked.connect(self._on_select_param)
        pml.addWidget(self._btn_param)
        self._lbl_param = QLabel("None selected")
        self._lbl_param.setWordWrap(True)
        pml.addWidget(self._lbl_param)
        s1.addWidget(self._param_mode_widget)

        self._btn_edit_param = QPushButton("Open in Editor")
        self._btn_edit_param.setToolTip(
            "Open the loaded file in your text editor. FLASH TPS never "
            "modifies it — edits here are yours alone."
        )
        self._btn_edit_param.setEnabled(False)
        self._btn_edit_param.clicked.connect(self._on_edit_param)
        s1.addWidget(self._btn_edit_param)

        # ── 2 · Phase space ─────────────────────────────────────────────────
        self._phsp_section_body, s2 = self._collapsible_section(
            "2 · Phase Space", sb, expanded=True
        )
        self._btn_phsp = QPushButton("Load Phase Space (.phsp)…")
        self._btn_phsp.clicked.connect(self._on_select_phsp)
        s2.addWidget(self._btn_phsp)
        self._lbl_phsp = QLabel("None selected")
        self._lbl_phsp.setWordWrap(True)
        s2.addWidget(self._lbl_phsp)
        # No histories picker — the run uses self.num_histories (persisted
        # default 1e6), substituted into the template's HISTORIES placeholder.

        # ── 3 · Aperture ────────────────────────────────────────────────────
        _, s3 = self._collapsible_section("3 · Aperture", sb, expanded=True)

        lib_row = QHBoxLayout()
        lib_row.addWidget(QLabel("Library:"))
        lib_row.addStretch()
        self._btn_ap_dir = QPushButton("Folder…")
        self._btn_ap_dir.setMaximumWidth(90)
        self._btn_ap_dir.setToolTip(
            "Choose the folder scanned for .ap aperture files."
        )
        self._btn_ap_dir.clicked.connect(self._on_choose_aperture_dir)
        lib_row.addWidget(self._btn_ap_dir)
        s3.addLayout(lib_row)

        self._cb_premade = QComboBox()
        self._cb_premade.setToolTip(
            "Aperture files (*.ap) found in the library folder."
        )
        self._cb_premade.currentIndexChanged.connect(self._on_premade_changed)
        s3.addWidget(self._cb_premade)

        self._btn_load_ec = QPushButton("Load .ap File…")
        self._btn_load_ec.clicked.connect(self._on_load_ec)
        s3.addWidget(self._btn_load_ec)

        self._lbl_aperture = QLabel("No aperture loaded")
        self._lbl_aperture.setWordWrap(True)
        s3.addWidget(self._lbl_aperture)

        self._lbl_ap_dir = QLabel("")
        self._lbl_ap_dir.setWordWrap(True)
        self._lbl_ap_dir.setObjectName("mutedLabel")
        s3.addWidget(self._lbl_ap_dir)

        # ── 4 · Patient position (optional) ─────────────────────────────────
        _, s4 = self._collapsible_section(
            "4 · Patient Position  (optional)", sb
        )
        self._apply_pos_cb = QCheckBox("Override the template's patient position")
        self._apply_pos_cb.setToolTip(
            "Off (default): the run file keeps whatever Ge/Patient/Trans* the "
            "template defines.\nOn: the values below are written into the "
            "generated run file instead."
        )
        self._apply_pos_cb.toggled.connect(self._on_apply_position_toggled)
        s4.addWidget(self._apply_pos_cb)

        pos_form_widget = QWidget()
        pos_form = QFormLayout(pos_form_widget)
        pos_form.setContentsMargins(0, 0, 0, 0)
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
        pos_form.addRow("TransX (cm):", self._trans_x_spin)
        pos_form.addRow("TransY (cm):", self._trans_y_spin)
        self._trans_x_spin.valueChanged.connect(self._on_trans_changed)
        self._trans_y_spin.valueChanged.connect(self._on_trans_changed)
        self._trans_z_spin.valueChanged.connect(self._on_trans_changed)
        self._pos_form_widget = pos_form_widget
        s4.addWidget(pos_form_widget)

        self._lbl_pos_state = QLabel("")
        self._lbl_pos_state.setWordWrap(True)
        self._lbl_pos_state.setObjectName("mutedLabel")
        s4.addWidget(self._lbl_pos_state)

        # ── 5 · Preview geometry (optional) ─────────────────────────────────
        _, s5 = self._collapsible_section(
            "5 · Preview Geometry  (optional)", sb, expanded=True
        )
        self._btn_preview = QPushButton("Preview Geometry (Qt)")
        self._btn_preview.setToolTip(
            "Build a preview file (20 histories, Qt viewer) and launch TOPAS "
            "on it so you can eyeball geometry, beam and aperture."
        )
        self._btn_preview.clicked.connect(self._on_preview_geometry)
        s5.addWidget(self._btn_preview)

        # ── 6 · Run ─────────────────────────────────────────────────────────
        _, s6 = self._collapsible_section("6 · Run", sb, expanded=True)
        self._btn_run = QPushButton("Run TOPAS")
        self._btn_run.setObjectName("primaryButton")
        self._btn_run.clicked.connect(self._on_run_mc)
        s6.addWidget(self._btn_run)
        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop_mc)
        s6.addWidget(self._btn_stop)
        self._lbl_run_state = QLabel("")
        self._lbl_run_state.setWordWrap(True)
        self._lbl_run_state.setObjectName("mutedLabel")
        s6.addWidget(self._lbl_run_state)

        sb.addStretch()

        # Apply persisted beam-source mode (radio state + section visibility)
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

        # Draggable split; sidebar width is shared with every other tab.
        main_layout.addWidget(
            self._make_sidebar_splitter(self.console_output, scroll)
        )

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
        # "Open in Editor" targets whichever file is active for this mode.
        active = self._active_param_path()
        self._btn_edit_param.setEnabled(bool(active and os.path.exists(active)))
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
            self._refresh_run_state()
            QMessageBox.information(
                self, "Parameter File Selected", f"Selected: {Path(path).name}"
            )

    def _on_edit_param(self):
        target = self._active_param_path()
        if not target or not os.path.exists(target):
            QMessageBox.warning(
                self, "File Missing", "The loaded file is gone. Please re-select."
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

    # ── Aperture library (directory scan) ─────────────────────────────────

    def _aperture_library_dir(self):
        """Folder scanned for .ap files.

        Order: the folder the user picked (persisted), else the bundled
        ``data/apertures_templates``, else the project root — whichever is the
        first that exists. Never returns a path that isn't there, so the combo
        can always say something useful.
        """
        candidates = [
            self._cfg.get("aperture_dir") or "",
            str(self._PROJECT_ROOT / "data" / "apertures_templates"),
            str(self._PROJECT_ROOT),
        ]
        for c in candidates:
            if c and os.path.isdir(c):
                return c
        return str(self._PROJECT_ROOT)

    def _refresh_aperture_library(self):
        """Repopulate the aperture combo by scanning the library folder.

        The old build hard-coded six filenames under data/apertures_templates
        that don't ship with the app, so every pick raised "Premade Missing".
        Scanning means whatever .ap files are actually present show up —
        including ones the Collimator tab exported.
        """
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
            self._cb_premade.addItem(f"— {len(files)} aperture(s) found —")
            for f in files:
                self._cb_premade.addItem(Path(f).stem.replace("_", " "))
        else:
            self._cb_premade.addItem("— no .ap files in this folder —")
        self._cb_premade.setEnabled(bool(files))
        self._cb_premade.setCurrentIndex(0)
        self._cb_premade.blockSignals(False)
        self._lbl_ap_dir.setText(f"Library: {folder}")

    def _on_choose_aperture_dir(self):
        start = self._aperture_library_dir()
        folder = QFileDialog.getExistingDirectory(
            self, "Aperture library folder", start
        )
        if not folder:
            return
        self._cfg["aperture_dir"] = folder
        self._save_cfg()
        self._refresh_aperture_library()
        if not getattr(self, "_ap_library", []):
            QMessageBox.information(
                self, "No Apertures",
                f"No .ap files found in:\n{folder}\n\n"
                "Export one from the Collimator tab, or pick another folder."
            )

    def _on_premade_changed(self, idx):
        # Index 0 is the header row.
        library = getattr(self, "_ap_library", [])
        if idx <= 0 or idx > len(library):
            return
        path = library[idx - 1]
        if not os.path.exists(path):
            QMessageBox.warning(
                self, "Aperture Missing",
                f"This file has disappeared since the folder was scanned:\n{path}"
            )
            self._refresh_aperture_library()
            return
        self.set_aperture_file(path)

    # ── Beam-source mode (Parameter File ↔ Phase Space) ───────────────────

    def _apply_beam_source_visibility(self):
        """Show the widgets that belong to the active beam-source mode."""
        is_phsp = self.beam_source_mode == "phsp"
        self._param_mode_widget.setVisible(not is_phsp)
        self._phsp_template_widget.setVisible(is_phsp)
        # Step 2 only applies to a phase-space source.
        body = self._phsp_section_body
        body.setVisible(is_phsp and body._section_btn.isChecked())
        body._section_btn.setVisible(is_phsp)

    def _on_beam_source_changed(self, _checked=None):
        if self._rb_param_mode.isChecked():
            self.beam_source_mode = "param"
        else:
            self.beam_source_mode = "phsp"
            # Auto-load bundled default template on first switch to phsp mode
            if not self.template_file and self._DEFAULT_TEMPLATE.exists():
                self.template_file = str(self._DEFAULT_TEMPLATE)
                self._cfg["template_file"] = self.template_file
                self._update_labels()
        self._apply_beam_source_visibility()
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
            self._refresh_run_state()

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
            self._refresh_run_state()

    def _on_trans_changed(self):
        self._cfg["trans_x"] = self._trans_x_spin.value()
        self._cfg["trans_y"] = self._trans_y_spin.value()
        self._cfg["trans_z"] = self._trans_z_spin.value()
        self._save_cfg()
        self._refresh_position_state()

    # ── Patient position (step 4, optional override) ──────────────────────
    #
    # Off by default: the generated run file inherits whatever
    # Ge/Patient/Trans* the template declares. Only when the user ticks the
    # override box are the spinbox values substituted — and even then it is
    # the *generated* file that changes, never the template.

    def _apply_position_requested(self):
        return bool(getattr(self, "_apply_pos_cb", None)
                    and self._apply_pos_cb.isChecked())

    def _on_apply_position_toggled(self, checked):
        self._pos_form_widget.setEnabled(checked)
        self._cfg["apply_position"] = bool(checked)
        self._save_cfg()
        self._refresh_position_state()

    def _refresh_position_state(self):
        """Caption for step 4 + Run/Preview availability."""
        if not hasattr(self, "_lbl_pos_state") or not hasattr(self, "_btn_run"):
            return
        if self._apply_position_requested():
            self._lbl_pos_state.setText(
                f"Run file will use TransX = {self._trans_x_spin.value():.2f} cm, "
                f"TransY = {self._trans_y_spin.value():.2f} cm."
            )
        else:
            self._lbl_pos_state.setText(
                "Using the patient position from the loaded template."
            )
        self._refresh_run_state()

    def _refresh_run_state(self):
        """Enable Run/Preview once a template is loaded and nothing is running."""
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
                msg = "TOPAS is running…"
            elif not target or not os.path.exists(target):
                msg = "Load a TOPAS template in step 1."
            elif self.beam_source_mode == "phsp" and not (
                self.phsp_file and os.path.exists(self.phsp_file)
            ):
                msg = "Load a phase space file in step 2."
            else:
                msg = (f"Ready — a new run file will be written next to "
                       f"{Path(target).name}.")
            self._lbl_run_state.setText(msg)

    def set_aperture_file(self, path, silent=False):
        """Public entry point: register a .ap path and persist it.

        **Nothing is written into the TOPAS parameter file / template here.**
        The aperture is validated and remembered; it is injected — together
        with the Patient Position spinbox values — when the user clicks
        "Confirm Patient Position". That way editing the position after
        loading an aperture can never leave a stale file on disk.

        ``silent=True`` routes status messages to the console + status bar
        instead of a modal dialog — used by the Collimator hand-off, which
        just wants to land the user on this tab.
        """
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        self._save_cfg()
        self.aperture_sent = True
        self._update_labels()

        # Validate early so a bad file is caught at load time, but don't touch
        # the parameter file — that waits for the position confirmation.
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
                f"'{Path(path).name}' is ready — it will be written into the "
                "generated run file when you preview or run.",
                silent,
            )
        self._refresh_run_state()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _notify(self, title, message, silent, level="info"):
        """Modal dialog normally; console + status-bar line when ``silent``."""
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

    def _cleanup_phsp_temp(self):
        # Generated run files are kept (they document what was simulated);
        # this hook remains so older call sites stay valid.
        self._phsp_temp_run_file = None

    # ── Run-file composition (the template itself is never modified) ──────
    #
    # Every launch renders a *new* file next to the template:
    #   <stem>_run_<timestamp>.txt   — full simulation
    #   <stem>_preview.txt           — 20-history Qt geometry preview
    # All substitutions happen on the in-memory string, so the file the user
    # loaded in step 1 is only ever read.

    def _compose_topas_text(self, preview=False):
        """Render the template into run-ready TOPAS text, or None on error."""
        source = self._active_param_path()
        if not source or not os.path.exists(source):
            QMessageBox.warning(
                self, "Template Required",
                "Load a TOPAS template (step 1) before building a run file."
            )
            return None
        try:
            content = Path(source).read_text()
        except OSError as exc:
            QMessageBox.critical(self, "Read Failed", f"Could not read:\n{exc}")
            return None

        # --- 2 · phase space source -------------------------------------
        if self.beam_source_mode == "phsp":
            if not self.phsp_file or not os.path.exists(self.phsp_file):
                QMessageBox.warning(
                    self, "Phase Space Required",
                    "Load a phase space file (step 2) first."
                )
                return None
            phsp_stem = os.path.splitext(os.path.abspath(self.phsp_file))[0]
            block = (
                's:So/PhaseSpaceSource/Component = "World"\n'
                's:So/PhaseSpaceSource/Type = "PhaseSpace"\n'
                f's:So/PhaseSpaceSource/PhaseSpaceFileName = "{phsp_stem}"\n'
                'b:So/PhaseSpaceSource/EnableUncertaintyScoring = "true"'
            )
            hist = (f"i:So/PhaseSpaceSource/NumberOfHistoriesInRun = "
                    f"{int(self.num_histories)}")
            content, n_phsp = re.subn(
                r"^[ \t]*#[ \t]*PHASESPACE_FILE_PLACEHOLDER[ \t]*$",
                block.replace("\\", "\\\\"), content, flags=re.MULTILINE
            )
            content, n_hist = re.subn(
                r"^[ \t]*#[ \t]*HISTORIES_PLACEHOLDER[ \t]*$",
                hist, content, flags=re.MULTILINE
            )
            if not n_phsp:
                # No placeholder — set the keys directly so any template works.
                content = _set_topas(
                    content, "s:So/PhaseSpaceSource/PhaseSpaceFileName",
                    f'"{phsp_stem}"'
                )
            if not n_hist:
                content = _set_topas(
                    content, "i:So/PhaseSpaceSource/NumberOfHistoriesInRun",
                    str(int(self.num_histories))
                )

        # --- 3 · aperture -----------------------------------------------
        if self.aperture_file and os.path.exists(self.aperture_file):
            names = re.findall(r's:Ge/(\w+)/Type\s*=\s*"TsAperture"', content)
            if names:
                # Absolute path: the generated file may sit anywhere.
                ap = os.path.abspath(self.aperture_file).replace("\\", "/")
                for name in names:
                    content = _set_topas(
                        content, f"s:Ge/{name}/InputFile", f'"{ap}"')
                    content = _set_topas(
                        content, f"s:Ge/{name}/FileFormat", '"XYCoordinates"')
                self._console_sig.emit(
                    f"  [Aperture] {Path(self.aperture_file).name} → "
                    f"{', '.join(names)}\n"
                )
            else:
                self._console_sig.emit(
                    "  [Aperture] template declares no TsAperture component — "
                    "aperture not applied.\n"
                )

        # --- 4 · patient position (only when explicitly requested) -------
        if self._apply_position_requested():
            dx = self._trans_x_spin.value()
            dy = self._trans_y_spin.value()
            content = _set_topas(content, "d:Ge/Patient/TransX", f"{dx:.4f} cm")
            content = _set_topas(content, "d:Ge/Patient/TransY", f"{dy:.4f} cm")
            self._console_sig.emit(
                f"  [Patient position] override TransX={dx:.4f} cm, "
                f"TransY={dy:.4f} cm\n"
            )
        else:
            self._console_sig.emit(
                "  [Patient position] using the template's own values\n"
            )

        # --- CT geometry + output names ---------------------------------
        content = self._apply_dicom_directory(content, os.path.dirname(source))
        if content is None:
            return None
        if preview:
            content = self._apply_preview_settings(content)
        else:
            content = self._apply_output_names(content)
        return content

    def _write_generated(self, content, suffix):
        """Write composed text next to the template. Returns the path or None."""
        source = Path(self._active_param_path())
        out = source.with_name(f"{source.stem}{suffix}")
        try:
            out.write_text(content)
        except OSError as exc:
            QMessageBox.critical(
                self, "Write Failed", f"Could not write run file:\n{exc}"
            )
            return None
        return out

    def _apply_preview_settings(self, content):
        """Qt visualizer + 20 histories, for the geometry preview file."""
        uncomment_re = re.compile(
            r"^[ \t]*#[ \t]?(.*?(?:Gr/|Ts/UseQt|Ts/PauseBeforeQuit).*)$",
            re.MULTILINE,
        )
        content = uncomment_re.sub(r"\1", content)
        content = _set_topas(content, "i:Ts/NumberOfThreads", "1")
        content = _set_topas(
            content, "sv:Ph/Default/Modules", '1 "g4em-standard_opt3"')
        content = _set_topas(content, "b:Ge/CheckForUnusedComponents", '"False"')

        prepend = []
        if not re.search(r"^\s*b?:?\s*Ts/UseQt\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/UseQt = "True"')
        if not re.search(r"^\s*b?:?\s*Ts/PauseBeforeQuit\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/PauseBeforeQuit = "True"')
        if not re.search(r"^\s*s:\s*Gr/\S+/Type\s*=", content, re.MULTILINE):
            prepend += [
                's:Gr/QtPreview/Type             = "OpenGL"',
                'i:Gr/QtPreview/WindowSizeX      = 1024',
                'i:Gr/QtPreview/WindowSizeY      = 768',
                'b:Gr/QtPreview/IncludeAxes      = "True"',
                'dc:GrQtPreviewA/Theta            = 90 deg',
                'dc:GrQtPreviewA/Phi              = 0 deg',
                'd:Gr/QtPreview/PerspectiveAngle = 0 deg',
                's:Gr/QtPreview/Projection       = "Perspective"',
                'u:Gr/QtPreview/Zoom             = 50',
                'd:Gr/QtPreview/AxesSize = 30 cm',
            ]
        header = ("\n".join(prepend) + "\n") if prepend else ""

        pattern = re.compile(
            r"^\s*i:[^\s=]*?/NumberOfHistoriesInRun\s*=.*$", re.MULTILINE)
        if pattern.search(content):
            content = pattern.sub(
                "i:Ts/NumberOfHistoriesInRun = 20", content, count=1)
        else:
            content = content.rstrip() + "\ni:Ts/NumberOfHistoriesInRun = 20\n"
        return header + content

    def _apply_output_names(self, content):
        """Timestamp the scorer output so successive runs don't overwrite."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        content = re.sub(
            r'(s:Sc/\w+/OutputFile\s*=\s*")[^"]*(")',
            lambda m: f"{m.group(1)}dose_{ts}{m.group(2)}",
            content,
        )
        self._last_output_ts = ts
        self._console_sig.emit(f"  [Output] files tagged {ts}\n")
        return content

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

        self.console_output.clear()
        self._console_sig.emit("Building run file from the template…\n")
        content = self._compose_topas_text(preview=False)
        if content is None:
            return
        stamp = getattr(self, "_last_output_ts", None) or \
            datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self._write_generated(content, f"_run_{stamp}.txt")
        if out is None:
            return
        param_for_run = str(out)
        self._phsp_temp_run_file = None

        env = os.environ.copy()
        env["TOPAS_G4_DATA_DIR"] = '/Applications/GEANT4/G4DATA'
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/Applications/topas/Frameworks"
        param_dir = os.path.dirname(param_for_run) or os.getcwd()
        # Remembered so _on_sim_finished can find the dose output and feed
        # it back into the CT viewer for plan review.
        self._run_dir = param_dir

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
            f"Run file:  {Path(param_for_run).name}  (generated — the "
            f"template is untouched)\n"
            f"Directory: {param_dir}\n{'=' * 60}\n\n"
        )
        self._refresh_run_state()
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

        self._console_sig.emit("Building preview file from the template…\n")
        content = self._compose_topas_text(preview=True)
        if content is None:
            return
        preview_path = self._write_generated(content, "_preview.txt")
        if preview_path is None:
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
        self._refresh_run_state()      # re-enables Preview / Run
        self._cleanup_phsp_temp()
        if rc == 0:
            self._console_sig.emit(
                f"\n{'=' * 60}\n=== Simulation Completed Successfully ===\n{'=' * 60}\n"
            )
            self._offer_dose_feedback()
        elif rc not in (-9, -15):  # user kills
            self._console_sig.emit(
                f"\n{'=' * 60}\n=== Simulation Failed (exit {rc}) ===\n{'=' * 60}\n"
            )

    def _offer_dose_feedback(self):
        """Find the simulation's DICOM dose output and offer to load it back
        into the CT viewer, closing the plan → review loop:

            dose wash / isodose in CT tab → set normalization (section 5)
            → DVH / DRVH tab for plan evaluation.
        """
        import glob

        run_dir = getattr(self, "_run_dir", None)
        ts = getattr(self, "_last_output_ts", None)
        if not run_dir or not os.path.isdir(run_dir):
            return

        if ts:
            pattern = os.path.join(run_dir, "**", f"*{ts}*.dcm")
        else:
            pattern = os.path.join(run_dir, "**", "dose_*.dcm")
        candidates = sorted(
            glob.glob(pattern, recursive=True),
            key=os.path.getmtime, reverse=True,
        )
        if not candidates:
            other = glob.glob(os.path.join(run_dir, f"*{ts}*")) if ts else []
            if other:
                self._console_sig.emit(
                    "Output files:\n"
                    + "\n".join(f"  {p}" for p in other)
                    + "\n(No DICOM dose found to auto-load — if your scorer "
                    "writes csv/binary, convert or load manually.)\n"
                )
            return

        dose_path = candidates[0]
        reply = QMessageBox.question(
            self, "Simulation Complete",
            "Load the simulated dose into the CT viewer to review the plan?\n\n"
            f"{Path(dose_path).name}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            self._console_sig.emit(
                f"Dose output ready: {dose_path}\n"
                "(Load it later via the CT tab → 1 · Load Data → Load RTDose.)\n"
            )
            return

        ct = self.app.ct_panel
        # _on_load_rtdose_path also pushes the dose into the DVH tab and
        # re-runs tab readiness, so DVH is computed and green from here on.
        try:
            ct._on_load_rtdose_path(dose_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Dose Load Failed", f"Could not load dose:\n{exc}"
            )
            return

        self.app.recents.add("dose", dose_path)

        # Show the plan immediately: color wash on, normalization section
        # opened so the user's next step (reference point) is in view.
        try:
            ct.dose_display_combo.setCurrentText("Color wash")
        except Exception:
            pass
        dn = getattr(ct, "_dn_section_body", None)
        if dn is not None and hasattr(dn, "_section_btn"):
            dn._section_btn.setChecked(True)

        self.app.navigate_to("ct")
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        self.app.statusBar().showMessage(
            "Dose loaded into the CT viewer and the DVH tab — set the "
            "reference point / prescription in '5 · Dose Normalization', "
            "then open the DVH tab to evaluate the plan."
        )

    # ── Aperture validation ───────────────────────────────────────────────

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


    # ── DICOM directory update ────────────────────────────────────────────

    def _apply_dicom_directory(self, content, out_dir):
        """Point the composed text at the CT geometry. Returns text or None.

        The aperture was designed from the CT viewer's current orientation
        (F/G/N). When that differs from identity we export a reoriented DICOM
        series next to the run file so TOPAS loads exactly the geometry the
        collimator used, and zero the patient rotations (now baked into the
        exported slices). Purely in memory — the caller writes the result.
        """
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            # No CT loaded: leave whatever the template declares.
            self._console_sig.emit(
                "  [CT] no CT loaded — keeping the template's DicomDirectory\n"
            )
            return content

        import numpy as np

        is_identity = (
            np.allclose(ct.F, [1, 0, 0])
            and np.allclose(ct.G, [0, 1, 0])
            and np.allclose(ct.N, [0, 0, 1])
        )

        if is_identity:
            dicom_dir = getattr(ct, "dicom_series_path", None)
            if not dicom_dir or not os.path.isdir(dicom_dir):
                self._console_sig.emit(
                    "  [CT] no DICOM folder — keeping the template's "
                    "DicomDirectory\n"
                )
                return content
            clear_rot = False
            self._console_sig.emit(
                "  [CT] orientation unchanged — using the original DICOM\n")
        else:
            dicom_dir = os.path.join(out_dir or os.getcwd(), "dicom_export")
            try:
                self._console_sig.emit(
                    f"  [CT] exporting reoriented DICOM → {dicom_dir}/\n")
                from utils import save_dicom

                save_dicom(ct.image, ct.F, ct.G, ct.N, dicom_dir,
                           getattr(ct, "reader", None))
            except Exception as exc:
                QMessageBox.critical(
                    self, "Export Failed",
                    f"Could not write reoriented DICOM:\n{exc}"
                )
                return None
            clear_rot = True

        rel = os.path.abspath(dicom_dir).replace("\\", "/")
        content = _set_topas(content, "s:Ge/Patient/DicomDirectory", f'"{rel}"')
        if clear_rot:
            for ax in ("X", "Y", "Z"):
                content = _set_topas(content, f"d:Ge/Patient/Rot{ax}", "0. deg")
        return content
