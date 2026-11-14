"""Monte Carlo panel — TOPAS simulation configuration, execution, and console output.

Composes run-ready and Qt-preview TOPAS parameter files next to the user's
loaded template without modifying the template itself, inspects phase-space
``.header`` metadata to configure ``PhaseSpaceMultipleUse`` automatically,
provides a live pre-flight readiness summary and run-file inspector, streams
TOPAS stdout in high-speed batched chunks to a monospace console with live
progress parsing, and feeds simulated DICOM RT Dose back into the CT and DVH
tabs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from datetime import datetime
import glob
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from panels.base import BasePanel, NoScrollDoubleSpinBox
import theme


_TOPAS_KEY_RE = re.compile(r"^([sbidu]v?)c?:[ \t]*(.+)$")
_HIST_LINE_RE = re.compile(
    r"^([ \t]*(?:ic?:[ \t]*)?So/[^\s=/]+/NumberOfHistoriesInRun)[ \t]*=[ \t]*([^\n]*)$",
    re.MULTILINE,
)
_HIST_INT_RE = re.compile(
    r"^[ \t]*(?:ic?:[ \t]*)?So/[^\s=/]+/NumberOfHistoriesInRun[ \t]*=[ \t]*(\d+)",
    re.MULTILINE,
)
_THREADS_INT_RE = re.compile(
    r"^[ \t]*ic?:[ \t]*Ts/NumberOfThreads[ \t]*=[ \t]*(\d+)",
    re.MULTILINE,
)
_APERTURE_TYPE_RE = re.compile(
    r'^[ \t]*sc?:[ \t]*Ge/([^\s=/]+)/Type[ \t]*=[ \t]*"TsAperture"',
    re.MULTILINE,
)
_SOURCE_TYPE_RE = re.compile(
    r"^[ \t]*sc?:[ \t]*So/([^\s=/]+)/Type[ \t]*=",
    re.MULTILINE,
)
_STDOUT_HISTORY_RE = re.compile(
    r"(?:\bHistory(?:\s+count)?\s*[:=]?\s*([\d,]+)(?:\s*(?:of|/)\s*([\d,]+))?"
    r"|-->\s*Event\s+([\d,]+)\s+starts)",
    re.IGNORECASE,
)
_STDOUT_RUN_RE = re.compile(
    r"(?:###\s*Run\s+(\d+)\s+starts|\bRun\s*[:=]\s*(\d+)|\bRun\s+(\d+)\s+(?:starts|of\s+\d+|,\s*History))",
    re.IGNORECASE,
)
_PHSP_ORIG_HIST_RE = re.compile(
    r"Number\s+of\s+Original\s+Histories\s*:\s*(\d+)", re.IGNORECASE
)
_PHSP_REACHED_HIST_RE = re.compile(
    r"Number\s+of\s+Original\s+Histories\s+that\s+Reached\s+Phase\s+Space\s*:\s*(\d+)",
    re.IGNORECASE,
)
_PHSP_PARTICLES_RE = re.compile(
    r"Number\s+of\s+Scored\s+Particles\s*:\s*(\d+)", re.IGNORECASE
)


def _set_topas(content: str, key: str, rhs: str) -> str:
    """Replace ``key = ...`` in TOPAS parameter text, or append if absent.

    When ``key`` begins with a TOPAS type prefix (such as ``d:``, ``s:``, ``i:``,
    ``b:``, ``u:``, ``sv:``, or their changeable ``c`` variants ``dc:``, ``sc:``,
    ``ic:``, ``bc:``, ``uc:``, ``svc:``), existing lines using either ``<type>:``
    or ``<type>c:`` are updated in-place while preserving their prefix rather
    than appending a duplicate parameter that would crash TOPAS.
    """
    m_key = _TOPAS_KEY_RE.match(key.strip())
    if m_key:
        base_type, param_name = m_key.group(1), m_key.group(2).strip()
        lhs_pat = re.escape(base_type) + r"c?:[ \t]*" + re.escape(param_name)
    else:
        lhs_pat = r"(?:[sbidu]v?c?:[ \t]*)?" + re.escape(key.strip())

    pattern = re.compile(
        r"^([ \t]*" + lhs_pat + r")[ \t]*=[ \t]*[^\n]*$",
        re.MULTILINE,
    )
    if pattern.search(content):
        return pattern.sub(lambda m: f"{m.group(1)} = {rhs}", content, count=1)
    prefix = content.rstrip() + "\n" if content.strip() else ""
    return f"{prefix}{key.strip()} = {rhs}\n"


def _is_uncertainty_dcm(path: str) -> bool:
    low = Path(path).name.lower()
    return "uncertainty" in low or "stddev" in low


def _set_state_object_name(widget: QWidget, name: str) -> None:
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    if hh > 0:
        return f"{hh:d}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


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
    _flush_wake_sig = Signal()

    _CFG_PATH = Path.home() / ".ct_viewer" / "mc_config.json"
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    _DEFAULT_TEMPLATE = (
        _PROJECT_ROOT / "data" / "topas_templates" / "phsp_template_default.txt"
    )
    _FLUSH_INTERVAL_MS = 30
    _MACOS_DYLD_CANDIDATES = (
        "/Applications/TOPAS/OpenTOPAS-install/lib",
        "/Applications/GEANT4/geant4-install/lib",
    )

    _HISTORIES_PRESETS = (
        ("Default (1e6)", 1_000_000),
        ("Quick (100)", 100),
        ("Fast (1e5)", 100_000),
        ("Fine (1e7)", 10_000_000),
    )

    _THREADS_PRESETS: tuple[tuple[str, int | None], ...] = (
        ("Keep template value", None),
        ("Auto (All Cores)", 0),
        ("1", 1),
        ("4", 4),
        ("8", 8),
        ("16", 16),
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
            "override_histories": False,
            "num_threads": None,
            "beam_source_mode": "param",
            "trans_x": 0.0,
            "trans_y": 0.0,
            "trans_z": 0.0,
        }
        self._load_cfg()

        self.topas_path = self._cfg.get("topas_path", "") or ""
        if not self.topas_path or not os.path.exists(self.topas_path):
            detected = self._detect_topas_executable()
            if detected:
                self.topas_path = detected
                self._cfg["topas_path"] = detected

        self.parameter_file = self._cfg.get("parameter_file", "") or ""
        self.aperture_file = self._cfg.get("aperture_file", "") or ""
        self.aperture_sent = False
        self.aperture_radius_cm = None
        self.topas_process = None
        self.preview_process = None

        self.beam_source_mode = self._cfg.get("beam_source_mode", "param") or "param"
        self.phsp_file = self._cfg.get("phsp_file", "") or ""
        self.template_file = self._cfg.get("template_file", "") or ""
        if not self.template_file and self._DEFAULT_TEMPLATE.exists():
            self.template_file = str(self._DEFAULT_TEMPLATE)
            self._cfg["template_file"] = self.template_file

        self.num_histories = int(
            self._cfg.get("num_histories", 1_000_000) or 1_000_000
        )
        self.override_histories = bool(self._cfg.get("override_histories", False))
        raw_threads = self._cfg.get("num_threads", None)
        self.num_threads: int | None = (
            int(raw_threads) if raw_threads is not None and raw_threads != "" else None
        )

        self._trans_x = float(self._cfg.get("trans_x", 0.0))
        self._trans_y = float(self._cfg.get("trans_y", 0.0))
        self._phsp_temp_run_file = None
        self._qt_preview_file = None
        self._run_dir: str | None = None
        self._last_output_ts: str | None = None
        self._ap_library: list[str] = []
        self._source_meta_cache: tuple[str, float, dict] | None = None
        self._phsp_header_cache: tuple[str, float, dict | None] | None = None

        # High-speed batched stdout streaming & live progress state
        self._stream_lock = threading.Lock()
        self._stream_buf: deque[str] = deque()
        self._immediate_wake_sent = False
        self._last_flush_mono = 0.0
        self._run_status = "Idle"
        self._sim_start_mono: float | None = None
        self._target_histories: int | None = None
        self._current_history = 0
        self._saw_history_line = False
        self._current_run: int | None = None

        super().__init__(app)

        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(self._FLUSH_INTERVAL_MS)
        self._flush_timer.timeout.connect(self._on_run_tick)

        self._console_sig.connect(self._append_console)
        self._flush_wake_sig.connect(self._flush_console_buffer)
        self._sim_done_sig.connect(self._on_sim_finished)
        self._update_labels()
        self._refresh_run_state()

    @classmethod
    def _detect_topas_executable(cls) -> str:
        """Auto-probe standard TOPAS / OpenTOPAS executable locations."""
        which_hit = shutil.which("topas") or ""
        candidates = (
            which_hit,
            str(Path.home() / "shellScripts" / "topas"),
            "/Applications/TOPAS/OpenTOPAS-install/bin/topas",
            "/Applications/topas/bin/topas",
            str(Path.home() / "topas" / "bin" / "topas"),
            "/usr/local/bin/topas",
        )
        for candidate in candidates:
            if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                return candidate
        return ""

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

    def _build(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Left pane: Pre-Flight Summary + Live Progress Bar + Console ──
        left_pane = QWidget()
        left_col = QVBoxLayout(left_pane)
        left_col.setContentsMargins(10, 6, 6, 8)
        left_col.setSpacing(6)

        self._preflight_box = QGroupBox("Pre-Flight Summary")
        self._preflight_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        pf_grid = QGridLayout(self._preflight_box)
        pf_grid.setContentsMargins(8, 6, 8, 6)
        pf_grid.setHorizontalSpacing(12)
        pf_grid.setVerticalSpacing(4)

        pf_specs = (
            (0, 0, "Executable", "_pf_exec"),
            (0, 2, "CT Volume", "_pf_ct"),
            (1, 0, "Mode & Source", "_pf_source"),
            (1, 2, "Aperture", "_pf_aperture"),
            (2, 0, "CAX Alignment", "_pf_cax"),
            (2, 2, "Histories / Threads", "_pf_runtime"),
        )
        for row, col, caption, attr in pf_specs:
            cap_lbl = QLabel(caption)
            cap_lbl.setObjectName("fieldLabel")
            cap_lbl.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
            val_lbl = QLabel("—")
            val_lbl.setObjectName("statusEmpty")
            val_lbl.setMinimumWidth(40)
            val_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            setattr(self, attr, val_lbl)
            pf_grid.addWidget(cap_lbl, row, col)
            pf_grid.addWidget(val_lbl, row, col + 1)
        pf_grid.setColumnStretch(1, 1)
        pf_grid.setColumnStretch(3, 1)
        left_col.addWidget(self._preflight_box)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)

        self._lbl_state_badge = QLabel("Idle")
        self._lbl_state_badge.setObjectName("stepPending")
        self._lbl_state_badge.setAlignment(Qt.AlignCenter)
        self._lbl_state_badge.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        action_row.addWidget(self._lbl_state_badge)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedHeight(18)
        self._progress_bar.setMinimumWidth(80)
        self._progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        action_row.addWidget(self._progress_bar, 1)

        self._lbl_progress_meta = QLabel("Elapsed 00:00")
        self._lbl_progress_meta.setObjectName("mutedLabel")
        self._lbl_progress_meta.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        action_row.addWidget(self._lbl_progress_meta)

        self._btn_inspect_run = QPushButton("Inspect Run File…")
        self._btn_inspect_run.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._btn_inspect_run.setToolTip(
            "Preview the composed TOPAS run file in a read-only viewer without modifying templates."
        )
        self._btn_inspect_run.clicked.connect(self._on_inspect_run_file)
        action_row.addWidget(self._btn_inspect_run)

        self._btn_load_dose_out = QPushButton("Load Dose Output…")
        self._btn_load_dose_out.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._btn_load_dose_out.setToolTip(
            "Select a simulated DICOM RT Dose file and load it into the CT and DVH tabs."
        )
        self._btn_load_dose_out.clicked.connect(self._on_load_dose_output)
        action_row.addWidget(self._btn_load_dose_out)

        self._btn_clear_console = QPushButton("Clear Console")
        self._btn_clear_console.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._btn_clear_console.setToolTip("Clear the TOPAS console log.")
        self._btn_clear_console.clicked.connect(self._on_clear_console)
        action_row.addWidget(self._btn_clear_console)

        left_col.addLayout(action_row)

        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setMaximumBlockCount(5000)
        self.console_output.setPlaceholderText("TOPAS console output will appear here.")
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(11)
        self.console_output.setFont(mono)
        left_col.addWidget(self.console_output, 1)

        # ── Right sidebar ────────────────────────────────────────────────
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

        # 1. Beam Source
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

        # 2. Phase Space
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

        # 3. Aperture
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

        # 4. Patient Alignment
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

        # 5. Geometry Preview
        _, s5 = self._collapsible_section("Geometry Preview", sb, expanded=True)
        self._btn_preview = QPushButton("Preview Geometry (Qt)")
        self._btn_preview.setToolTip(
            "Launch TOPAS Qt OpenGL viewer (20 histories) to inspect beam and aperture."
        )
        self._btn_preview.clicked.connect(self._on_preview_geometry)
        s5.addWidget(self._btn_preview)

        # 6. Simulation
        _, s6 = self._collapsible_section("Simulation", sb, expanded=True)

        runtime_form = QFormLayout()
        runtime_form.setContentsMargins(0, 0, 0, 2)
        runtime_form.setSpacing(4)
        self._cb_threads = QComboBox()
        for label, _tval in self._THREADS_PRESETS:
            self._cb_threads.addItem(label)
        self._cb_threads.setToolTip(
            "Override Ts/NumberOfThreads in the generated run file, or keep the template value."
        )
        runtime_form.addRow("CPU Threads:", self._cb_threads)
        s6.addLayout(runtime_form)

        self._param_hist_widget = QWidget()
        ph_lay = QVBoxLayout(self._param_hist_widget)
        ph_lay.setContentsMargins(0, 0, 0, 2)
        ph_lay.setSpacing(4)
        self._override_hist_cb = QCheckBox("Override histories")
        self._override_hist_cb.setChecked(self.override_histories)
        self._override_hist_cb.setToolTip(
            "When checked, replace So/<Source>/NumberOfHistoriesInRun in the generated run file."
        )
        ph_lay.addWidget(self._override_hist_cb)

        ph_form = QFormLayout()
        ph_form.setContentsMargins(0, 0, 0, 0)
        ph_form.setSpacing(4)
        self._cb_sim_histories = QComboBox()
        for label, _val in self._HISTORIES_PRESETS:
            self._cb_sim_histories.addItem(label)
        self._cb_sim_histories.addItem("Custom…")
        self._cb_sim_histories.setToolTip(
            "Select a history count preset for Parameter File runs (auto-enables override)."
        )
        ph_form.addRow("Histories:", self._cb_sim_histories)
        ph_lay.addLayout(ph_form)
        s6.addWidget(self._param_hist_widget)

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

        self._sync_threads_ui()
        self._sync_histories_ui()
        self._cb_histories.currentIndexChanged.connect(self._on_histories_changed)
        self._cb_sim_histories.currentIndexChanged.connect(self._on_sim_histories_changed)
        self._override_hist_cb.toggled.connect(self._on_override_histories_toggled)
        self._cb_threads.currentIndexChanged.connect(self._on_threads_changed)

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

        main_layout.addWidget(self._make_sidebar_splitter(left_pane, scroll))

    def showEvent(self, event):
        super().showEvent(event)
        self._update_labels()
        self._refresh_run_state()

    def on_theme_changed(self):
        """Refresh console viewport, state badge, and pre-flight summary on theme toggle."""
        self.console_output.viewport().update()
        self._apply_run_badge_style()
        self._refresh_preflight_summary()

    @staticmethod
    def _file_caption(path: str, prefix: str = "Current", empty: str = "None selected") -> str:
        return f"{prefix}: {Path(path).name}" if path and os.path.exists(path) else empty

    def _phsp_caption(self) -> str:
        if not self.phsp_file or not os.path.exists(self.phsp_file):
            return "None selected"
        name = Path(self.phsp_file).name
        hdr = self._inspect_phsp_header(self.phsp_file)
        if not hdr:
            return f"Current: {name}"
        parts = []
        if hdr.get("original_histories") is not None:
            parts.append(f"{hdr['original_histories']:,} histories")
        if hdr.get("scored_particles") is not None:
            parts.append(f"{hdr['scored_particles']:,} particles")
        if parts:
            return f"Current: {name} ({' · '.join(parts)})"
        return f"Current: {name}"

    def _update_labels(self):
        self._lbl_topas.setText(self._file_caption(self.topas_path, empty="Not configured"))
        self._lbl_param.setText(self._file_caption(self.parameter_file))
        self._lbl_phsp.setText(self._phsp_caption())
        self._lbl_template.setText(self._file_caption(self.template_file))
        self._lbl_aperture.setText(
            self._file_caption(self.aperture_file, "Aperture", "No aperture loaded")
        )
        active = self._active_param_path()
        self._btn_edit_param.setEnabled(bool(active and os.path.exists(active)))
        self._refresh_preflight_summary()

    # ── Source & Phase Space metadata & Pre-Flight readiness ─────────────

    def _inspect_phsp_header(self, phsp_path: str | None = None) -> dict | None:
        """Parse ``<stem>.header`` if present next to ``phsp_path``."""
        target = phsp_path if phsp_path is not None else self.phsp_file
        if not target:
            return None
        stem, ext = os.path.splitext(target)
        header_path = target if ext.lower() == ".header" else f"{stem}.header"
        if not os.path.isfile(header_path):
            return None
        try:
            mtime = os.path.getmtime(header_path)
        except OSError:
            return None
        if (
            self._phsp_header_cache is not None
            and self._phsp_header_cache[0] == header_path
            and self._phsp_header_cache[1] == mtime
        ):
            return self._phsp_header_cache[2]
        try:
            text = Path(header_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

        info: dict[str, int] = {}
        m_orig = _PHSP_ORIG_HIST_RE.search(text)
        if m_orig:
            info["original_histories"] = int(m_orig.group(1))
        m_reached = _PHSP_REACHED_HIST_RE.search(text)
        if m_reached:
            info["reached_histories"] = int(m_reached.group(1))
        m_part = _PHSP_PARTICLES_RE.search(text)
        if m_part:
            info["scored_particles"] = int(m_part.group(1))

        result = info if info else None
        self._phsp_header_cache = (header_path, mtime, result)
        return result

    def _inspect_source_metadata(self) -> dict:
        """Read lightweight cached metadata from the active template/parameter file."""
        empty = {"apertures": [], "histories": None, "threads": None}
        source = self._active_param_path()
        if not source or not os.path.isfile(source):
            return empty
        try:
            mtime = os.path.getmtime(source)
        except OSError:
            return empty
        if (
            self._source_meta_cache is not None
            and self._source_meta_cache[0] == source
            and self._source_meta_cache[1] == mtime
        ):
            return self._source_meta_cache[2]
        try:
            text = Path(source).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return empty

        apertures = list(dict.fromkeys(_APERTURE_TYPE_RE.findall(text)))
        hist_vals = [int(v) for v in _HIST_INT_RE.findall(text)]
        thr_m = _THREADS_INT_RE.search(text)
        meta = {
            "apertures": apertures,
            "histories": sum(hist_vals) if hist_vals else None,
            "threads": int(thr_m.group(1)) if thr_m else None,
        }
        self._source_meta_cache = (source, mtime, meta)
        return meta

    def refresh_status(self):
        """Public entry point to refresh pre-flight status and button states."""
        self._update_labels()
        self._refresh_run_state()

    def _refresh_preflight_summary(self):
        if not hasattr(self, "_pf_exec"):
            return

        # 1. Executable
        if self.topas_path and os.path.exists(self.topas_path):
            self._pf_exec.setText(f"✓ {Path(self.topas_path).name}")
            _set_state_object_name(self._pf_exec, "statusReady")
        elif self.topas_path:
            self._pf_exec.setText(f"Missing ({Path(self.topas_path).name})")
            _set_state_object_name(self._pf_exec, "statusEmpty")
        else:
            self._pf_exec.setText("Not configured")
            _set_state_object_name(self._pf_exec, "statusEmpty")

        # 2. Mode & Source
        phsp_hdr = (
            self._inspect_phsp_header(self.phsp_file)
            if self.beam_source_mode == "phsp" and self.phsp_file
            else None
        )
        if self.beam_source_mode == "phsp":
            tpl_ok = bool(self.template_file and os.path.exists(self.template_file))
            phsp_ok = bool(self.phsp_file and os.path.exists(self.phsp_file))
            if tpl_ok and phsp_ok:
                avail_sfx = (
                    f" ({phsp_hdr['original_histories']:,} avail)"
                    if phsp_hdr and phsp_hdr.get("original_histories") is not None
                    else ""
                )
                self._pf_source.setText(
                    f"✓ Phase Space · {Path(self.template_file).name} + {Path(self.phsp_file).name}{avail_sfx}"
                )
                _set_state_object_name(self._pf_source, "statusReady")
            elif tpl_ok:
                self._pf_source.setText(
                    f"Phase Space · {Path(self.template_file).name} (load .phsp)"
                )
                _set_state_object_name(self._pf_source, "statusEmpty")
            else:
                self._pf_source.setText("Phase Space · load template and .phsp")
                _set_state_object_name(self._pf_source, "statusEmpty")
        else:
            prm_ok = bool(self.parameter_file and os.path.exists(self.parameter_file))
            if prm_ok:
                self._pf_source.setText(
                    f"✓ Parameter File · {Path(self.parameter_file).name}"
                )
                _set_state_object_name(self._pf_source, "statusReady")
            else:
                self._pf_source.setText("Parameter File · none loaded")
                _set_state_object_name(self._pf_source, "statusEmpty")

        # 3. CT Volume
        ct = getattr(self.app, "ct_panel", None)
        ct_img = getattr(ct, "image", None) if ct is not None else None
        if ct_img is not None:
            dims = ct_img.GetDimensions()
            dim_str = f"{dims[0]}×{dims[1]}×{dims[2]}"
            is_identity = (
                np.allclose(ct.F, [1, 0, 0])
                and np.allclose(ct.G, [0, 1, 0])
                and np.allclose(ct.N, [0, 0, 1])
            )
            src_dicom = getattr(ct, "dicom_series_path", None)
            has_dicom = bool(src_dicom and os.path.isdir(src_dicom))
            if is_identity and has_dicom:
                self._pf_ct.setText(f"✓ {Path(src_dicom).name} ({dim_str})")
            elif not is_identity:
                self._pf_ct.setText(f"✓ {dim_str} (reoriented → DICOM export)")
            else:
                self._pf_ct.setText(f"✓ {dim_str} (NIfTI → DICOM export)")
            _set_state_object_name(self._pf_ct, "statusReady")
        else:
            self._pf_ct.setText("Template default (no CT loaded)")
            _set_state_object_name(self._pf_ct, "statusEmpty")

        # 4. Aperture
        meta = self._inspect_source_metadata()
        ap_comps = meta["apertures"]
        if self.aperture_file and os.path.exists(self.aperture_file):
            ap_name = Path(self.aperture_file).name
            active = self._active_param_path()
            if active and os.path.exists(active) and not ap_comps:
                self._pf_aperture.setText(f"{ap_name} (no TsAperture in template)")
                _set_state_object_name(self._pf_aperture, "statusEmpty")
            elif len(ap_comps) == 1:
                self._pf_aperture.setText(f"✓ {ap_name} → {ap_comps[0]}")
                _set_state_object_name(self._pf_aperture, "statusReady")
            elif len(ap_comps) > 1:
                self._pf_aperture.setText(
                    f"✓ {ap_name} → {len(ap_comps)} TsAperture"
                )
                _set_state_object_name(self._pf_aperture, "statusReady")
            else:
                self._pf_aperture.setText(f"✓ {ap_name}")
                _set_state_object_name(self._pf_aperture, "statusReady")
        elif ap_comps:
            self._pf_aperture.setText(
                f"Template default ({len(ap_comps)} TsAperture)"
            )
            _set_state_object_name(self._pf_aperture, "statusEmpty")
        else:
            self._pf_aperture.setText("None loaded")
            _set_state_object_name(self._pf_aperture, "statusEmpty")

        # 5. CAX Alignment
        if self._apply_position_requested():
            dx = self._trans_x_spin.value()
            dy = self._trans_y_spin.value()
            self._pf_cax.setText(f"✓ Override ({dx:+.3f}, {dy:+.3f}) cm")
            _set_state_object_name(self._pf_cax, "statusReady")
        else:
            self._pf_cax.setText("Template position")
            _set_state_object_name(self._pf_cax, "statusEmpty")

        # 6. Histories / Threads
        if self.beam_source_mode == "phsp":
            avail = phsp_hdr.get("original_histories") if phsp_hdr else None
            if avail and avail > 0 and int(self.num_histories) > avail:
                mult = math.ceil(int(self.num_histories) / avail)
                hist_part = f"{int(self.num_histories):,} histories ({mult:,}× recycle)"
            else:
                hist_part = f"{int(self.num_histories):,} histories"
        elif self._override_histories_requested():
            hist_part = f"{int(self.num_histories):,} histories (override)"
        elif meta["histories"] is not None:
            hist_part = f"{meta['histories']:,} histories (template)"
        else:
            hist_part = "Template histories"

        if self.num_threads is None:
            if meta["threads"] == 0:
                thr_part = "Auto threads (template)"
            elif meta["threads"] is not None:
                thr_part = f"{meta['threads']} threads (template)"
            else:
                thr_part = "Template threads"
        elif self.num_threads == 0:
            thr_part = "Auto threads"
        elif self.num_threads == 1:
            thr_part = "1 thread"
        else:
            thr_part = f"{self.num_threads} threads"

        active_ok = bool(self._active_param_path() and os.path.exists(self._active_param_path()))
        self._pf_runtime.setText(f"{hist_part} · {thr_part}")
        _set_state_object_name(
            self._pf_runtime,
            "statusReady" if active_ok else "statusEmpty",
        )

    # ── File selection slots ─────────────────────────────────────────────

    def _on_select_topas(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select TOPAS Executable")
        if path:
            self.topas_path = path
            self._cfg["topas_path"] = path
            self._save_cfg()
            self._update_labels()
            self._refresh_run_state()
            self._show_status(f"TOPAS executable set: {Path(path).name}")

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
            self._show_status(f"Selected TOPAS parameter file: {Path(path).name}")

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

    def _show_status(self, message: str, timeout_ms: int = 6000):
        try:
            self.app.statusBar().showMessage(message, timeout_ms)
        except Exception:
            pass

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
            self._cb_premade.addItem(
                f"({len(files)} aperture{'s' if len(files) != 1 else ''} available)"
            )
            for f in files:
                self._cb_premade.addItem(Path(f).stem.replace("_", " "))
        else:
            self._cb_premade.addItem("(No apertures in folder)")
        self._cb_premade.setEnabled(bool(files))
        self._cb_premade.setCurrentIndex(0)
        self._cb_premade.blockSignals(False)
        self._lbl_ap_dir.setText(f"Folder: {Path(folder).name or folder}")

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

    # ── Beam-source mode, histories, threads & position state ────────────

    def _apply_beam_source_visibility(self):
        is_phsp = self.beam_source_mode == "phsp"
        self._param_mode_widget.setVisible(not is_phsp)
        self._phsp_template_widget.setVisible(is_phsp)
        body = self._phsp_section_body
        body.setVisible(is_phsp and body._section_btn.isChecked())
        body._section_btn.setVisible(is_phsp)
        if hasattr(self, "_param_hist_widget"):
            self._param_hist_widget.setVisible(not is_phsp)

    def _on_beam_source_changed(self, _checked=None):
        if self._rb_param_mode.isChecked():
            self.beam_source_mode = "param"
        else:
            self.beam_source_mode = "phsp"
            if not self.template_file and self._DEFAULT_TEMPLATE.exists():
                self.template_file = str(self._DEFAULT_TEMPLATE)
                self._cfg["template_file"] = self.template_file
        self._apply_beam_source_visibility()
        self._cfg["beam_source_mode"] = self.beam_source_mode
        self._save_cfg()
        self._update_labels()
        self._refresh_run_state()

    def _sync_histories_ui(self):
        preset_map = {val: i for i, (_lbl, val) in enumerate(self._HISTORIES_PRESETS)}
        idx = preset_map.get(int(self.num_histories), len(self._HISTORIES_PRESETS))
        for combo_attr in ("_cb_histories", "_cb_sim_histories"):
            combo = getattr(self, combo_attr, None)
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        if hasattr(self, "_lbl_histories"):
            self._lbl_histories.setText(f"Active: {int(self.num_histories):,} histories")
        self._refresh_preflight_summary()

    def set_num_histories(self, count: int, save: bool = True):
        self.num_histories = max(1, int(count))
        self._cfg["num_histories"] = self.num_histories
        if save:
            self._save_cfg()
        self._sync_histories_ui()

    def _prompt_custom_histories(self) -> bool:
        val, ok = QInputDialog.getInt(
            self,
            "Simulation Histories",
            "Number of histories in run:",
            int(self.num_histories),
            1,
            2_000_000_000,
            100_000,
        )
        if ok:
            self.set_num_histories(val)
            return True
        self._sync_histories_ui()
        return False

    def _on_histories_changed(self, idx: int):
        if 0 <= idx < len(self._HISTORIES_PRESETS):
            self.set_num_histories(self._HISTORIES_PRESETS[idx][1])
            return
        self._prompt_custom_histories()

    def _on_sim_histories_changed(self, idx: int):
        changed = False
        if 0 <= idx < len(self._HISTORIES_PRESETS):
            self.set_num_histories(self._HISTORIES_PRESETS[idx][1])
            changed = True
        else:
            changed = self._prompt_custom_histories()
        if changed and hasattr(self, "_override_hist_cb") and not self._override_hist_cb.isChecked():
            self._override_hist_cb.setChecked(True)

    def _override_histories_requested(self) -> bool:
        return bool(
            getattr(self, "_override_hist_cb", None)
            and self._override_hist_cb.isChecked()
        )

    def _on_override_histories_toggled(self, checked: bool):
        self.override_histories = bool(checked)
        self._cfg["override_histories"] = self.override_histories
        self._save_cfg()
        self._refresh_preflight_summary()

    def _sync_threads_ui(self):
        if not hasattr(self, "_cb_threads"):
            return
        preset_map = {val: i for i, (_lbl, val) in enumerate(self._THREADS_PRESETS)}
        idx = preset_map.get(self.num_threads, 0)
        self._cb_threads.blockSignals(True)
        self._cb_threads.setCurrentIndex(idx)
        self._cb_threads.blockSignals(False)

    def set_num_threads(self, threads: int | None, save: bool = True):
        self.num_threads = None if threads is None else max(0, int(threads))
        self._cfg["num_threads"] = self.num_threads
        if save:
            self._save_cfg()
        self._sync_threads_ui()
        self._refresh_preflight_summary()

    def _on_threads_changed(self, idx: int):
        if 0 <= idx < len(self._THREADS_PRESETS):
            self.set_num_threads(self._THREADS_PRESETS[idx][1])

    def set_phsp_file(self, path: str, save: bool = True):
        """Set the phase space file, inspect any companion ``.header``, and refresh UI."""
        self.phsp_file = path
        self._cfg["phsp_file"] = path
        if save:
            self._save_cfg()
        self._update_labels()
        self._refresh_run_state()

    def _on_select_phsp(self):
        start = os.path.dirname(self.phsp_file) if self.phsp_file else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Phase Space File",
            start,
            "Phase Space (*.phsp);;All files (*)",
        )
        if path:
            self.set_phsp_file(path)
            self._show_status(f"Selected phase space file: {Path(path).name}")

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
            self._show_status(f"Selected TOPAS template: {Path(path).name}")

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
        if hasattr(self, "_btn_inspect_run"):
            self._btn_inspect_run.setEnabled(ready)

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
        self._refresh_preflight_summary()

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
            self._show_status(message, 8000)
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

    @staticmethod
    def _replace_source_histories(content: str, count: int) -> str:
        """Set every ``So/<Source>/NumberOfHistoriesInRun`` line to ``count``."""
        if _HIST_LINE_RE.search(content):
            return _HIST_LINE_RE.sub(rf"\1 = {int(count)}", content)
        src_m = _SOURCE_TYPE_RE.search(content)
        src_name = src_m.group(1) if src_m else "PhaseSpaceSource"
        return _set_topas(
            content, f"i:So/{src_name}/NumberOfHistoriesInRun", str(int(count))
        )

    def _compose_topas_text(
        self, preview: bool = False, dry_run: bool = False
    ) -> str | None:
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

        log = (lambda _msg: None) if dry_run else self._console_sig.emit

        if self.beam_source_mode == "phsp":
            if not self.phsp_file or not os.path.exists(self.phsp_file):
                QMessageBox.warning(
                    self, "Phase Space Required", "Load a phase space file (.phsp) first."
                )
                return None
            phsp_stem = os.path.splitext(os.path.abspath(self.phsp_file))[0]
            hdr = self._inspect_phsp_header(self.phsp_file)
            avail = hdr.get("original_histories") if hdr else None
            requested = 20 if preview else int(self.num_histories)
            mult: int | None = None
            if avail and avail > 0:
                mult = math.ceil(requested / avail) if requested > avail else 0

            block_lines = [
                's:So/PhaseSpaceSource/Component = "World"',
                's:So/PhaseSpaceSource/Type = "PhaseSpace"',
                f's:So/PhaseSpaceSource/PhaseSpaceFileName = "{phsp_stem}"',
                'b:So/PhaseSpaceSource/EnableUncertaintyScoring = "true"',
            ]
            if mult is not None:
                block_lines.append(
                    f"i:So/PhaseSpaceSource/PhaseSpaceMultipleUse = {mult}"
                )
            block = "\n".join(block_lines)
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
                if mult is not None:
                    content = _set_topas(
                        content,
                        "i:So/PhaseSpaceSource/PhaseSpaceMultipleUse",
                        str(mult),
                    )
            if not n_hist:
                content = _set_topas(
                    content,
                    "i:So/PhaseSpaceSource/NumberOfHistoriesInRun",
                    str(int(self.num_histories)),
                )
            if mult and mult > 0:
                log(
                    f"  [Phase space] recycling {avail:,} histories × {mult} "
                    f"(PhaseSpaceMultipleUse = {mult})\n"
                )
        elif not preview and self._override_histories_requested():
            content = self._replace_source_histories(content, int(self.num_histories))
            log(f"  [Histories] override → {int(self.num_histories):,}\n")

        if not preview and self.num_threads is not None:
            content = _set_topas(
                content, "i:Ts/NumberOfThreads", str(int(self.num_threads))
            )
            thr_desc = "0 (auto)" if self.num_threads == 0 else str(self.num_threads)
            log(f"  [Threads] Ts/NumberOfThreads = {thr_desc}\n")

        if self.aperture_file and os.path.exists(self.aperture_file):
            names = list(dict.fromkeys(_APERTURE_TYPE_RE.findall(content)))
            if names:
                ap = os.path.abspath(self.aperture_file).replace("\\", "/")
                for name in names:
                    content = _set_topas(content, f"s:Ge/{name}/InputFile", f'"{ap}"')
                    content = _set_topas(
                        content, f"s:Ge/{name}/FileFormat", '"XYCoordinates"'
                    )
                log(
                    f"  [Aperture] {Path(self.aperture_file).name} → {', '.join(names)}\n"
                )
            else:
                log("  [Aperture] no TsAperture component in template — skipped.\n")

        if self._apply_position_requested():
            dx = self._trans_x_spin.value()
            dy = self._trans_y_spin.value()
            content = _set_topas(content, "d:Ge/Patient/TransX", f"{dx:.4f} cm")
            content = _set_topas(content, "d:Ge/Patient/TransY", f"{dy:.4f} cm")
            log(
                f"  [Patient position] override TransX={dx:.4f} cm, TransY={dy:.4f} cm\n"
            )
        else:
            log("  [Patient position] using template defaults\n")

        content = self._apply_dicom_directory(
            content, os.path.dirname(source), dry_run=dry_run
        )
        if content is None:
            return None
        return (
            self._apply_preview_settings(content)
            if preview
            else self._apply_output_names(content, dry_run=dry_run)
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

    @classmethod
    def _apply_preview_settings(cls, content: str) -> str:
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
        if not re.search(r"^\s*bc?:?\s*Ts/UseQt\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/UseQt = "True"')
        if not re.search(r"^\s*bc?:?\s*Ts/PauseBeforeQuit\s*=", content, re.MULTILINE):
            prepend.append('b:Ts/PauseBeforeQuit = "True"')
        if not re.search(r"^\s*sc?:\s*Gr/\S+/Type\s*=", content, re.MULTILINE):
            prepend += [
                's:Gr/QtPreview/Type = "OpenGL"',
                "i:Gr/QtPreview/WindowSizeX = 1024",
                "i:Gr/QtPreview/WindowSizeY = 768",
                'b:Gr/QtPreview/IncludeAxes = "True"',
                "dc:Gr/QtPreview/Theta = 90 deg",
                "dc:Gr/QtPreview/Phi = 0 deg",
                "d:Gr/QtPreview/PerspectiveAngle = 0 deg",
                's:Gr/QtPreview/Projection = "Perspective"',
                "u:Gr/QtPreview/Zoom = 50",
                "d:Gr/QtPreview/AxesSize = 30 cm",
            ]
        header = ("\n".join(prepend) + "\n") if prepend else ""
        content = cls._replace_source_histories(content, 20)
        return header + content

    def _apply_output_names(self, content: str, dry_run: bool = False) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        content = re.sub(
            r'(^[ \t]*sc?:[ \t]*Sc/[^\s=/]+/OutputFile[ \t]*=[ \t]*")[^"]*(")',
            lambda m: f"{m.group(1)}dose_{ts}{m.group(2)}",
            content,
            flags=re.MULTILINE,
        )
        if not dry_run:
            self._last_output_ts = ts
            self._console_sig.emit(f"  [Output] tagged {ts}\n")
        return content

    def _apply_dicom_directory(
        self, content: str, out_dir: str, dry_run: bool = False
    ) -> str | None:
        log = (lambda _msg: None) if dry_run else self._console_sig.emit
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            log("  [CT] no CT loaded — keeping template DicomDirectory\n")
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
            log("  [CT] orientation unchanged — using source DICOM\n")
        else:
            dicom_dir = os.path.join(out_dir or os.getcwd(), "dicom_export")
            reason = "reoriented" if not is_identity else "NIfTI"
            if not dry_run:
                try:
                    log(f"  [CT] exporting {reason} CT as DICOM → {dicom_dir}/\n")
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

    # ── Inspect Run File dialog ──────────────────────────────────────────

    def _build_inspect_dialog(self, preview: bool = False) -> QDialog | None:
        text = self._compose_topas_text(preview=preview, dry_run=True)
        if text is None:
            return None

        source = self._active_param_path()
        dlg = QDialog(self)
        dlg.setWindowTitle("Inspect Composed TOPAS Run File")
        dlg.resize(780, 580)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        top_row = QHBoxLayout()
        src_lbl = _muted(
            f"Source template: {Path(source).name} (read-only — never modified)"
            if source
            else "Composed TOPAS file"
        )
        top_row.addWidget(src_lbl, 1)

        preview_cb = QCheckBox("Qt Geometry Preview mode (20 histories)")
        preview_cb.setChecked(preview)
        top_row.addWidget(preview_cb)
        lay.addLayout(top_row)

        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        viewer.setLineWrapMode(QPlainTextEdit.NoWrap)
        viewer.setFont(self.console_output.font())
        viewer.setPlainText(text)
        lay.addWidget(viewer, 1)

        def _toggle_mode(checked: bool):
            updated = self._compose_topas_text(preview=checked, dry_run=True)
            if updated is not None:
                viewer.setPlainText(updated)

        preview_cb.toggled.connect(_toggle_mode)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_copy = QPushButton("Copy to Clipboard")
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(viewer.toPlainText())
        )
        btn_close = QPushButton("Close")
        btn_close.setObjectName("primaryButton")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        dlg._viewer = viewer
        dlg._preview_cb = preview_cb
        return dlg

    def _on_inspect_run_file(self):
        dlg = self._build_inspect_dialog(preview=False)
        if dlg is not None:
            dlg.exec()

    # ── Execution, environment & high-speed batched streaming ────────────

    def _topas_env(
        self,
        preview: bool = False,
        extra_dirs: Sequence[str | os.PathLike[str]] | None = None,
    ) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("TOPAS_G4_DATA_DIR", "/Applications/GEANT4/G4DATA")
        default_fw = (
            "/Applications/TOPAS/OpenTOPAS-install/Frameworks"
            if os.path.isdir("/Applications/TOPAS/OpenTOPAS-install/Frameworks")
            else "/Applications/topas/Frameworks"
        )
        cur_fw = env.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
        if not cur_fw or (
            not os.path.isdir(cur_fw) and os.path.isdir(default_fw)
        ):
            env["QT_QPA_PLATFORM_PLUGIN_PATH"] = default_fw

        dyld_dirs: list[str] = [
            d for d in self._MACOS_DYLD_CANDIDATES if os.path.isdir(d)
        ]
        existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
        if existing_dyld:
            dyld_dirs.extend(p for p in existing_dyld.split(os.pathsep) if p)
        if dyld_dirs:
            env["DYLD_LIBRARY_PATH"] = os.pathsep.join(
                dict.fromkeys(dyld_dirs)
            )

        if preview:
            env["QT_LOGGING_RULES"] = "qt.qpa.window=false"

        search_dirs: list[str] = []
        if extra_dirs:
            for d in extra_dirs:
                if d:
                    search_dirs.append(os.path.abspath(os.fspath(d)))

        active = self._active_param_path()
        if active:
            abs_dir = os.path.dirname(os.path.abspath(active))
            if abs_dir:
                search_dirs.append(abs_dir)
                if Path(abs_dir).name == "topas_templates":
                    search_dirs.append(str(Path(abs_dir).parent))
            try:
                resolved_parent = Path(active).resolve().parent
                search_dirs.append(str(resolved_parent))
                if resolved_parent.name == "topas_templates":
                    search_dirs.append(str(resolved_parent.parent))
            except OSError:
                pass

        data_dir = self._PROJECT_ROOT / "data"
        search_dirs.append(os.path.abspath(str(data_dir)))
        try:
            if data_dir.exists():
                search_dirs.append(str(data_dir.resolve()))
        except OSError:
            pass
        search_dirs.append(os.path.abspath(str(self._PROJECT_ROOT)))

        existing = env.get("TOPAS_PARAMETER_PATH", "")
        if existing:
            for part in existing.split(os.pathsep):
                if part:
                    search_dirs.append(part)

        deduped = list(dict.fromkeys(d for d in search_dirs if d))
        env["TOPAS_PARAMETER_PATH"] = os.pathsep.join(deduped)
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

    def _extract_total_histories(self, content: str) -> int | None:
        m_mult = re.search(
            r"^[ \t]*ic?:[ \t]*So/[^\s=/]+/PhaseSpaceMultipleUse[ \t]*=[ \t]*(\d+)",
            content,
            re.MULTILINE,
        )
        if m_mult and int(m_mult.group(1)) > 0 and self.beam_source_mode == "phsp":
            hdr = self._inspect_phsp_header(self.phsp_file)
            if hdr:
                per_cycle = hdr.get("reached_histories") or hdr.get("original_histories")
                if per_cycle and per_cycle > 0:
                    return int(m_mult.group(1)) * int(per_cycle)
        vals = [int(v) for v in _HIST_INT_RE.findall(content)]
        total = sum(vals)
        return total if total > 0 else None

    def _set_run_badge(self, status: str):
        self._run_status = status
        if not hasattr(self, "_lbl_state_badge"):
            return
        self._lbl_state_badge.setText(status)
        self._apply_run_badge_style()

    def _apply_run_badge_style(self):
        if not hasattr(self, "_lbl_state_badge"):
            return
        status = self._run_status
        if status == "Running":
            self._lbl_state_badge.setStyleSheet("")
            _set_state_object_name(self._lbl_state_badge, "stepActive")
        elif status == "Completed":
            self._lbl_state_badge.setStyleSheet("")
            _set_state_object_name(self._lbl_state_badge, "stepDone")
        elif status == "Failed":
            c = theme.current_colors()
            tint = theme._rgba(c["warn"], 0.16)
            _set_state_object_name(self._lbl_state_badge, "stepPending")
            self._lbl_state_badge.setStyleSheet(
                f"background: {tint}; color: {c['warn']}; "
                "border-radius: 10px; padding: 4px 10px; font-size: 12px; font-weight: 600;"
            )
        else:
            self._lbl_state_badge.setStyleSheet("")
            _set_state_object_name(self._lbl_state_badge, "stepPending")

    def _update_progress_widgets(self):
        if not hasattr(self, "_progress_bar"):
            return
        elapsed_s = (
            time.monotonic() - self._sim_start_mono
            if self._sim_start_mono is not None
            else 0.0
        )
        el_txt = _format_elapsed(elapsed_s)
        run_prefix = f"Run {self._current_run} · " if self._current_run is not None else ""

        if self._run_status == "Running":
            total = self._target_histories
            if total and total > 0 and (self._current_history > 0 or self._saw_history_line):
                permille = min(1000, int(round(1000.0 * self._current_history / total)))
                pct = min(100.0, 100.0 * self._current_history / total)
                self._progress_bar.setRange(0, 1000)
                self._progress_bar.setValue(permille)
                self._progress_bar.setTextVisible(True)
                self._progress_bar.setFormat(f"{pct:.0f}%")
                self._lbl_progress_meta.setText(
                    f"{run_prefix}Elapsed {el_txt} · {self._current_history:,} / {total:,} histories"
                )
            elif total and total > 0:
                self._progress_bar.setRange(0, 0)
                self._progress_bar.setTextVisible(False)
                self._lbl_progress_meta.setText(
                    f"{run_prefix}Elapsed {el_txt} · 0 / {total:,} histories"
                )
            else:
                self._progress_bar.setRange(0, 0)
                self._progress_bar.setTextVisible(False)
                hist_sfx = (
                    f" · {self._current_history:,} histories"
                    if self._current_history > 0 or self._saw_history_line
                    else ""
                )
                self._lbl_progress_meta.setText(f"{run_prefix}Elapsed {el_txt}{hist_sfx}")

    def _parse_progress_from_chunk(self, chunk: str):
        updated = False
        for m in _STDOUT_RUN_RE.finditer(chunk):
            raw_run = m.group(1) or m.group(2) or m.group(3)
            if raw_run is not None:
                self._current_run = int(raw_run)
                updated = True

        for m in _STDOUT_HISTORY_RE.finditer(chunk):
            h_str = m.group(1) or m.group(3)
            if h_str:
                val = int(h_str.replace(",", ""))
                if not self._saw_history_line or val >= self._current_history:
                    self._saw_history_line = True
                    self._current_history = max(self._current_history, val)
                    updated = True
            tot_str = m.group(2)
            if tot_str:
                tot = int(tot_str.replace(",", ""))
                if tot > 0:
                    self._target_histories = tot
                    updated = True

        if updated:
            self._update_progress_widgets()

    def _on_run_mc(self):
        if not self._require_topas_executable():
            return
        if self.topas_process and self.topas_process.poll() is None:
            QMessageBox.warning(
                self, "Already Running", "A TOPAS simulation is already running."
            )
            return

        with self._stream_lock:
            self._stream_buf.clear()
            self._immediate_wake_sent = False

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

        self._sim_start_mono = time.monotonic()
        self._target_histories = self._extract_total_histories(content)
        self._current_history = 0
        self._saw_history_line = False
        self._current_run = None

        try:
            proc = subprocess.Popen(
                [self.topas_path, param_for_run],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=self._topas_env(preview=False, extra_dirs=[param_dir]),
                cwd=param_dir,
            )
            self.topas_process = proc
        except Exception as exc:
            self._sim_start_mono = None
            QMessageBox.critical(self, "Launch Error", f"Could not start TOPAS:\n{exc}")
            self._cleanup_phsp_temp()
            return

        self._set_run_badge("Running")
        self._update_progress_widgets()
        self._flush_timer.start()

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
                env=self._topas_env(preview=True, extra_dirs=[str(preview_path.parent)]),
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

    def _on_clear_console(self):
        self.console_output.clear()
        if self._run_status != "Running":
            self._set_run_badge("Idle")
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
            self._progress_bar.setTextVisible(False)
            self._lbl_progress_meta.setText("Elapsed 00:00")

    def _read_output(self, proc: subprocess.Popen):
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    if not line:
                        break
                    normalized = line.replace("\r\n", "\n").replace("\r", "\n")
                    if not normalized.endswith("\n"):
                        normalized += "\n"
                    wake = False
                    with self._stream_lock:
                        self._stream_buf.append(normalized)
                        if not self._immediate_wake_sent:
                            self._immediate_wake_sent = True
                            wake = True
                    if wake:
                        self._flush_wake_sig.emit()
            proc.wait()
            self._sim_done_sig.emit(proc.returncode)
        except Exception as exc:
            self._console_sig.emit(f"\nError reading TOPAS output: {exc}\n")
            self._sim_done_sig.emit(-1)

    def _on_run_tick(self):
        self._flush_console_buffer()
        if self._run_status == "Running":
            self._update_progress_widgets()

    def _flush_console_buffer(self):
        now = time.monotonic()
        with self._stream_lock:
            if not self._stream_buf:
                if now - self._last_flush_mono >= self._FLUSH_INTERVAL_MS / 1000.0:
                    self._immediate_wake_sent = False
                return
            chunk = "".join(self._stream_buf)
            self._stream_buf.clear()
            if now - self._last_flush_mono >= self._FLUSH_INTERVAL_MS / 1000.0:
                self._immediate_wake_sent = False
        self._last_flush_mono = now
        self._insert_console_chunk(chunk)
        self._parse_progress_from_chunk(chunk)

    def _insert_console_chunk(self, chunk: str):
        if not chunk:
            return
        sb = self.console_output.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        cursor = QTextCursor(self.console_output.document())
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(chunk)
        if at_bottom:
            sb.setValue(sb.maximum())

    def _append_console(self, text: str):
        if not text:
            return
        chunk = text if text.endswith("\n") else f"{text}\n"
        self._insert_console_chunk(chunk)
        self._parse_progress_from_chunk(chunk)

    def _on_sim_finished(self, rc: int):
        self._flush_timer.stop()
        self._flush_console_buffer()
        elapsed_s = (
            time.monotonic() - self._sim_start_mono
            if self._sim_start_mono is not None
            else 0.0
        )
        el_txt = _format_elapsed(elapsed_s)
        self._sim_start_mono = None

        self._refresh_run_state()
        self._cleanup_phsp_temp()

        if rc == 0:
            if self._target_histories and self._current_history < self._target_histories:
                self._current_history = self._target_histories
            self._set_run_badge("Completed")
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(100)
            self._progress_bar.setTextVisible(True)
            self._progress_bar.setFormat("100%")
            hist_done = self._current_history or self._target_histories or 0
            hist_sfx = f" · {hist_done:,} histories" if hist_done > 0 else ""
            self._lbl_progress_meta.setText(f"Completed in {el_txt}{hist_sfx}")
            self._console_sig.emit("\n--- Simulation Completed Successfully ---\n")
            self._offer_dose_feedback()
        elif rc in (-9, -15):
            self._set_run_badge("Idle")
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
            self._progress_bar.setTextVisible(False)
            self._lbl_progress_meta.setText(
                f"Stopped at {el_txt} · {self._current_history:,} histories"
            )
        else:
            self._set_run_badge("Failed")
            if self._progress_bar.maximum() == 0:
                self._progress_bar.setRange(0, 100)
                self._progress_bar.setValue(0)
            self._lbl_progress_meta.setText(f"Failed (exit {rc}) · {el_txt}")
            self._console_sig.emit(f"\n--- Simulation Failed (exit {rc}) ---\n")

    # ── Dose output loading ──────────────────────────────────────────────

    def _load_dose_into_tps(self, dose_path: str) -> bool:
        ct = self.app.ct_panel
        self.app.navigate_to("ct")
        try:
            ct._on_load_rtdose_path(dose_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "RT Dose Load Failed", f"Could not load RT Dose:\n{exc}"
            )
            return False

        self.app.recents.add("dose", dose_path)
        try:
            ct.dose_display_combo.setCurrentText("Color Wash")
        except Exception:
            pass
        ct.open_section("dose")

        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        self._show_status(
            "RT Dose loaded into CT and DVH — normalize in Dose, then review DVH",
            8000,
        )
        return True

    def _on_load_dose_output(self):
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return

        start_dir = ""
        for candidate in (
            self._run_dir or "",
            os.path.dirname(self._active_param_path() or ""),
            str(self._PROJECT_ROOT / "data"),
        ):
            if candidate and os.path.isdir(candidate):
                start_dir = candidate
                break

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Simulated RT Dose",
            start_dir,
            "DICOM (*.dcm *.DCM);;All files (*)",
        )
        if path:
            self._load_dose_into_tps(path)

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
        all_dcm = sorted(
            glob.glob(pattern, recursive=True),
            key=os.path.getmtime,
            reverse=True,
        )
        candidates = [p for p in all_dcm if not _is_uncertainty_dcm(p)]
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
                "(Load later via Load Dose Output… or CT → Data → Load RT Dose…)\n"
            )
            return

        self._load_dose_into_tps(dose_path)
