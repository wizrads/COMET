"""Monte Carlo panel — TOPAS simulation configuration, execution, and console output.

Composes run-ready and Qt-preview TOPAS parameter files inside a dedicated
output folder (default ``mc_runs/``) without modifying user templates, inspects
phase-space ``.header`` metadata to configure ``PhaseSpaceMultipleUse``
automatically, validates ``.ap`` polygons against ``TsAperture`` ``RMax`` bounds,
clamps ``ShowSpecificSlices*`` to the active CT grid, provides an elision-safe
pre-flight readiness summary and always-visible execution footer, streams TOPAS
stdout in batched chunks with live throughput/ETA, and hands simulated DICOM RT
Dose back into the CT, DVH, and Film Gamma views.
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
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from panels.base import BasePanel, NoScrollDoubleSpinBox
from panels.collimator import compute_ptv_cax_shift_mm
from panels.figures import format_dose_stat
from panels.mc_helpers import (
    _STDOUT_HISTORY_RE,
    _STDOUT_RUN_RE,
    _find_aperture_components,
    _format_elapsed,
    _inspect_phsp_header,
    _is_uncertainty_dcm,
    _parse_phsp_header,
    _set_topas,
    adaptive_history_count_interval,
    apply_adaptive_history_interval,
    clamp_show_specific_slices,
    compute_ct_half_lengths_cm,
    compute_ptv_preview_frame_cm,
    convert_dicom_patient_to_preview_box,
    extract_total_histories,
    find_aperture_components,
    format_display_rate,
    format_elapsed,
    format_throughput_eta,
    inject_companion_uncertainty_scorer,
    inspect_ap_file,
    inspect_aperture_rmax_mm,
    inspect_dicom_dose,
    inspect_phsp_header,
    inspect_source_text,
    is_uncertainty_dcm,
    parse_phsp_header_text,
    replace_source_histories,
    resolve_template_relative_paths,
    set_topas,
    validate_aperture,
)
from panels.mc_records import (
    build_companion_uncertainty_dcm,
    build_mc_records,
    cleanup_binary_scorer_files,
    export_records_report,
    load_mc_records_for_dose,
    records_json_path_for_dose,
    save_mc_records,
)
import theme

__all__ = [
    "MonteCarloPanel",
    "_find_aperture_components",
    "_format_elapsed",
    "_inspect_phsp_header",
    "_is_uncertainty_dcm",
    "_parse_phsp_header",
    "_set_topas",
    "clamp_show_specific_slices",
    "extract_total_histories",
    "find_aperture_components",
    "format_elapsed",
    "format_throughput_eta",
    "inspect_ap_file",
    "inspect_aperture_rmax_mm",
    "inspect_dicom_dose",
    "inspect_phsp_header",
    "inspect_source_text",
    "is_uncertainty_dcm",
    "parse_phsp_header_text",
    "replace_source_histories",
    "resolve_template_relative_paths",
    "set_topas",
    "validate_aperture",
]


def _set_state_object_name(widget: QWidget, name: str) -> None:
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def _set_label_state(widget: QLabel, state_name: str, warn: bool = False) -> None:
    """Apply ``statusReady`` / ``statusEmpty`` or theme amber warning color."""
    if warn:
        c = theme.current_colors()
        _set_state_object_name(widget, "statusEmpty")
        widget.setStyleSheet(f"color: {c['warn']}; font-weight: 600;")
    else:
        if widget.styleSheet():
            widget.setStyleSheet("")
        _set_state_object_name(widget, state_name)


def _muted(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setObjectName("mutedLabel")
    return lbl


class _ElidedValueLabel(QLabel):
    """Single-line status label that elides middle text cleanly on resize."""

    def __init__(self, text: str = "—", min_width: int = 80, parent: QWidget | None = None):
        super().__init__(parent)
        self._full_text = ""
        self._custom_tooltip = ""
        self.setMinimumWidth(min_width)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.set_full_text(text)

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str, tooltip: str | None = None) -> None:
        clean = (text or "").replace("...", "…")
        tip = (tooltip if tooltip is not None else clean).replace("...", "…")
        self._full_text = clean
        self._custom_tooltip = tip
        self.setToolTip(tip)
        self._refresh_elision()

    def setText(self, text: str) -> None:  # noqa: N802
        self.set_full_text(text)

    def _refresh_elision(self) -> None:
        if not self.isVisible() or self.width() <= 4:
            super().setText(self._full_text)
            return
        avail = max(32, self.contentsRect().width() - 4)
        elided = (
            self.fontMetrics()
            .elidedText(self._full_text, Qt.ElideMiddle, avail)
            .replace("...", "…")
        )
        super().setText(elided)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh_elision()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._refresh_elision()


class _LiteralAmpersandButton(QPushButton):
    """QPushButton that renders ``&`` literally without altering ``text()``."""

    def initStyleOption(self, option) -> None:  # noqa: N802
        super().initStyleOption(option)
        if "&" in option.text:
            option.text = option.text.replace("&", "&&")

    def sizeHint(self):  # noqa: N802
        sh = super().sizeHint()
        n_amp = self.text().count("&")
        if n_amp > 0:
            sh.setWidth(
                sh.width() + n_amp * (self.fontMetrics().horizontalAdvance("&") + 2)
            )
        return sh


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
    _DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "mc_runs"
    _FLUSH_INTERVAL_MS = 30
    _META_UPDATE_INTERVAL_S = 1.0
    _RATE_WINDOW_S = 8.0
    _MACOS_DYLD_CANDIDATES = (
        "/Applications/TOPAS/OpenTOPAS-install/lib",
        "/Applications/GEANT4/geant4-install/lib",
        str(Path.home() / "topas_install" / "lib"),
        str(Path.home() / "miniconda3" / "envs" / "topas_build" / "lib"),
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
        self._updating_workflow = False
        self._cfg = {
            "topas_path": "",
            "parameter_file": "",
            "aperture_file": "",
            "phsp_file": "",
            "template_file": "",
            "aperture_dir": "",
            "output_dir": str(self._DEFAULT_OUTPUT_DIR),
            "auto_load_dose": False,
            "apply_position": False,
            "num_histories": 1_000_000,
            "override_histories": False,
            "num_threads": None,
            "beam_source_mode": "param",
            "trans_x": 0.0,
            "trans_y": 0.0,
            "trans_z": 0.0,
            "kv_dose_prep_dir": "",
            "use_kv_dose_prep": False,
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
        self.aperture_radius_cm: float | None = None
        self.topas_process = None
        self.preview_process = None

        self.beam_source_mode = self._cfg.get("beam_source_mode", "param") or "param"
        self.phsp_file = self._cfg.get("phsp_file", "") or ""
        self.template_file = self._cfg.get("template_file", "") or ""
        if not self.template_file and self._DEFAULT_TEMPLATE.exists():
            self.template_file = str(self._DEFAULT_TEMPLATE)
            self._cfg["template_file"] = self.template_file

        raw_out_dir = self._cfg.get("output_dir") or str(self._DEFAULT_OUTPUT_DIR)
        self.output_dir = os.path.abspath(os.path.expanduser(str(raw_out_dir)))
        self._cfg["output_dir"] = self.output_dir

        self._auto_load_dose = bool(self._cfg.get("auto_load_dose", False))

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
        raw_kv_dir = str(self._cfg.get("kv_dose_prep_dir", "") or "")
        if (
            raw_kv_dir
            and os.path.isdir(raw_kv_dir)
            and os.path.isfile(os.path.join(raw_kv_dir, "ct_hu_body_masked.nii.gz"))
        ):
            self.kv_dose_prep_dir: str = raw_kv_dir
            self.use_kv_dose_prep: bool = bool(self._cfg.get("use_kv_dose_prep", False))
        else:
            self.kv_dose_prep_dir = ""
            self.use_kv_dose_prep = False
            self._cfg["kv_dose_prep_dir"] = ""
            self._cfg["use_kv_dose_prep"] = False
        self.kv_dose_prep_summary: dict | None = (
            self._load_kv_summary(self.kv_dose_prep_dir) if self.kv_dose_prep_dir else None
        )
        self._phsp_temp_run_file = None
        self._qt_preview_file = None
        self._run_dir: str | None = None
        self._last_output_ts: str | None = None
        self.last_dose_output: str | None = None
        self.last_dose_summary: dict | None = None
        self.last_uncertainty_output: str | None = None
        self.last_records_output: str | None = None
        self.last_records: dict | None = None
        self._last_composed_run_text: str = ""
        self._last_wall_s: float | None = None
        self._last_rate_hps: float | None = None
        self._ap_library: list[str] = []
        self._source_meta_cache: tuple[str, float, dict] | None = None
        self._phsp_header_cache: tuple[str, float, dict | None] | None = None
        self._ap_info_cache: tuple[str, float, dict | None] | None = None

        # High-speed batched stdout streaming & live progress / throughput state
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
        self._last_meta_update_mono: float | None = None
        self._history_samples: deque[tuple[float, int]] = deque()
        self._first_history_mono: float | None = None
        self._smoothed_rate_hps: float | None = None
        self._last_rate_sample: tuple[float, int] | None = None
        self._last_rate_hist: int = 0
        self._displayed_eta_s: float | None = None
        self._last_eta_mono: float | None = None

        super().__init__(app)

        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(self._FLUSH_INTERVAL_MS)
        self._flush_timer.timeout.connect(self._on_run_tick)

        self._console_sig.connect(self._append_console)
        self._flush_wake_sig.connect(self._flush_console_buffer)
        self._sim_done_sig.connect(self._on_sim_finished)
        self._update_labels()
        self._refresh_run_state()

    @property
    def auto_load_dose(self) -> bool:
        return bool(self._auto_load_dose)

    @auto_load_dose.setter
    def auto_load_dose(self, enabled: bool) -> None:
        self.set_auto_load_dose(bool(enabled), save=False)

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

    # ── Lifecycle & Workflow Readiness API ───────────────────────────────

    def is_running(self) -> bool:
        """Return True while a TOPAS simulation subprocess is actively running."""
        return self.topas_process is not None and self.topas_process.poll() is None

    def is_ready_to_run(self) -> bool:
        """Return True when executable, CT volume, and active beam source exist."""
        if not (self.topas_path and os.path.exists(self.topas_path)):
            return False
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            return False
        if self.beam_source_mode == "phsp":
            return bool(
                self.template_file
                and os.path.exists(self.template_file)
                and self.phsp_file
                and os.path.exists(self.phsp_file)
            )
        return bool(self.parameter_file and os.path.exists(self.parameter_file))

    def stop_all_processes(self) -> None:
        """Cleanly terminate any active simulation or Qt geometry preview process."""
        if hasattr(self, "_flush_timer"):
            self._flush_timer.stop()
        for attr in ("topas_process", "preview_process"):
            proc = getattr(self, attr, None)
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    if hasattr(proc, "terminate"):
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.5)
                        except Exception:
                            proc.kill()
                    else:
                        proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if attr == "preview_process":
                self.preview_process = None
        self._refresh_run_state()

    def _notify_workflow_status(self) -> None:
        if self._updating_workflow:
            return
        app = getattr(self, "app", None)
        if app is None:
            return
        self._updating_workflow = True
        try:
            if hasattr(app, "update_workflow_status"):
                app.update_workflow_status()
            if hasattr(app, "home_panel") and hasattr(app.home_panel, "refresh_status"):
                app.home_panel.refresh_status()
        except Exception:
            pass
        finally:
            self._updating_workflow = False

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

        # ── Left pane: Pre-Flight + Progress + Result Bar + Console ──────
        left_pane = QWidget()
        left_col = QVBoxLayout(left_pane)
        left_col.setContentsMargins(10, 6, 6, 8)
        left_col.setSpacing(6)

        self._preflight_box = QGroupBox("Pre-Flight Summary")
        self._preflight_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        pf_grid = QGridLayout(self._preflight_box)
        pf_grid.setContentsMargins(8, 6, 8, 6)
        pf_grid.setHorizontalSpacing(10)
        pf_grid.setVerticalSpacing(4)

        pf_specs = (
            (0, 0, "Executable", "_pf_exec"),
            (0, 2, "CT Volume", "_pf_ct"),
            (1, 0, "Mode & Source", "_pf_source"),
            (1, 2, "Aperture", "_pf_aperture"),
            (2, 0, "CAX Alignment", "_pf_cax"),
            (2, 2, "Histories / Threads", "_pf_runtime"),
        )
        self._pf_labels: list[_ElidedValueLabel] = []
        for row, col, caption, attr in pf_specs:
            cap_lbl = QLabel(caption)
            cap_lbl.setObjectName("fieldLabel")
            cap_lbl.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
            if col == 2:
                cap_lbl.setContentsMargins(8, 0, 0, 0)
            val_lbl = _ElidedValueLabel("—", min_width=80)
            val_lbl.setObjectName("statusEmpty")
            setattr(self, attr, val_lbl)
            self._pf_labels.append(val_lbl)
            pf_grid.addWidget(cap_lbl, row, col)
            pf_grid.addWidget(val_lbl, row, col + 1)
        pf_grid.setColumnMinimumWidth(1, 80)
        pf_grid.setColumnMinimumWidth(3, 80)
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

        # Collapsible / auto-shown Last Simulation Output banner
        self._result_bar = QGroupBox("Last Simulation Output")
        self._result_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        res_row = QHBoxLayout(self._result_bar)
        res_row.setContentsMargins(8, 4, 8, 4)
        res_row.setSpacing(8)

        self._lbl_result_summary = _ElidedValueLabel("—", min_width=80)
        self._lbl_result_summary.setObjectName("statusReady")
        res_row.addWidget(self._lbl_result_summary, 1)

        self._result_auto_load_cb = QCheckBox("Auto-load RT Dose")
        self._result_auto_load_cb.setChecked(self._auto_load_dose)
        self._result_auto_load_cb.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._result_auto_load_cb.setToolTip(
            "Automatically load newly scored DICOM RT Dose into CT and DVH when a simulation completes."
        )
        res_row.addWidget(self._result_auto_load_cb)

        self._btn_export_report = QPushButton("Export Report…")
        self._btn_export_report.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._btn_export_report.setToolTip(
            "Export an AAPM TG-268 RECORDS simulation report as Markdown (.md, with LaTeX table and Methods draft) or CSV (.csv)."
        )
        self._btn_export_report.clicked.connect(lambda: self._on_export_report())
        res_row.addWidget(self._btn_export_report)

        self._btn_load_last_dose = _LiteralAmpersandButton("Load into CT & DVH")
        self._btn_load_last_dose.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._btn_load_last_dose.setToolTip(
            "Load the latest simulated DICOM RT Dose directly into CT, DVH, and Film Gamma."
        )
        self._btn_load_last_dose.clicked.connect(self._on_load_last_dose)
        res_row.addWidget(self._btn_load_last_dose)

        self._btn_hide_result = QToolButton()
        self._btn_hide_result.setText("✕")
        self._btn_hide_result.setAutoRaise(True)
        self._btn_hide_result.setCursor(Qt.PointingHandCursor)
        self._btn_hide_result.setToolTip("Hide output summary")
        self._btn_hide_result.clicked.connect(lambda: self._result_bar.setVisible(False))
        res_row.addWidget(self._btn_hide_result)

        self._result_bar.setVisible(False)
        left_col.addWidget(self._result_bar)

        self.console_output = QPlainTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setMaximumBlockCount(5000)
        self.console_output.setPlaceholderText("TOPAS console output will appear here.")
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(11)
        self.console_output.setFont(mono)
        left_col.addWidget(self.console_output, 1)

        # ── Right sidebar: Scrollable sections + Pinned execution footer ─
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

        self._btn_default_template = QPushButton("Use Default Template")
        self._btn_default_template.setToolTip(
            "Reset to the built-in preclinical phase-space template (phsp_template_default.txt)."
        )
        self._btn_default_template.clicked.connect(self._on_use_default_template)
        tpl.addWidget(self._btn_default_template)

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

        # 3. Aperture (starts collapsed until an aperture is loaded or sent)
        self._aperture_section_body, s3 = self._collapsible_section(
            "Aperture", sb, expanded=False
        )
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
        self._pos_section_body, s4 = self._collapsible_section(
            "Patient Alignment", sb, expanded=False
        )
        self._btn_sync_ptv = QPushButton("Sync from Target (PTV)")
        self._btn_sync_ptv.setToolTip(
            "Align Patient/TransX and Patient/TransY so the CT tab's selected Target (PTV) centers on CAX."
        )
        self._btn_sync_ptv.clicked.connect(lambda: self.sync_cax_from_ptv(silent=False))
        s4.addWidget(self._btn_sync_ptv)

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
        self._lbl_pos_state.setVisible(False)
        s4.addWidget(self._lbl_pos_state)

        self._cb_kv_prep = QCheckBox("Use cradle-stripped kV CT")
        self._cb_kv_prep.setToolTip(
            "Use body-masked kV CT (-1000 HU exterior) and 4-material kV photoelectric parameters."
        )
        self._cb_kv_prep.setChecked(self.use_kv_dose_prep)
        self._cb_kv_prep.setEnabled(bool(self.kv_dose_prep_dir))
        self._cb_kv_prep.toggled.connect(self._on_kv_prep_toggled)
        s4.addWidget(self._cb_kv_prep)

        kv_row = QHBoxLayout()
        kv_row.setContentsMargins(0, 0, 0, 0)
        kv_row.setSpacing(6)
        self._btn_load_kv_prep = QPushButton("Load kV Prep…")
        self._btn_load_kv_prep.setToolTip(
            "Select a dose_inputs folder containing ct_hu_body_masked.nii.gz and dose_prep_summary.json."
        )
        self._btn_load_kv_prep.clicked.connect(self._on_load_kv_prep)
        self._btn_clear_kv_prep = QPushButton("Clear")
        self._btn_clear_kv_prep.setMaximumWidth(64)
        self._btn_clear_kv_prep.setToolTip("Clear kV dose preparation state.")
        self._btn_clear_kv_prep.clicked.connect(lambda: self.clear_kv_dose_prep())
        kv_row.addWidget(self._btn_load_kv_prep, 1)
        kv_row.addWidget(self._btn_clear_kv_prep)
        s4.addLayout(kv_row)

        self._lbl_kv_prep = _muted("None")
        s4.addWidget(self._lbl_kv_prep)
        self._update_kv_prep_ui()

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

        self._btn_output_dir = QPushButton("Output Folder…")
        self._btn_output_dir.setToolTip(
            "Choose folder where generated TOPAS run files and scored DICOM dose outputs are saved."
        )
        self._btn_output_dir.clicked.connect(self._on_select_output_dir)
        s6.addWidget(self._btn_output_dir)

        self._btn_open_output_dir = QPushButton("Open Output Folder")
        self._btn_open_output_dir.setToolTip(
            "Open the simulation output folder in your system file manager."
        )
        self._btn_open_output_dir.clicked.connect(self._on_open_output_dir)
        s6.addWidget(self._btn_open_output_dir)

        self._lbl_output_dir = _muted("")
        s6.addWidget(self._lbl_output_dir)

        self._auto_load_dose_cb = QCheckBox("Auto-load RT Dose")
        self._auto_load_dose_cb.setChecked(self._auto_load_dose)
        self._auto_load_dose_cb.setToolTip(
            "Automatically load newly scored DICOM RT Dose into CT and DVH when a simulation completes."
        )
        s6.addWidget(self._auto_load_dose_cb)

        sb.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Pinned execution footer — always visible below QScrollArea
        sidebar_pane = QWidget()
        sidebar_col = QVBoxLayout(sidebar_pane)
        sidebar_col.setContentsMargins(0, 0, 0, 0)
        sidebar_col.setSpacing(0)
        sidebar_col.addWidget(scroll, 1)
        sidebar_col.addWidget(self._separator())

        self._exec_footer = QWidget()
        self._exec_footer.setObjectName("mcExecFooter")
        footer_lay = QVBoxLayout(self._exec_footer)
        footer_lay.setContentsMargins(8, 6, 8, 8)
        footer_lay.setSpacing(4)

        self._btn_run = QPushButton("Run Simulation")
        self._btn_run.setObjectName("primaryButton")
        self._btn_run.clicked.connect(self._on_run_mc)
        footer_lay.addWidget(self._btn_run)

        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop_mc)
        footer_lay.addWidget(self._btn_stop)

        self._lbl_run_state = _muted("")
        footer_lay.addWidget(self._lbl_run_state)

        sidebar_col.addWidget(self._exec_footer)

        self._sync_threads_ui()
        self._sync_histories_ui()
        self._cb_histories.currentIndexChanged.connect(self._on_histories_changed)
        self._cb_sim_histories.currentIndexChanged.connect(self._on_sim_histories_changed)
        self._override_hist_cb.toggled.connect(self._on_override_histories_toggled)
        self._cb_threads.currentIndexChanged.connect(self._on_threads_changed)
        self._auto_load_dose_cb.toggled.connect(self._on_auto_load_dose_toggled)
        self._result_auto_load_cb.toggled.connect(self._on_auto_load_dose_toggled)

        if self.beam_source_mode == "phsp":
            self._rb_phsp_mode.setChecked(True)
        else:
            self._rb_param_mode.setChecked(True)
        self._apply_beam_source_visibility()
        self._refresh_aperture_library()
        self._on_apply_position_toggled(self._apply_pos_cb.isChecked())

        main_layout.addWidget(self._make_sidebar_splitter(left_pane, sidebar_pane))

    def showEvent(self, event):
        super().showEvent(event)
        self._update_labels()
        self._refresh_run_state()
        QTimer.singleShot(0, self._apply_preflight_elision)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_preflight_elision()

    def _apply_preflight_elision(self):
        for lbl in getattr(self, "_pf_labels", ()):
            lbl._refresh_elision()
        if hasattr(self, "_lbl_result_summary"):
            self._lbl_result_summary._refresh_elision()

    @staticmethod
    def _file_caption(path: str, prefix: str = "", empty: str = "None selected") -> str:
        if not path or not os.path.exists(path):
            return empty
        name = Path(path).name
        return f"{prefix}: {name}" if prefix else name

    def _is_default_template_selected(self) -> bool:
        if not self.template_file or not os.path.exists(self.template_file):
            return False
        if not self._DEFAULT_TEMPLATE.exists():
            return False
        try:
            tpl_path = Path(self.template_file)
            if tpl_path.resolve() == self._DEFAULT_TEMPLATE.resolve():
                return True
            if (
                tpl_path.name == self._DEFAULT_TEMPLATE.name
                and tpl_path.stat().st_size == self._DEFAULT_TEMPLATE.stat().st_size
                and tpl_path.read_bytes() == self._DEFAULT_TEMPLATE.read_bytes()
            ):
                return True
            return False
        except OSError:
            return os.path.abspath(self.template_file) == os.path.abspath(
                str(self._DEFAULT_TEMPLATE)
            )

    def _phsp_caption(self) -> str:
        if not self.phsp_file or not os.path.exists(self.phsp_file):
            return "None selected"
        name = Path(self.phsp_file).name
        hdr = self._inspect_phsp_header(self.phsp_file)
        if not hdr:
            return name
        parts = []
        if hdr.get("original_histories") is not None:
            parts.append(f"{hdr['original_histories']:,} histories")
        if hdr.get("scored_particles") is not None:
            parts.append(f"{hdr['scored_particles']:,} particles")
        if parts:
            return f"{name} ({' · '.join(parts)})"
        return name

    def _inspect_cached_aperture(self, ap_path: str | None = None) -> dict | None:
        target = ap_path if ap_path is not None else self.aperture_file
        if not target or not os.path.isfile(target):
            return None
        try:
            mtime = os.path.getmtime(target)
        except OSError:
            return None
        if (
            self._ap_info_cache is not None
            and self._ap_info_cache[0] == target
            and self._ap_info_cache[1] == mtime
        ):
            return self._ap_info_cache[2]
        try:
            info = inspect_ap_file(target)
        except (ValueError, OSError):
            info = None
        self._ap_info_cache = (target, mtime, info)
        return info

    def _aperture_rmax_conflict(self, ap_info: dict | None, meta: dict) -> tuple[bool, float | None, list[str]]:
        """Return ``(exceeds_rmax, min_rmax_mm, exceeded_components)``."""
        if not ap_info:
            return False, None, []
        rmax_map: dict[str, float] = meta.get("aperture_rmax_mm") or {}
        if not rmax_map:
            return False, None, []
        max_r = float(ap_info.get("max_radius_mm", 0.0))
        exceeded = [comp for comp, r_mm in rmax_map.items() if max_r >= r_mm]
        min_rmax = min(rmax_map.values())
        return bool(exceeded), min_rmax, exceeded

    def _update_labels(self):
        self._lbl_topas.setText(self._file_caption(self.topas_path, empty="Not configured"))
        self._lbl_topas.setToolTip(self.topas_path or "")

        self._lbl_param.setText(self._file_caption(self.parameter_file))
        self._lbl_param.setToolTip(self.parameter_file or "")

        self._lbl_phsp.setText(self._phsp_caption())
        self._lbl_phsp.setToolTip(self.phsp_file or "")

        self._lbl_template.setText(self._file_caption(self.template_file))
        self._lbl_template.setToolTip(self.template_file or "")
        if hasattr(self, "_btn_default_template"):
            show_reset = self._DEFAULT_TEMPLATE.exists() and not self._is_default_template_selected()
            self._btn_default_template.setVisible(show_reset)

        meta = self._inspect_source_metadata()
        if self.aperture_file and os.path.exists(self.aperture_file):
            ap_name = Path(self.aperture_file).name
            ap_info = self._inspect_cached_aperture(self.aperture_file)
            exceeds, min_rmax, exceeded_comps = self._aperture_rmax_conflict(ap_info, meta)
            if ap_info:
                dims_str = (
                    f"{ap_info['unique_points']} pts · "
                    f"{ap_info['width_mm']:.1f} × {ap_info['height_mm']:.1f} mm"
                )
                if exceeds and min_rmax is not None:
                    self._lbl_aperture.setText(
                        f"⚠ {ap_name} ({dims_str}) — max r {ap_info['max_radius_mm']:.1f} mm "
                        f"≥ RMax {min_rmax:g} mm"
                    )
                    c = theme.current_colors()
                    self._lbl_aperture.setStyleSheet(f"color: {c['warn']}; font-size: 11px; font-weight: 600;")
                    self._lbl_aperture.setToolTip(
                        f"{self.aperture_file}\n"
                        f"Aperture max radius ({ap_info['max_radius_mm']:.2f} mm) reaches or exceeds "
                        f"TsAperture RMax ({min_rmax:g} mm) on {', '.join(exceeded_comps)}."
                    )
                else:
                    self._lbl_aperture.setStyleSheet("")
                    self._lbl_aperture.setText(f"Aperture: {ap_name} ({dims_str})")
                    self._lbl_aperture.setToolTip(
                        f"{self.aperture_file}\n"
                        f"Vertices: {ap_info['unique_points']} · "
                        f"Span: {ap_info['width_mm']:.2f} × {ap_info['height_mm']:.2f} mm · "
                        f"Max radius: {ap_info['max_radius_mm']:.2f} mm"
                    )
            else:
                self._lbl_aperture.setStyleSheet("")
                self._lbl_aperture.setText(f"Aperture: {ap_name}")
                self._lbl_aperture.setToolTip(self.aperture_file)
        else:
            self._lbl_aperture.setStyleSheet("")
            self._lbl_aperture.setText("No aperture loaded")
            self._lbl_aperture.setToolTip("")

        if hasattr(self, "_lbl_output_dir"):
            out_name = Path(self.output_dir).name or self.output_dir
            self._lbl_output_dir.setText(f"Output: {out_name}/")
            self._lbl_output_dir.setToolTip(self.output_dir)

        active = self._active_param_path()
        self._btn_edit_param.setEnabled(bool(active and os.path.exists(active)))
        self._refresh_preflight_summary()

    # ── Source & Phase Space metadata & Pre-Flight readiness ─────────────

    def _inspect_phsp_header(self, phsp_path: str | None = None) -> dict | None:
        """Parse ``<stem>.header`` if present next to ``phsp_path`` (mtime-cached)."""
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
        result = inspect_phsp_header(target)
        self._phsp_header_cache = (header_path, mtime, result)
        return result

    def _inspect_source_metadata(self) -> dict:
        """Read lightweight cached metadata from the active template/parameter file."""
        empty = {"apertures": [], "aperture_rmax_mm": {}, "histories": None, "threads": None}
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

        meta = inspect_source_text(text)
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
            _set_label_state(self._pf_exec, "statusReady")
            self._pf_exec.set_full_text(
                f"✓ {Path(self.topas_path).name}",
                tooltip=f"TOPAS executable: {self.topas_path}",
            )
        elif self.topas_path:
            _set_label_state(self._pf_exec, "statusEmpty", warn=True)
            self._pf_exec.set_full_text(
                f"Missing ({Path(self.topas_path).name})",
                tooltip=f"Executable not found: {self.topas_path}",
            )
        else:
            _set_label_state(self._pf_exec, "statusEmpty")
            self._pf_exec.set_full_text("Not configured", tooltip="Select a TOPAS executable")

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
                tip_lines = [
                    f"Mode: Template + Phase Space",
                    f"Template: {self.template_file}",
                    f"Phase Space: {self.phsp_file}",
                ]
                if phsp_hdr:
                    if phsp_hdr.get("original_histories") is not None:
                        tip_lines.append(f"Original histories: {phsp_hdr['original_histories']:,}")
                    if phsp_hdr.get("scored_particles") is not None:
                        tip_lines.append(f"Scored particles: {phsp_hdr['scored_particles']:,}")
                    if phsp_hdr.get("max_kinetic_energy_mev") is not None:
                        tip_lines.append(
                            f"Max kinetic energy: {phsp_hdr['max_kinetic_energy_mev']:.2f} MeV"
                        )
                _set_label_state(self._pf_source, "statusReady")
                self._pf_source.set_full_text(
                    f"✓ Phase Space · {Path(self.template_file).name} + {Path(self.phsp_file).name}{avail_sfx}",
                    tooltip="\n".join(tip_lines),
                )
            elif tpl_ok:
                _set_label_state(self._pf_source, "statusEmpty")
                self._pf_source.set_full_text(
                    f"Phase Space · {Path(self.template_file).name} (load .phsp)",
                    tooltip=f"Template: {self.template_file}\nLoad a .phsp file to enable runs.",
                )
            else:
                _set_label_state(self._pf_source, "statusEmpty")
                self._pf_source.set_full_text(
                    "Phase Space · load template and .phsp",
                    tooltip="Select a TOPAS template and .phsp file.",
                )
        else:
            prm_ok = bool(self.parameter_file and os.path.exists(self.parameter_file))
            if prm_ok:
                _set_label_state(self._pf_source, "statusReady")
                self._pf_source.set_full_text(
                    f"✓ Parameter File · {Path(self.parameter_file).name}",
                    tooltip=f"Mode: Parameter File\nPath: {self.parameter_file}",
                )
            else:
                _set_label_state(self._pf_source, "statusEmpty")
                self._pf_source.set_full_text(
                    "Parameter File · none loaded",
                    tooltip="Load a self-contained TOPAS parameter file (.txt).",
                )

        # 3. CT Volume
        ct = getattr(self.app, "ct_panel", None)
        ct_img = getattr(ct, "image", None) if ct is not None else None
        has_kv = self._has_active_kv_prep()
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
            _set_label_state(self._pf_ct, "statusReady")
            if has_kv:
                self._pf_ct.set_full_text(
                    f"✓ {dim_str} (kV cradle-stripped)",
                    tooltip=f"kV dose prep: {self.kv_dose_prep_dir}\nExterior & stripped cradle set to -1000 HU.",
                )
            elif is_identity and has_dicom:
                self._pf_ct.set_full_text(
                    f"✓ {Path(src_dicom).name} ({dim_str})",
                    tooltip=f"DICOM CT: {src_dicom}\nGrid: {dim_str} (canonical LPS)",
                )
            elif not is_identity:
                self._pf_ct.set_full_text(
                    f"✓ {dim_str} (reoriented, DICOM export)",
                    tooltip=f"Reoriented CT ({dim_str}) — exported as canonical LPS DICOM into {self.output_dir}",
                )
            else:
                self._pf_ct.set_full_text(
                    f"✓ {dim_str} (NIfTI, DICOM export)",
                    tooltip=f"NIfTI CT ({dim_str}) — exported as canonical LPS DICOM into {self.output_dir}",
                )
        elif has_kv:
            _set_label_state(self._pf_ct, "statusReady")
            self._pf_ct.set_full_text(
                f"✓ {Path(self.kv_dose_prep_dir).name} (kV cradle-stripped)",
                tooltip=f"kV dose prep: {self.kv_dose_prep_dir}",
            )
        else:
            _set_label_state(self._pf_ct, "statusEmpty")
            self._pf_ct.set_full_text(
                "Template default (no CT loaded)",
                tooltip="No CT loaded in the CT tab; template Ge/Patient/DicomDirectory will be used.",
            )

        # 4. Aperture
        meta = self._inspect_source_metadata()
        ap_comps = meta["apertures"]
        if self.aperture_file and os.path.exists(self.aperture_file):
            ap_name = Path(self.aperture_file).name
            ap_info = self._inspect_cached_aperture(self.aperture_file)
            exceeds, min_rmax, exceeded_comps = self._aperture_rmax_conflict(ap_info, meta)
            dims_sfx = (
                f" ({ap_info['unique_points']} pts · {ap_info['width_mm']:.1f} × {ap_info['height_mm']:.1f} mm)"
                if ap_info
                else ""
            )
            active = self._active_param_path()
            if active and os.path.exists(active) and not ap_comps:
                _set_label_state(self._pf_aperture, "statusEmpty", warn=True)
                self._pf_aperture.set_full_text(
                    f"⚠ {ap_name} (no TsAperture in template)",
                    tooltip=f"{self.aperture_file}\nActive template contains no TsAperture component.",
                )
            elif exceeds and ap_info and min_rmax is not None:
                _set_label_state(self._pf_aperture, "statusEmpty", warn=True)
                self._pf_aperture.set_full_text(
                    f"⚠ {ap_name} (r={ap_info['max_radius_mm']:.1f} ≥ RMax {min_rmax:g} mm)",
                    tooltip=(
                        f"Aperture: {self.aperture_file}\n"
                        f"Span: {ap_info['width_mm']:.2f} × {ap_info['height_mm']:.2f} mm ({ap_info['unique_points']} pts)\n"
                        f"Max radius {ap_info['max_radius_mm']:.2f} mm ≥ RMax {min_rmax:g} mm "
                        f"on {', '.join(exceeded_comps)} — aperture extends to outer collimator rim!"
                    ),
                )
            elif len(ap_comps) == 1:
                _set_label_state(self._pf_aperture, "statusReady")
                self._pf_aperture.set_full_text(
                    f"✓ {ap_name}{dims_sfx} ({ap_comps[0]})",
                    tooltip=f"Aperture: {self.aperture_file}\nTarget component: {ap_comps[0]}",
                )
            elif len(ap_comps) > 1:
                _set_label_state(self._pf_aperture, "statusReady")
                self._pf_aperture.set_full_text(
                    f"✓ {ap_name}{dims_sfx}",
                    tooltip=(
                        f"Aperture: {self.aperture_file}\n"
                        f"Injected into {len(ap_comps)} TsAperture components: {', '.join(ap_comps)}"
                    ),
                )
            else:
                _set_label_state(self._pf_aperture, "statusReady")
                self._pf_aperture.set_full_text(
                    f"✓ {ap_name}{dims_sfx}",
                    tooltip=f"Aperture: {self.aperture_file}",
                )
        elif ap_comps:
            _set_label_state(self._pf_aperture, "statusEmpty")
            self._pf_aperture.set_full_text(
                f"Template default ({len(ap_comps)} TsAperture)",
                tooltip=f"Using template aperture InputFile on: {', '.join(ap_comps)}",
            )
        else:
            _set_label_state(self._pf_aperture, "statusEmpty")
            self._pf_aperture.set_full_text("None loaded", tooltip="No custom aperture (.ap) loaded.")

        # 5. CAX Alignment
        if self._apply_position_requested():
            dx = self._trans_x_spin.value()
            dy = self._trans_y_spin.value()
            _set_label_state(self._pf_cax, "statusReady")
            self._pf_cax.set_full_text(
                f"✓ Override ({dx:+.3f}, {dy:+.3f}) cm",
                tooltip=(
                    f"Ge/Patient/TransX = {dx:+.4f} cm ({dx * 10.0:+.2f} mm)\n"
                    f"Ge/Patient/TransY = {dy:+.4f} cm ({dy * 10.0:+.2f} mm)"
                ),
            )
        else:
            _set_label_state(self._pf_cax, "statusEmpty")
            self._pf_cax.set_full_text(
                "Template position",
                tooltip="Using Ge/Patient/TransX,Y from template (click Sync from Target (PTV) to align CAX).",
            )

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
        _set_label_state(
            self._pf_runtime,
            "statusReady" if active_ok else "statusEmpty",
        )
        self._pf_runtime.set_full_text(
            f"{hist_part} · {thr_part}",
            tooltip=f"{hist_part}\n{thr_part}\nOutput folder: {self.output_dir}",
        )

    # ── Setters & File selection slots ───────────────────────────────────

    def set_parameter_file(self, path: str, save: bool = True) -> None:
        self.parameter_file = path or ""
        self._cfg["parameter_file"] = self.parameter_file
        if save:
            self._save_cfg()
        self._update_labels()
        self._refresh_run_state()

    def set_template_file(self, path: str, save: bool = True) -> None:
        self.template_file = path or ""
        self._cfg["template_file"] = self.template_file
        if save:
            self._save_cfg()
        self._update_labels()
        self._refresh_run_state()

    def set_output_dir(self, path: str, save: bool = True) -> None:
        raw = path.strip() if path else ""
        resolved = (
            os.path.abspath(os.path.expanduser(raw))
            if raw
            else str(self._DEFAULT_OUTPUT_DIR)
        )
        self.output_dir = resolved
        self._cfg["output_dir"] = self.output_dir
        if save:
            self._save_cfg()
        self._update_labels()
        self._refresh_run_state()

    def set_auto_load_dose(self, enabled: bool, save: bool = True) -> None:
        self._auto_load_dose = bool(enabled)
        self._cfg["auto_load_dose"] = self._auto_load_dose
        for attr in ("_auto_load_dose_cb", "_result_auto_load_cb"):
            cb = getattr(self, attr, None)
            if cb is not None and cb.isChecked() != self._auto_load_dose:
                cb.blockSignals(True)
                cb.setChecked(self._auto_load_dose)
                cb.blockSignals(False)
        if save:
            self._save_cfg()

    def _on_auto_load_dose_toggled(self, checked: bool) -> None:
        self.set_auto_load_dose(checked, save=True)

    def _default_data_start_dir(self, subdir: str = "") -> str:
        if subdir:
            cand = self._PROJECT_ROOT / "data" / subdir
            if cand.is_dir():
                return str(cand)
        data_dir = self._PROJECT_ROOT / "data"
        if data_dir.is_dir():
            return str(data_dir)
        return str(self._PROJECT_ROOT)

    def _on_select_topas(self):
        start = os.path.dirname(self.topas_path) if self.topas_path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Select TOPAS Executable", start)
        if path:
            self.topas_path = path
            self._cfg["topas_path"] = path
            self._save_cfg()
            self._update_labels()
            self._refresh_run_state()
            self._show_status(f"TOPAS executable set: {Path(path).name}")

    def _on_select_param(self):
        start = (
            os.path.dirname(self.parameter_file)
            if self.parameter_file and os.path.isdir(os.path.dirname(self.parameter_file))
            else self._default_data_start_dir()
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select TOPAS Parameter File",
            start,
            "TOPAS files (*.txt);;All files (*)",
        )
        if path:
            self.set_parameter_file(path, save=True)
            self._show_status(f"Selected TOPAS parameter file: {Path(path).name}")

    def _on_use_default_template(self):
        if not self._DEFAULT_TEMPLATE.exists():
            QMessageBox.warning(
                self,
                "Default Template Missing",
                f"Default template not found:\n{self._DEFAULT_TEMPLATE}",
            )
            return
        self.set_template_file(str(self._DEFAULT_TEMPLATE), save=True)
        self._show_status(
            f"Restored default phase-space template: {self._DEFAULT_TEMPLATE.name}"
        )

    def _on_select_output_dir(self):
        start = (
            self.output_dir
            if self.output_dir and os.path.isdir(self.output_dir)
            else str(self._PROJECT_ROOT)
        )
        folder = QFileDialog.getExistingDirectory(
            self, "Select Simulation Output Folder", start
        )
        if folder:
            self.set_output_dir(folder, save=True)
            self._show_status(f"Monte Carlo output folder: {Path(folder).name}")

    def _on_open_output_dir(self):
        target = self.output_dir or str(self._DEFAULT_OUTPUT_DIR)
        try:
            Path(target).mkdir(parents=True, exist_ok=True)
            if sys.platform == "darwin":
                subprocess.Popen(["open", target])
            elif os.name == "nt":
                os.startfile(target)
            else:
                subprocess.Popen(["xdg-open", target])
        except OSError as err:
            QMessageBox.critical(
                self, "Open Folder Failed", f"Could not open output folder:\n{err}"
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
        start = (
            os.path.dirname(self.aperture_file)
            if self.aperture_file and os.path.isdir(os.path.dirname(self.aperture_file))
            else self._aperture_library_dir()
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select TOPAS Aperture",
            start,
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
        is_custom = idx == len(self._HISTORIES_PRESETS)
        for combo_attr in ("_cb_histories", "_cb_sim_histories"):
            combo = getattr(self, combo_attr, None)
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        if hasattr(self, "_lbl_histories"):
            self._lbl_histories.setText(
                f"{int(self.num_histories):,} histories" if is_custom else ""
            )
            self._lbl_histories.setVisible(is_custom)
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
        start = (
            os.path.dirname(self.phsp_file)
            if self.phsp_file and os.path.isdir(os.path.dirname(self.phsp_file))
            else self._default_data_start_dir()
        )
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
        start = (
            os.path.dirname(self.template_file)
            if self.template_file and os.path.isdir(os.path.dirname(self.template_file))
            else self._default_data_start_dir("topas_templates")
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select TOPAS Template",
            start,
            "TOPAS files (*.txt);;All files (*)",
        )
        if path:
            self.set_template_file(path, save=True)
            self._show_status(f"Selected TOPAS template: {Path(path).name}")

    def apply_cax_shift_mm(
        self,
        dx_mm: float,
        dy_mm: float,
        expand: bool = True,
    ) -> None:
        """Apply ``(dx_mm, dy_mm)`` patient shift in cm and refresh Pre-Flight Summary."""
        if expand and hasattr(self, "_pos_section_body"):
            self._pos_section_body._section_btn.setChecked(True)
        self._apply_pos_cb.setChecked(True)
        self._trans_x_spin.setValue(float(dx_mm) / 10.0)
        self._trans_y_spin.setValue(float(dy_mm) / 10.0)
        self._refresh_position_state()

    def sync_cax_from_ptv(self, silent: bool = False) -> bool:
        """Pull the active CT ``Target (PTV)`` BEV CAX shift into ``TransX,Y`` (cm)."""
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            if not silent:
                QMessageBox.information(
                    self,
                    "No CT Loaded",
                    "Load a CT volume in the CT tab first.",
                )
            return False

        ptv = getattr(ct, "ptv_name", None)
        structures = getattr(ct, "structures", None) or {}
        if not ptv or ptv not in structures:
            if not silent:
                QMessageBox.information(
                    self,
                    "No Target (PTV)",
                    "Select a Target (PTV) in the CT tab (Structures, Target PTV) first.",
                )
            return False

        shift = compute_ptv_cax_shift_mm(ct, ptv)
        if shift is None:
            if not silent:
                QMessageBox.warning(
                    self,
                    "No Contour Data",
                    f"Target (PTV) '{ptv}' contains no usable contour points.",
                )
            return False

        dx_mm, dy_mm = shift
        self.apply_cax_shift_mm(dx_mm, dy_mm, expand=True)
        self._show_status(
            f"Synced CAX from {ptv}: TransX = {self._trans_x_spin.value():+.3f} cm, "
            f"TransY = {self._trans_y_spin.value():+.3f} cm"
        )
        return True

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
        self._lbl_pos_state.setText("")
        self._lbl_pos_state.setVisible(False)
        self._refresh_run_state()

    # ── Preclinical kV Dose Preparation state ────────────────────────────

    @staticmethod
    def _load_kv_summary(dose_ready_dir: str) -> dict | None:
        if not dose_ready_dir:
            return None
        summary_path = Path(dose_ready_dir) / "dose_prep_summary.json"
        if not summary_path.is_file():
            return None
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except Exception:
            return None

    def _has_active_kv_prep(self) -> bool:
        return bool(
            getattr(self, "use_kv_dose_prep", False)
            and getattr(self, "kv_dose_prep_dir", "")
            and os.path.isfile(
                os.path.join(self.kv_dose_prep_dir, "ct_hu_body_masked.nii.gz")
            )
        )

    def _update_kv_prep_ui(self) -> None:
        has_dir = bool(
            self.kv_dose_prep_dir
            and os.path.isfile(
                os.path.join(self.kv_dose_prep_dir, "ct_hu_body_masked.nii.gz")
            )
        )
        if hasattr(self, "_cb_kv_prep"):
            self._cb_kv_prep.blockSignals(True)
            self._cb_kv_prep.setEnabled(has_dir)
            self._cb_kv_prep.setChecked(bool(has_dir and self.use_kv_dose_prep))
            self._cb_kv_prep.blockSignals(False)
        if hasattr(self, "_btn_clear_kv_prep"):
            self._btn_clear_kv_prep.setEnabled(has_dir)
        if hasattr(self, "_lbl_kv_prep"):
            if has_dir:
                folder = Path(self.kv_dose_prep_dir).name or self.kv_dose_prep_dir
                self._lbl_kv_prep.setText(
                    f"{folder} · 4 kV materials · -1000 HU exterior"
                )
                self._lbl_kv_prep.setToolTip(self.kv_dose_prep_dir)
            else:
                self._lbl_kv_prep.setText("None")
                self._lbl_kv_prep.setToolTip("")

    def set_kv_dose_prep(
        self,
        dose_ready_dir: str,
        summary: dict | None = None,
        enable: bool = True,
        save: bool = True,
    ) -> bool:
        """Register a kV dose_inputs folder for cradle-stripped Monte Carlo."""
        if not dose_ready_dir:
            self.clear_kv_dose_prep(save=save)
            return False
        ddir = os.path.abspath(os.path.expanduser(str(dose_ready_dir)))
        masked_ct = os.path.join(ddir, "ct_hu_body_masked.nii.gz")
        if not (os.path.isdir(ddir) and os.path.isfile(masked_ct)):
            return False
        resolved_summary = (
            dict(summary) if isinstance(summary, dict) else self._load_kv_summary(ddir)
        )
        self.kv_dose_prep_dir = ddir
        self.kv_dose_prep_summary = resolved_summary
        self.use_kv_dose_prep = bool(enable)
        self._cfg["kv_dose_prep_dir"] = self.kv_dose_prep_dir
        self._cfg["use_kv_dose_prep"] = self.use_kv_dose_prep
        if save:
            self._save_cfg()
        if self.app is not None:
            from panels.workspace import WorkspaceAPI

            WorkspaceAPI(self.app).set_kv_dose_prep(ddir, summary=resolved_summary)
        self._update_kv_prep_ui()
        self._refresh_run_state()
        return True

    def clear_kv_dose_prep(self, save: bool = True) -> None:
        """Clear kV Monte Carlo dose preparation directory and flags."""
        self.kv_dose_prep_dir = ""
        self.kv_dose_prep_summary = None
        self.use_kv_dose_prep = False
        self._cfg["kv_dose_prep_dir"] = ""
        self._cfg["use_kv_dose_prep"] = False
        if save:
            self._save_cfg()
        if self.app is not None:
            from panels.workspace import WorkspaceAPI

            WorkspaceAPI(self.app).clear_kv_dose_prep()
        self._update_kv_prep_ui()
        self._refresh_run_state()

    def _on_load_kv_prep(self) -> None:
        start = (
            self.kv_dose_prep_dir
            if self.kv_dose_prep_dir and os.path.isdir(self.kv_dose_prep_dir)
            else self._default_data_start_dir()
        )
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select kV Dose Prep Folder",
            start,
        )
        if not folder:
            return
        if not self.set_kv_dose_prep(folder, enable=True, save=True):
            QMessageBox.warning(
                self,
                "Invalid kV Dose Prep Folder",
                "Selected folder must contain ct_hu_body_masked.nii.gz.",
            )
            return
        self._show_status(f"Loaded kV dose prep: {Path(folder).name}")

    def _on_kv_prep_toggled(self, checked: bool) -> None:
        self.use_kv_dose_prep = bool(checked and self.kv_dose_prep_dir)
        self._cfg["use_kv_dose_prep"] = self.use_kv_dose_prep
        self._save_cfg()
        self._update_kv_prep_ui()
        self._refresh_run_state()

    def _kv_dose_prep_record(self) -> dict:
        ddir = self.kv_dose_prep_dir or ""
        masked = os.path.join(ddir, "ct_hu_body_masked.nii.gz") if ddir else ""
        mat_map = os.path.join(ddir, "kv_material_map.nii.gz") if ddir else ""
        rho_map = os.path.join(ddir, "mass_density_g_cm3.nii.gz") if ddir else ""
        has_masked = bool(masked and os.path.isfile(masked))
        summary = (self._load_kv_summary(ddir) if ddir else None) or self.kv_dose_prep_summary
        return {
            "enabled": bool(self.use_kv_dose_prep and has_masked),
            "dose_ready_dir": ddir or None,
            "ct_hu_body_masked": masked if has_masked else None,
            "kv_material_map": mat_map if (mat_map and os.path.isfile(mat_map)) else None,
            "mass_density_g_cm3": rho_map if (rho_map and os.path.isfile(rho_map)) else None,
            "dose_prep_summary": summary,
        }

    def _refresh_run_state(self):
        if not hasattr(self, "_btn_run"):
            return
        running = self.is_running()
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
            out_name = Path(self.output_dir).name or self.output_dir
            if running:
                msg = "Simulation running…"
            elif not target or not os.path.exists(target):
                msg = "Load a TOPAS template or parameter file."
            elif self.beam_source_mode == "phsp" and not (
                self.phsp_file and os.path.exists(self.phsp_file)
            ):
                msg = "Load a phase space file (.phsp)."
            elif not (self.topas_path and os.path.exists(self.topas_path)):
                msg = "Select a TOPAS executable above."
            else:
                msg = f"Output: {out_name}/"
            self._lbl_run_state.setText(msg)
            self._lbl_run_state.setToolTip(self.output_dir)

        self._refresh_preflight_summary()
        self._notify_workflow_status()

    # ── Aperture hand-off & validation ───────────────────────────────────

    def set_aperture_file(self, path: str, silent: bool = False, save: bool = True):
        """Register and validate a ``.ap`` file without modifying the source template."""
        self.aperture_file = path
        self._cfg["aperture_file"] = path
        if save:
            self._save_cfg()
        self.aperture_sent = True
        if hasattr(self, "_aperture_section_body"):
            self._aperture_section_body._section_btn.setChecked(True)

        try:
            ap_info = inspect_ap_file(path)
            self.aperture_radius_cm = float(ap_info["radius_cm"])
        except (ValueError, OSError) as exc:
            self._update_labels()
            self._notify(
                "Invalid Aperture",
                f"Aperture file appears invalid:\n{exc}",
                silent,
                "critical",
            )
        else:
            self._update_labels()
            meta = self._inspect_source_metadata()
            exceeds, min_rmax, exceeded_comps = self._aperture_rmax_conflict(ap_info, meta)
            dims_desc = (
                f"{ap_info['unique_points']} pts, "
                f"{ap_info['width_mm']:.1f} × {ap_info['height_mm']:.1f} mm"
            )
            if exceeds and min_rmax is not None:
                self._notify(
                    "Aperture Exceeds RMax",
                    f"'{Path(path).name}' ({dims_desc}) has max radius "
                    f"{ap_info['max_radius_mm']:.1f} mm ≥ RMax {min_rmax:g} mm on "
                    f"{', '.join(exceeded_comps)}.",
                    silent,
                    "warning",
                )
            else:
                self._notify(
                    "Aperture Loaded",
                    f"'{Path(path).name}' ({dims_desc}) ready — injected when previewing or running.",
                    silent,
                )
        self._refresh_run_state()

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
        return validate_aperture(path)

    # ── Run-file composition ─────────────────────────────────────────────

    def _active_param_path(self) -> str:
        if self.beam_source_mode == "phsp" and self.template_file:
            return self.template_file
        return self.parameter_file

    def _cleanup_phsp_temp(self):
        self._phsp_temp_run_file = None

    @staticmethod
    def _replace_source_histories(content: str, count: int) -> str:
        return replace_source_histories(content, count)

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
            log(f"  [Histories] override: {int(self.num_histories):,}\n")

        if not preview and self.num_threads is not None:
            content = _set_topas(
                content, "i:Ts/NumberOfThreads", str(int(self.num_threads))
            )
            thr_desc = "0 (auto)" if self.num_threads == 0 else str(self.num_threads)
            log(f"  [Threads] Ts/NumberOfThreads = {thr_desc}\n")

        if self.aperture_file and os.path.exists(self.aperture_file):
            names = find_aperture_components(content)
            if names:
                ap = os.path.abspath(self.aperture_file).replace("\\", "/")
                for name in names:
                    content = _set_topas(content, f"s:Ge/{name}/InputFile", f'"{ap}"')
                    content = _set_topas(
                        content, f"s:Ge/{name}/FileFormat", '"XYCoordinates"'
                    )
                log(
                    f"  [Aperture] {Path(self.aperture_file).name} applied to {', '.join(names)}\n"
                )
                ap_info = self._inspect_cached_aperture(self.aperture_file)
                rmax_map = inspect_aperture_rmax_mm(content, names)
                if ap_info and rmax_map:
                    min_rmax = min(rmax_map.values())
                    if ap_info["max_radius_mm"] >= min_rmax:
                        log(
                            f"  [Aperture warning] max radius {ap_info['max_radius_mm']:.1f} mm "
                            f"≥ RMax {min_rmax:g} mm\n"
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

        # Resolve template-relative includeFile / InputFile / DicomDirectory paths
        # before writing into self.output_dir so data/topas_templates/ stays untouched.
        source_dir = os.path.dirname(os.path.abspath(source))
        content = resolve_template_relative_paths(
            content,
            source_dir,
            extra_dirs=(str(self._PROJECT_ROOT / "data"), str(self._PROJECT_ROOT)),
        )

        ct = getattr(self.app, "ct_panel", None)
        if preview:
            patient_hl_cm = compute_ct_half_lengths_cm(ct, content)
            target_frame = compute_ptv_preview_frame_cm(ct, patient_hl_cm)
            log(
                f"  [Preview] CT wireframe box "
                f"{2.0 * patient_hl_cm[0]:.2f} × {2.0 * patient_hl_cm[1]:.2f} × "
                f"{2.0 * patient_hl_cm[2]:.2f} cm\n"
            )
            if target_frame is not None:
                log(
                    f"  [Preview] Target ({target_frame['name']}) wireframe box included\n"
                )
            return self._apply_preview_settings(
                content,
                patient_hl_cm=patient_hl_cm,
                target_frame=target_frame,
            )

        out_dir = self.output_dir or str(self._DEFAULT_OUTPUT_DIR)
        content = self._apply_dicom_directory(content, out_dir, dry_run=dry_run)
        if content is None:
            return None

        ct_img = getattr(ct, "image", None) if ct is not None else None
        if ct_img is not None:
            content, clamped_notes = clamp_show_specific_slices(
                content, ct_img.GetDimensions()
            )
            for note in clamped_notes:
                log(f"  [CT slice clamp] {note}\n")

        est_total = self._extract_total_histories(content)
        content, scaled_step = apply_adaptive_history_interval(content, est_total)
        if scaled_step is not None:
            log(
                f"  [Progress] Ts/ShowHistoryCountAtInterval = {scaled_step:,}\n"
            )

        return self._apply_output_names(content, dry_run=dry_run)

    def _write_generated(self, content: str, suffix: str) -> Path | None:
        source = Path(self._active_param_path())
        out_dir = Path(self.output_dir) if self.output_dir else self._DEFAULT_OUTPUT_DIR
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{source.stem}{suffix}"
            out.write_text(content, encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(
                self, "Write Failed", f"Could not write run file:\n{exc}"
            )
            return None
        return out

    @classmethod
    def _apply_preview_settings(
        cls,
        content: str,
        patient_hl_cm: Sequence[float] | None = None,
        target_frame: dict | None = None,
    ) -> str:
        content = convert_dicom_patient_to_preview_box(
            content,
            patient_hl_cm=patient_hl_cm,
            target_frame=target_frame,
        )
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
        content = inject_companion_uncertainty_scorer(content, ts)
        if not dry_run:
            self._last_output_ts = ts
            self._console_sig.emit(f"  [Output] tagged {ts}\n")
        return content

    @staticmethod
    def _write_kv_microct_hu_materials(
        out_path: Path,
        summary: dict | None,
        mat_arr: np.ndarray | None,
        rho_arr: np.ndarray | None,
    ) -> None:
        """Write TOPAS HU-to-material and mass-density calibration for 40-225 kVp micro-CT."""
        dc = summary.get("density_conversion", {}) if isinstance(summary, dict) else {}
        knots_hu = [float(v) for v in dc.get("knots_hu", [-1000.0, -98.0, 0.0, 100.0, 2500.0, 3300.0])]
        knots_rho = [
            float(np.clip(float(v), 0.0012, 2.20))
            for v in dc.get("knots_g_cm3", [0.0012, 0.93, 1.0, 1.06, 1.92, 2.2])
        ]
        if len(knots_hu) != len(knots_rho) or len(knots_hu) < 2:
            knots_hu = [-1000.0, -98.0, 0.0, 100.0, 2500.0, 3300.0]
            knots_rho = [0.0012, 0.93, 1.0, 1.06, 1.92, 2.2]

        rho_min = float(np.min(rho_arr)) if rho_arr is not None and rho_arr.size else min(knots_rho)
        rho_max = float(np.max(rho_arr)) if rho_arr is not None and rho_arr.size else max(knots_rho)
        rho_min = float(np.clip(rho_min, 0.0012, 2.20))
        rho_max = float(np.clip(rho_max, 0.0012, 2.20))

        hu_bounds = [int(round(v)) for v in knots_hu] + [int(round(knots_hu[-1])) + 1]
        n_dens_sec = len(hu_bounds) - 1
        offsets: list[str] = []
        factors: list[str] = []
        f_offsets: list[str] = []
        for idx in range(n_dens_sec - 1):
            dh = max(float(hu_bounds[idx + 1] - hu_bounds[idx]), 1.0)
            slope = (knots_rho[idx + 1] - knots_rho[idx]) / dh
            offsets.append(f"{knots_rho[idx]:.6f}")
            factors.append(f"{slope:.9f}")
            f_offsets.append(f"{-hu_bounds[idx]:.1f}")
        offsets.append(f"{knots_rho[-1]:.6f}")
        factors.append("0.0")
        f_offsets.append("0.0")

        n_corr = max(1, hu_bounds[-1] - hu_bounds[0])
        lines = [
            "# Preclinical kV (40-225 kVp) micro-CT HU-to-material and mass-density parameters",
            "# Generated by FLASH TPS Monte Carlo kV dose preparation",
            f"# Mass density range: [{rho_min:.4f}, {rho_max:.4f}] g/cm^3 (bounded within [0.0012, 2.20] g/cm^3)",
            "# Photoelectric kV material bins: 0=Air, 1=Lung, 2=G4_TISSUE_SOFT_ICRP, 3=G4_BONE_COMPACT_ICRU",
            "",
            's:Ge/Patient/ImagingToMaterialConverter = "Schneider"',
            "",
            f"dv:Ge/Patient/DensityCorrection = {n_corr} " + " ".join(["1.0"] * n_corr),
            "",
            f"iv:Ge/Patient/SchneiderHounsfieldUnitSections = {len(hu_bounds)} " + " ".join(str(v) for v in hu_bounds),
            f"uv:Ge/Patient/SchneiderDensityOffset = {n_dens_sec} " + " ".join(offsets),
            f"uv:Ge/Patient/SchneiderDensityFactor = {n_dens_sec} " + " ".join(factors),
            f"uv:Ge/Patient/SchneiderDensityFactorOffset = {n_dens_sec} " + " ".join(f_offsets),
            "",
            'sv:Ge/Patient/SchneiderElements = 13 "Hydrogen" "Carbon" "Nitrogen" "Oxygen" "Magnesium" "Phosphorus" "Sulfur" "Chlorine" "Argon" "Calcium" "Sodium" "Potassium" "Titanium"',
            "iv:Ge/Patient/SchneiderHUToMaterialSections = 6 -1000 -750 -150 250 3300 3301",
            "# 0=Air (HU [-1000, -750))",
            "uv:Ge/Patient/SchneiderMaterialsWeight1 = 13 0.0      0.0      0.755    0.232    0.0      0.0      0.0      0.0      0.013    0.0      0.0      0.0      0.0",
            "# 1=Lung (HU [-750, -150))",
            "uv:Ge/Patient/SchneiderMaterialsWeight2 = 13 0.103    0.105    0.031    0.749    0.0      0.002    0.003    0.003    0.0      0.0      0.002    0.002    0.0",
            "# 2=G4_TISSUE_SOFT_ICRP (HU [-150, 250))",
            "uv:Ge/Patient/SchneiderMaterialsWeight3 = 13 0.104472 0.23219  0.02488  0.630238 0.00013  0.00133  0.00199  0.00134  0.0      0.00023  0.00113  0.00199  0.0",
            "# 3=G4_BONE_COMPACT_ICRU (HU [250, 3300])",
            "uv:Ge/Patient/SchneiderMaterialsWeight4 = 13 0.064    0.278    0.027    0.410    0.002    0.070    0.002    0.0      0.0      0.147    0.0      0.0      0.0",
            "# High-HU bone clamp (HU > 3300)",
            "uv:Ge/Patient/SchneiderMaterialsWeight5 = 13 0.064    0.278    0.027    0.410    0.002    0.070    0.002    0.0      0.0      0.147    0.0      0.0      0.0",
        ]
        if mat_arr is not None and mat_arr.size:
            counts = [int(np.count_nonzero(mat_arr == idx)) for idx in range(4)]
            lines.append(
                f"# Bin voxel counts from kv_material_map.nii.gz: 0_Air={counts[0]} 1_Lung={counts[1]} 2_SoftTissue={counts[2]} 3_Bone={counts[3]}"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _export_kv_masked_dicom(self, ct, out_dir: str, dicom_dir: str, log) -> None:
        import nibabel as nib
        import utils

        masked_path = os.path.join(self.kv_dose_prep_dir, "ct_hu_body_masked.nii.gz")
        mat_path = os.path.join(self.kv_dose_prep_dir, "kv_material_map.nii.gz")
        rho_path = os.path.join(self.kv_dose_prep_dir, "mass_density_g_cm3.nii.gz")

        masked_nii = nib.load(masked_path)
        repaired_affine, _ = utils.repair_nifti_unit_sform_if_needed(masked_nii)
        masked_ijk = np.nan_to_num(
            np.asarray(masked_nii.dataobj, dtype=np.float32), nan=-1000.0
        )
        qfac_masked = -1.0 if float(masked_nii.header["pixdim"][0]) < 0.0 else 1.0

        mat_arr = (
            np.asarray(nib.load(mat_path).dataobj, dtype=np.uint8)
            if os.path.isfile(mat_path)
            else None
        )
        rho_arr = (
            np.clip(
                np.nan_to_num(
                    np.asarray(nib.load(rho_path).dataobj, dtype=np.float32), nan=0.0012
                ),
                0.0012,
                2.20,
            )
            if os.path.isfile(rho_path)
            else None
        )

        src_dicom_dir = getattr(ct, "dicom_series_path", None) if ct is not None else None
        has_source_dicom = bool(src_dicom_dir and os.path.isdir(src_dicom_dir))
        ct_img = getattr(ct, "image", None) if ct is not None else None

        if (
            ct_img is not None
            and masked_ijk.shape == tuple(int(d) for d in ct_img.GetDimensions())
            and not (float(getattr(ct, "_nifti_qfac", 1.0)) < 0.0 and qfac_masked > 0.0)
        ):
            ct_qfac = float(getattr(ct, "_nifti_qfac", 1.0))
            vol_ijk = (
                masked_ijk[:, :, ::-1]
                if (ct_qfac < 0.0 and qfac_masked < 0.0)
                else masked_ijk
            )
            arr_zyx = np.ascontiguousarray(
                np.round(np.transpose(vol_ijk, (2, 1, 0))).astype(np.int16)
            )
            sp = tuple(float(s) for s in ct_img.GetSpacing())
            org = tuple(float(o) for o in ct_img.GetOrigin())
            F, G, N = ct.F, ct.G, ct.N
        else:
            sp, org, F, G, N = utils.nifti_ras_affine_to_lps_geometry(repaired_affine)
            arr_zyx = np.ascontiguousarray(
                np.round(np.transpose(masked_ijk, (2, 1, 0))).astype(np.int16)
            )

        vtk_img = utils.arrays_to_vtk_image(arr_zyx, sp, org)
        log(f"  [CT/kV] exporting cradle-stripped LPS DICOM to {dicom_dir}/\n")
        utils.save_dicom(
            vtk_img,
            F,
            G,
            N,
            dicom_dir,
            getattr(ct, "reader", None) if ct is not None else None,
            dicom_series_path=src_dicom_dir if has_source_dicom else None,
        )

        mat_file = Path(out_dir or os.getcwd()) / "kv_microct_hu_materials.txt"
        summary = self._load_kv_summary(self.kv_dose_prep_dir) or self.kv_dose_prep_summary
        self._write_kv_microct_hu_materials(
            mat_file, summary, mat_arr, rho_arr
        )
        log(f"  [CT/kV] wrote {mat_file.name}\n")

    def _apply_dicom_directory(
        self, content: str, out_dir: str, dry_run: bool = False
    ) -> str | None:
        log = (lambda _msg: None) if dry_run else self._console_sig.emit
        ct = getattr(self.app, "ct_panel", None)
        if self._has_active_kv_prep():
            dicom_dir = os.path.join(out_dir or os.getcwd(), "dicom_kv_body_masked")
            if not dry_run:
                try:
                    Path(dicom_dir).parent.mkdir(parents=True, exist_ok=True)
                    self._export_kv_masked_dicom(ct, out_dir, dicom_dir, log)
                except Exception as exc:
                    QMessageBox.critical(
                        self,
                        "Export Failed",
                        f"Could not write kV body-masked DICOM series:\n{exc}",
                    )
                    return None
            if "# KV_MATERIAL_INCLUDE_PLACEHOLDER" in content:
                content = content.replace(
                    "# KV_MATERIAL_INCLUDE_PLACEHOLDER",
                    "includeFile = kv_microct_hu_materials.txt",
                )
            rel = os.path.abspath(dicom_dir).replace("\\", "/")
            return _set_topas(content, "s:Ge/Patient/DicomDirectory", f'"{rel}"')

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
                    Path(dicom_dir).parent.mkdir(parents=True, exist_ok=True)
                    log(f"  [CT] exporting {reason} CT as DICOM to {dicom_dir}/\n")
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
            f"Source template: {Path(source).name} (read-only — generated in {Path(self.output_dir).name}/)"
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
        if "TOPAS_G4_DATA_DIR" not in env:
            home_g4 = str(Path.home() / "G4Data")
            env["TOPAS_G4_DATA_DIR"] = (
                home_g4 if os.path.isdir(home_g4) else "/Applications/GEANT4/G4DATA"
            )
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
        hdr = (
            self._inspect_phsp_header(self.phsp_file)
            if self.beam_source_mode == "phsp"
            else None
        )
        return extract_total_histories(content, self.beam_source_mode, hdr)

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

    def _reset_progress_tracking(self) -> None:
        self._last_meta_update_mono = None
        self._history_samples.clear()
        self._first_history_mono = None
        self._smoothed_rate_hps = None
        self._last_rate_sample = None
        self._last_rate_hist = 0
        self._displayed_eta_s = None
        self._last_eta_mono = None

    def _record_history_sample(self, now_mono: float, history_count: int) -> None:
        if history_count <= 0:
            return
        if self._first_history_mono is None:
            self._first_history_mono = now_mono
        if self._history_samples and abs(now_mono - self._history_samples[-1][0]) < 1e-6:
            self._history_samples[-1] = (now_mono, history_count)
        else:
            self._history_samples.append((now_mono, history_count))
        while (
            len(self._history_samples) >= 2
            and (now_mono - self._history_samples[0][0]) > self._RATE_WINDOW_S
            and (self._history_samples[-1][0] - self._history_samples[1][0]) >= 1.0
        ):
            self._history_samples.popleft()

    def _sample_throughput_rate(self, now_mono: float, _elapsed_s: float = 0.0) -> float | None:
        if (
            self._current_history <= 0
            or self._first_history_mono is None
            or len(self._history_samples) < 2
        ):
            return None
        while (
            len(self._history_samples) >= 2
            and (now_mono - self._history_samples[0][0]) > self._RATE_WINDOW_S
            and (self._history_samples[-1][0] - self._history_samples[1][0]) >= 1.0
        ):
            self._history_samples.popleft()

        t_window_start, h_window_start = self._history_samples[0]
        t_latest, h_latest = self._history_samples[-1]
        if (t_latest - self._first_history_mono) < 1.0:
            return None
        dt_win = t_latest - t_window_start
        dh_win = h_latest - h_window_start
        if dt_win <= 1e-6 or dh_win <= 0:
            return self._smoothed_rate_hps

        window_rate = dh_win / dt_win
        if self._smoothed_rate_hps is None:
            self._smoothed_rate_hps = window_rate
            self._last_rate_hist = h_latest
            self._last_rate_sample = (t_latest, h_latest)
        elif h_latest != self._last_rate_hist:
            self._smoothed_rate_hps = 0.75 * self._smoothed_rate_hps + 0.25 * window_rate
            self._last_rate_hist = h_latest
            self._last_rate_sample = (t_latest, h_latest)
        return self._smoothed_rate_hps

    def _sample_stabilized_eta(
        self,
        now_mono: float,
        total: int | None,
        rate: float | None,
    ) -> float | None:
        if (
            rate is None
            or rate <= 0.0
            or total is None
            or total <= self._current_history
        ):
            self._displayed_eta_s = None
            self._last_eta_mono = None
            return None

        raw_eta = max(0.0, (total - self._current_history) / rate)
        prev_eta = self._displayed_eta_s
        prev_mono = self._last_eta_mono
        if prev_eta is None or prev_mono is None:
            eta = raw_eta
        else:
            dt = max(0.0, now_mono - prev_mono)
            stepped = max(0.0, prev_eta - dt)
            if abs(raw_eta - stepped) <= max(3.0, 0.12 * raw_eta):
                eta = stepped
            else:
                eta = 0.7 * stepped + 0.3 * raw_eta

        self._displayed_eta_s = max(0.0, eta)
        self._last_eta_mono = now_mono
        return self._displayed_eta_s

    def _update_progress_widgets(self, force: bool = False):
        if not hasattr(self, "_progress_bar"):
            return
        now_mono = time.monotonic()
        elapsed_s = (
            now_mono - self._sim_start_mono
            if self._sim_start_mono is not None
            else 0.0
        )

        if self._run_status == "Running":
            total = self._target_histories
            has_hist = self._current_history > 0 or self._saw_history_line
            if total and total > 0 and has_hist:
                permille = min(1000, int(round(1000.0 * self._current_history / total)))
                pct = min(100.0, 100.0 * self._current_history / total)
                self._progress_bar.setRange(0, 1000)
                self._progress_bar.setValue(permille)
                self._progress_bar.setTextVisible(True)
                self._progress_bar.setFormat(f"{pct:.0f}%")
            else:
                self._progress_bar.setRange(0, 0)
                self._progress_bar.setTextVisible(False)

            should_update_meta = (
                force
                or self._sim_start_mono is None
                or self._last_meta_update_mono is None
                or (now_mono - self._last_meta_update_mono) >= self._META_UPDATE_INTERVAL_S
            )
            if not should_update_meta:
                return

            self._last_meta_update_mono = now_mono
            el_txt = _format_elapsed(elapsed_s)
            run_prefix = f"Run {self._current_run} · " if self._current_run is not None else ""
            rate = self._sample_throughput_rate(now_mono, elapsed_s)
            eta_s = self._sample_stabilized_eta(now_mono, total, rate)
            rate_sfx = (
                format_throughput_eta(
                    self._current_history,
                    total,
                    max(elapsed_s, 1.0),
                    rate_hps=rate,
                    eta_s=eta_s,
                )
                if rate is not None and rate > 0
                else ""
            )
            if total and total > 0 and has_hist:
                self._lbl_progress_meta.setText(
                    f"{run_prefix}Elapsed {el_txt} · {self._current_history:,} / {total:,} histories{rate_sfx}"
                )
            elif total and total > 0:
                self._lbl_progress_meta.setText(
                    f"{run_prefix}Elapsed {el_txt} · 0 / {total:,} histories"
                )
            else:
                hist_sfx = (
                    f" · {self._current_history:,} histories{rate_sfx}"
                    if has_hist
                    else ""
                )
                self._lbl_progress_meta.setText(f"{run_prefix}Elapsed {el_txt}{hist_sfx}")

    def _parse_progress_from_chunk(self, chunk: str):
        updated = False
        prev_hist = self._current_history
        prev_saw = self._saw_history_line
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

        if self._current_history > prev_hist and self._current_history > 0:
            self._record_history_sample(time.monotonic(), self._current_history)

        if updated:
            force_meta = (
                (prev_hist == 0 and self._current_history > 0)
                or (not prev_saw and self._saw_history_line and self._current_history == 0)
            )
            self._update_progress_widgets(force=force_meta)

    def _on_run_mc(self):
        if not self._require_topas_executable():
            return
        if self.is_running():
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
        self._last_composed_run_text = content
        self._last_wall_s = None
        self._last_rate_hps = None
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
        self._reset_progress_tracking()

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
        self._update_progress_widgets(force=True)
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
            "Close via 'exit' in the TOPAS command prompt or closing the preview window.\n\n"
        )

    def _on_stop_mc(self):
        if self.is_running():
            self.topas_process.kill()
            self._console_sig.emit("\n--- Simulation Stopped by User ---\n")

    def _on_clear_console(self):
        self.console_output.clear()
        if self._run_status != "Running":
            self._set_run_badge("Idle")
            self._reset_progress_tracking()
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
        final_rate = self._smoothed_rate_hps
        self._sim_start_mono = None
        self._reset_progress_tracking()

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
            eff_rate = (
                final_rate
                if final_rate is not None and final_rate > 0
                else (hist_done / elapsed_s if hist_done > 0 and elapsed_s >= 0.5 else None)
            )
            rate_sfx = (
                f" ({format_display_rate(eff_rate)})"
                if eff_rate is not None and eff_rate > 0
                else ""
            )
            hist_sfx = f" · {hist_done:,} histories{rate_sfx}" if hist_done > 0 else ""
            self._lbl_progress_meta.setText(f"Completed in {el_txt}{hist_sfx}")
            self._last_wall_s = elapsed_s
            self._last_rate_hps = eff_rate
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

    # ── Dose output inspection, RECORDS sidecar & TPS handoff ────────────

    def _resolve_records_for_dose(self, dose_path: str) -> dict | None:
        """Return cached or sidecar ``_records.json`` metadata matching ``dose_path``."""
        fname = Path(dose_path).name
        if isinstance(self.last_records, dict) and self.last_records.get("dose_file") == fname:
            return self.last_records

        stem_path = os.path.splitext(str(dose_path))[0]
        cand_unc = f"{stem_path}_uncertainty.dcm"
        if os.path.isfile(cand_unc):
            self.last_uncertainty_output = cand_unc

        loaded = load_mc_records_for_dose(dose_path)
        if loaded is not None:
            self.last_records = loaded
            self.last_records_output = records_json_path_for_dose(dose_path)
            return loaded

        if os.path.isfile(cand_unc):
            built = build_mc_records(
                dose_dcm_path=dose_path,
                unc_dcm_path=cand_unc,
                composed_text=self._last_composed_run_text,
                console_text=self.console_output.toPlainText(),
                topas_executable=self.topas_path,
                beam_source_mode=self.beam_source_mode,
                phsp_file=self.phsp_file if self.beam_source_mode == "phsp" else None,
                aperture_file=self.aperture_file or None,
                app=self.app,
            )
            built["kv_dose_prep"] = self._kv_dose_prep_record()
            self.last_records = built
            return built
        return None

    def _update_last_dose_banner(self, dose_path: str) -> dict | None:
        """Inspect ``dose_path``, populate ``_result_bar``, and show it."""
        self.last_dose_output = str(dose_path)
        summary = inspect_dicom_dose(dose_path)
        self.last_dose_summary = summary
        records = self._resolve_records_for_dose(dose_path)
        sc = (records or {}).get("scoring") or {}
        infield_unc = sc.get("mean_infield_unc_pct")
        med_unc = sc.get("median_infield_unc_pct")
        ptv_unc = sc.get("ptv_mean_unc_pct")

        if not hasattr(self, "_result_bar"):
            return summary

        fname = Path(dose_path).name
        if summary is not None:
            nx, ny, nz = summary["grid_dims"]
            nz_vox = summary["nonzero_voxels"]
            max_str = format_dose_stat(summary["max_gy"], 3)
            mean_str = format_dose_stat(summary["mean_nonzero_gy"], 3)
            _set_label_state(
                self._lbl_result_summary,
                "statusReady" if nz_vox > 0 else "statusEmpty",
                warn=(nz_vox == 0),
            )
            unc_sfx = (
                f" · ±{infield_unc:.1f}% 1σ (≥50% Dmax)"
                if infield_unc is not None and nz_vox > 0
                else ""
            )
            label_txt = (
                f"✓ {fname} · {nx}×{ny}×{nz} · {nz_vox:,} scored voxels · Peak {max_str} Gy{unc_sfx}"
                if nz_vox > 0
                else f"⚠ {fname} · {nx}×{ny}×{nz} · 0 non-zero voxels"
            )
            tip_lines = [
                f"Dose file: {dose_path}",
                f"Grid: {nx} × {ny} × {nz} ({summary['total_voxels']:,} voxels)",
                f"Non-zero voxels: {nz_vox:,}",
                f"Peak raw dose: {max_str} Gy · Mean non-zero: {mean_str} Gy",
            ]
            if infield_unc is not None:
                med_part = f" (median ±{med_unc:.1f}%)" if med_unc is not None else ""
                tip_lines.append(
                    f"In-field uncertainty (≥50% Dmax): ±{infield_unc:.1f}% 1σ{med_part}"
                )
            if ptv_unc is not None:
                tip_lines.append(f"Target (PTV) mean uncertainty: ±{ptv_unc:.1f}% 1σ")
            if self.last_uncertainty_output and os.path.isfile(self.last_uncertainty_output):
                tip_lines.append(
                    f"Uncertainty file: {Path(self.last_uncertainty_output).name}"
                )
            self._lbl_result_summary.set_full_text(
                label_txt, tooltip="\n".join(tip_lines)
            )
        else:
            _set_label_state(self._lbl_result_summary, "statusReady")
            self._lbl_result_summary.set_full_text(
                f"✓ {fname} · Ready to load",
                tooltip=f"Dose file: {dose_path}",
            )

        self._result_bar.setVisible(True)
        return summary

    def _on_export_report(self, out_path: str | None = None) -> str | None:
        """Export AAPM TG-268 RECORDS report as Markdown (``.md``) or CSV (``.csv``)."""
        if isinstance(out_path, bool):
            out_path = None

        records = self.last_records
        if records is None and self.last_dose_output and os.path.isfile(self.last_dose_output):
            records = self._resolve_records_for_dose(self.last_dose_output)
            if records is None:
                records = build_mc_records(
                    dose_dcm_path=self.last_dose_output,
                    unc_dcm_path=self.last_uncertainty_output,
                    composed_text=self._last_composed_run_text,
                    console_text=self.console_output.toPlainText(),
                    topas_executable=self.topas_path,
                    beam_source_mode=self.beam_source_mode,
                    phsp_file=self.phsp_file if self.beam_source_mode == "phsp" else None,
                    aperture_file=self.aperture_file or None,
                    app=self.app,
                )
                records["kv_dose_prep"] = self._kv_dose_prep_record()
                self.last_records = records

        if records is None:
            QMessageBox.warning(
                self,
                "No Simulation Report",
                "Run a simulation or load a simulated dose output first.",
            )
            return None

        if out_path is None:
            base_dir = (
                os.path.dirname(self.last_dose_output)
                if self.last_dose_output
                else (self.output_dir or os.getcwd())
            )
            stem = (
                Path(self.last_dose_output).stem
                if self.last_dose_output
                else "mc_simulation"
            )
            default_target = os.path.join(base_dir, f"{stem}_report.md")
            chosen, selected_filter = QFileDialog.getSaveFileName(
                self,
                "Export Monte Carlo Report",
                default_target,
                "Markdown Report (*.md);;CSV Report (*.csv)",
            )
            if not chosen:
                return None
            if Path(chosen).suffix.lower() not in (".md", ".csv"):
                chosen += ".csv" if "CSV" in selected_filter else ".md"
            out_path = chosen

        try:
            written = export_records_report(records, out_path)
        except OSError as exc:
            QMessageBox.critical(
                self, "Export Failed", f"Could not write report:\n{exc}"
            )
            return None

        self._console_sig.emit(f"[RECORDS] Exported report: {written}\n")
        self._show_status(f"Saved Monte Carlo report: {Path(written).name}", 6000)
        return written

    def _on_load_last_dose(self):
        if not self.last_dose_output or not os.path.exists(self.last_dose_output):
            QMessageBox.warning(
                self,
                "Dose File Missing",
                "No simulated RT Dose file is available. Run a simulation or click Load Dose Output…",
            )
            return
        self._load_dose_into_tps(self.last_dose_output)

    def _load_dose_into_tps(self, dose_path: str) -> bool:
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return False

        self._update_last_dose_banner(dose_path)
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

        if hasattr(ct, "_refresh_rcf_gamma_window"):
            try:
                ct._refresh_rcf_gamma_window()
            except Exception:
                pass

        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

        is_norm = bool(hasattr(ct, "_is_dose_normalized") and ct._is_dose_normalized())
        if is_norm:
            rx = (
                float(ct.prescription_dose_spin.value())
                if hasattr(ct, "prescription_dose_spin")
                else float(getattr(ct, "prescription_dose", 0.0))
            )
            tgt = (
                float(ct.ref_target_spin.value())
                if hasattr(ct, "ref_target_spin")
                else float(getattr(ct, "ref_target_pct", 100.0))
            )
            status_msg = (
                f"RT Dose loaded into CT and DVH — auto-normalized to Rx ({rx:g} Gy at {tgt:g}%)"
            )
        else:
            max_d = getattr(ct, "_max_dose", None)
            raw_sfx = (
                f" (peak {format_dose_stat(max_d, 3)} Gy)"
                if max_d is not None and getattr(ct, "dose_image", None) is not None
                else ""
            )
            status_msg = (
                f"RT Dose loaded into CT and DVH — displaying raw Gy{raw_sfx}; normalize in Dose if needed"
            )

        self._console_sig.emit(f"[Dose Handoff] {status_msg}\n")
        self._show_status(status_msg, 8000)
        return True

    def _on_load_dose_output(self):
        ct = getattr(self.app, "ct_panel", None)
        if ct is None or getattr(ct, "image", None) is None:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return

        start_dir = ""
        for candidate in (
            self._run_dir or "",
            self.output_dir or "",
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
        """Locate the simulated DICOM dose output, update result bar, and load into TPS."""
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
                    + "\n(No DICOM RT Dose found: load manually via the CT Data section.)\n"
                )
            return

        dose_path = candidates[0]
        bin_pattern = (
            os.path.join(run_dir, "**", f"dose_unc_*{ts}*.bin")
            if ts
            else os.path.join(run_dir, "**", "dose_unc_*.bin")
        )
        bin_candidates = sorted(
            glob.glob(bin_pattern, recursive=True),
            key=os.path.getmtime,
            reverse=True,
        )
        hist_done = (
            self._current_history
            or self._target_histories
            or self._extract_total_histories(self._last_composed_run_text)
            or 1
        )
        unc_path: str | None = None
        if bin_candidates:
            try:
                unc_path = build_companion_uncertainty_dcm(
                    dose_path,
                    bin_candidates[0],
                    int(hist_done),
                    cleanup_binary=True,
                )
            except Exception as exc:
                self._console_sig.emit(
                    f"  [Uncertainty warning] Could not build companion DICOM: {exc}\n"
                )
            for extra_bin in bin_candidates:
                cleanup_binary_scorer_files(extra_bin)

        self.last_uncertainty_output = unc_path

        try:
            records = build_mc_records(
                dose_dcm_path=dose_path,
                unc_dcm_path=unc_path,
                composed_text=self._last_composed_run_text,
                console_text=self.console_output.toPlainText(),
                topas_executable=self.topas_path,
                beam_source_mode=self.beam_source_mode,
                phsp_file=self.phsp_file if self.beam_source_mode == "phsp" else None,
                aperture_file=self.aperture_file or None,
                histories_simulated=int(hist_done) if hist_done else None,
                wall_s=self._last_wall_s,
                rate_hps=self._last_rate_hps,
                app=self.app,
            )
            records["kv_dose_prep"] = self._kv_dose_prep_record()
            rec_path = save_mc_records(records, dose_path)
            self.last_records = records
            self.last_records_output = rec_path
            self._console_sig.emit(f"  [RECORDS] Saved {Path(rec_path).name}\n")
        except Exception as exc:
            self._console_sig.emit(
                f"  [RECORDS warning] Could not write metadata sidecar: {exc}\n"
            )

        self._update_last_dose_banner(dose_path)

        if self.auto_load_dose:
            ct = getattr(self.app, "ct_panel", None)
            if ct is not None and getattr(ct, "image", None) is not None:
                self._console_sig.emit(
                    f"Auto-loading simulated RT Dose: {Path(dose_path).name}\n"
                )
                self._load_dose_into_tps(dose_path)
            else:
                self._console_sig.emit(
                    f"Dose output ready: {dose_path}\n"
                    "(Load a CT volume, then click Load into CT & DVH.)\n"
                )
            return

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
                "(Load later via Load into CT & DVH, Load Dose Output…, or Load RT Dose… in the CT Data section.)\n"
            )
            return

        self._load_dose_into_tps(dose_path)
