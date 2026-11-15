"""Preclinical mouse CT auto-segmentation extension panel for FLASH TPS.

Supports CPU-first 3D inference with PyTorch/TorchScript, MONAI ``state_dict``
checkpoints, ONNX Runtime, nnU-Net v2 or custom CLI commands, and a zero-weight
built-in mouse body, lung, and skeleton HU segmenter, with interactive 2D slice
preview, morphological cleanup, NIfTI labelmap export, and one-click import into
the ``CT`` and ``DVH`` tabs via ``self.workspace.import_structures()``.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
    QStyleOptionButton, QStyleOptionToolButton, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout, QWidget,
)

import icons
from panels import auto_seg_engine as seg_engine
from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox
from panels.figures import (
    apply_mpl_theme, format_volume_cc, legible_color, safe_tight_layout, style_mpl_toolbar,
)
import theme

_WINDOW_PRESETS: dict[str, tuple[float, float] | None] = {
    "Soft Tissue": (-160.0, 240.0),
    "Lung": (-1350.0, 150.0),
    "Bone": (-450.0, 1050.0),
    "Auto": None,
}

_TABLE_COLS = (
    "Import", "Label", "Structure Name", "Largest CC",
    "Volume (mm³)", "Volume (cm³)", "Mean HU",
)


class _AmpPushButton(QPushButton):
    """QPushButton that renders literal '&' without mnemonic underlining."""

    def initStyleOption(self, option: QStyleOptionButton) -> None:
        super().initStyleOption(option)
        if "&" in option.text:
            option.text = option.text.replace("&", "&&")


class _AmpSectionButton(QToolButton):
    """Collapsible section header QToolButton that renders literal '&'."""

    def initStyleOption(self, option: QStyleOptionToolButton) -> None:
        super().initStyleOption(option)
        if "&" in option.text:
            option.text = option.text.replace("&", "&&")


class _WorkerSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(object, object, float)
    cancelled = Signal()
    failed = Signal(str)


def _swatch_icon(rgb: tuple[float, float, float]) -> QIcon:
    pix = QPixmap(12, 12)
    r, g, b = (max(0, min(255, int(round(float(c) * 255.0)))) for c in rgb[:3])
    pix.fill(QColor(r, g, b))
    return QIcon(pix)


def _mps_available() -> bool:
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


class AutoSegmentationPanel(BasePanel):
    """Preclinical mouse CT auto-segmentation, preview, and structure import tab."""

    key = "seg"
    title = "Segmentation"
    icon_name = "contours"
    auto_mount = True

    def _build(self) -> None:
        self._ct_hu: np.ndarray | None = None
        self._ct_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._ct_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ct_image_id: int | None = None
        self._loaded_labels: dict[int, dict[str, Any]] = {}
        self._raw_masks: dict[int, np.ndarray] = {}
        self._post_masks: dict[int, np.ndarray] = {}
        self._entries: dict[int, dict[str, Any]] = {}
        self._model_path: str = ""
        self._cancel_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._run_t0: float = 0.0
        self._last_prog_ui: float = 0.0
        self._updating_table: bool = False
        self._dirty: bool = True

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Left workspace: 2D Slice Preview + 1 Hz Status Strip + Organ Table
        left_split = QSplitter(Qt.Vertical)
        preview_box = QWidget()
        preview_lay = QVBoxLayout(preview_box)
        preview_lay.setContentsMargins(0, 0, 0, 0)
        preview_lay.setSpacing(0)

        bar = QWidget()
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(8, 6, 8, 4)
        bar_lay.setSpacing(8)
        self.orient_combo = QComboBox()
        self.orient_combo.addItems(["Axial", "Coronal", "Sagittal"])
        self.orient_combo.currentIndexChanged.connect(self._on_orientation_changed)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        self.slice_lbl = QLabel("0 / 0")
        self.slice_lbl.setMinimumWidth(58)
        self.win_combo = QComboBox()
        self.win_combo.addItems(list(_WINDOW_PRESETS.keys()))
        self.win_combo.currentIndexChanged.connect(self._redraw_preview)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setMaximumWidth(96)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.opacity_lbl = QLabel("45%")
        self.opacity_lbl.setMinimumWidth(34)

        bar_lay.addWidget(QLabel("Plane:"))
        bar_lay.addWidget(self.orient_combo)
        bar_lay.addWidget(QLabel("Slice:"))
        bar_lay.addWidget(self.slice_slider, 1)
        bar_lay.addWidget(self.slice_lbl)
        bar_lay.addWidget(QLabel("Window:"))
        bar_lay.addWidget(self.win_combo)
        bar_lay.addWidget(QLabel("Overlay:"))
        bar_lay.addWidget(self.opacity_slider)
        bar_lay.addWidget(self.opacity_lbl)
        preview_lay.addWidget(bar)

        self.figure = Figure(figsize=(7.6, 4.6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, preview_box)
        preview_lay.addWidget(self.canvas, 1)
        preview_lay.addWidget(self.toolbar)

        status_strip = QFrame()
        status_lay = QHBoxLayout(status_strip)
        status_lay.setContentsMargins(10, 5, 10, 5)
        status_lay.setSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setMaximumWidth(220)
        self.status_lbl = QLabel("Load a CT volume to run preclinical segmentation.")
        self.status_lbl.setObjectName("mutedLabel")
        status_lay.addWidget(self.progress_bar)
        status_lay.addWidget(self.status_lbl, 1)
        preview_lay.addWidget(status_strip)
        left_split.addWidget(preview_box)

        self.table = QTableWidget(0, len(_TABLE_COLS))
        for col, text in enumerate(_TABLE_COLS):
            it = QTableWidgetItem(text)
            align = Qt.AlignLeft if col in (0, 2, 3) else Qt.AlignRight
            it.setTextAlignment(align | Qt.AlignVCenter)
            self.table.setHorizontalHeaderItem(col, it)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        for col in (0, 1, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        for col in (2, 4, 5, 6):
            hdr.setSectionResizeMode(col, QHeaderView.Stretch)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.cellClicked.connect(self._on_table_row_clicked)
        left_split.addWidget(self.table)
        left_split.setSizes([540, 230])

        # ── Right scrollable sidebar + sticky Run / Stop footer
        sidebar_host = QWidget()
        sidebar_outer = QVBoxLayout(sidebar_host)
        sidebar_outer.setContentsMargins(0, 0, 0, 0)
        sidebar_outer.setSpacing(0)

        sb_inner = QWidget()
        sb = QVBoxLayout(sb_inner)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)
        self._build_sidebar_sections(sb)
        sb.addStretch(1)

        scroll = QScrollArea(widgetResizable=True, horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff)
        scroll.setWidget(sb_inner)
        sidebar_outer.addWidget(scroll, 1)

        sidebar_outer.addWidget(self._separator())
        footer = QWidget()
        footer_lay = QHBoxLayout(footer)
        footer_lay.setContentsMargins(8, 6, 8, 8)
        footer_lay.setSpacing(6)
        self.btn_run = QPushButton("Run Segmentation")
        self.btn_run.setObjectName("primaryButton")
        self.btn_run.setToolTip("Run 3D segmentation on the loaded CT volume.")
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("dangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("Cancel the active segmentation run.")
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        footer_lay.addWidget(self.btn_run, 1)
        footer_lay.addWidget(self.btn_stop, 0)
        sidebar_outer.addWidget(footer)

        root.addWidget(self._make_sidebar_splitter(left_split, sidebar_host, sidebar_side="right"))
        self._style_table_indicators()
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._on_backend_changed()
        self._on_spacing_mode_changed()
        self._on_patch_mode_changed()

    def _style_table_indicators(self) -> None:
        c = theme.current_colors()
        self.table.setStyleSheet(
            f"QTableWidget::indicator {{ width: 14px; height: 14px; "
            f"border: 1px solid {c['border_hi']}; border-radius: 3px; background: {c['bg_alt']}; }} "
            f"QTableWidget::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}"
        )

    def _amp_section(self, title: str, parent_layout: QVBoxLayout, expanded: bool = False):
        """Collapsible section header preserving literal '&' in Qt rendering."""
        wrap = QWidget()
        w_lay = QVBoxLayout(wrap)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(0)
        btn = _AmpSectionButton()
        btn.setObjectName("sectionHeader")
        btn.setProperty("_section_title", title)
        btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        btn.setText(f"{'▾' if expanded else '▸'}  {title}")
        icons.apply_section_header_icon(btn)
        btn.setCheckable(True)
        btn.setChecked(expanded)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        w_lay.addWidget(btn)

        body = QWidget()
        body.setObjectName("sectionBody")
        body._section_btn = btn
        body.setVisible(expanded)
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(6, 4, 6, 6)
        b_lay.setSpacing(4)
        w_lay.addWidget(body)
        parent_layout.addWidget(wrap)

        def _toggle(checked: bool) -> None:
            body.setVisible(checked)
            btn.setText(f"{'▾' if checked else '▸'}  {title}")

        btn.toggled.connect(_toggle)
        return body, b_lay

    def _build_sidebar_sections(self, sb: QVBoxLayout) -> None:
        # 1. Model
        _, sec_m = self._amp_section("Model", sb, expanded=True)
        self.backend_combo = QComboBox()
        self.backend_combo.addItems([
            "Built-in: Mouse Body, Lungs & Bone",
            "PyTorch / TorchScript (.pt, .pth)",
            "ONNX Runtime (.onnx)",
            "nnU-Net / Custom CLI",
        ])
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        sec_m.addWidget(QLabel("Backend"))
        sec_m.addWidget(self.backend_combo)

        self.btn_load_model = QPushButton("Load Model…")
        self.btn_load_model.setToolTip("Select a trained PyTorch, ONNX, or nnU-Net model.")
        self.btn_load_model.clicked.connect(self._on_load_model)
        sec_m.addWidget(self.btn_load_model)
        self.model_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        self.model_lbl.setVisible(False)
        sec_m.addWidget(self.model_lbl)

        self._arch_row = QWidget()
        arch_f = QFormLayout(self._arch_row)
        arch_f.setContentsMargins(0, 0, 0, 0)
        self.arch_combo = QComboBox()
        self.arch_combo.addItems(["Auto / TorchScript", "MONAI 3D UNet", "MONAI SegResNet", "MONAI DynUNet"])
        arch_f.addRow("Arch:", self.arch_combo)
        sec_m.addWidget(self._arch_row)

        self.cli_edit = QLineEdit()
        self.cli_edit.setPlaceholderText("Command with {input_nifti} {output_nifti}")
        sec_m.addWidget(self.cli_edit)

        self.btn_load_labels = QPushButton("Load Labels…")
        self.btn_load_labels.setToolTip("Load organ names and colors from .labels.csv or dataset.json.")
        self.btn_load_labels.clicked.connect(self._on_load_labels)
        sec_m.addWidget(self.btn_load_labels)
        self.btn_mouse_preset = QPushButton("Mouse Organ Preset")
        self.btn_mouse_preset.setToolTip("Apply the 9-organ preclinical mouse thorax and abdomen label preset.")
        self.btn_mouse_preset.clicked.connect(self._on_apply_mouse_preset)
        sec_m.addWidget(self.btn_mouse_preset)
        self.labels_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        self.labels_lbl.setVisible(False)
        sec_m.addWidget(self.labels_lbl)

        # 2. Preprocessing
        _, sec_pre = self._amp_section("Preprocessing", sb, expanded=False)
        pre_f = QFormLayout()
        pre_f.setContentsMargins(0, 0, 0, 0)
        self.spacing_combo = QComboBox()
        self.spacing_combo.addItems(["Keep CT spacing", "Resample (mm)"])
        self.spacing_combo.currentIndexChanged.connect(self._on_spacing_mode_changed)
        pre_f.addRow("Spacing:", self.spacing_combo)
        sec_pre.addLayout(pre_f)

        self._sp_widget = QWidget()
        sp_row = QHBoxLayout(self._sp_widget)
        sp_row.setContentsMargins(0, 0, 0, 0)
        sp_row.setSpacing(4)
        self.sp_x_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        self.sp_y_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        self.sp_z_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        for sp_w, tip in ((self.sp_x_spin, "X mm"), (self.sp_y_spin, "Y mm"), (self.sp_z_spin, "Z mm")):
            sp_w.setToolTip(f"Target voxel spacing ({tip}).")
            sp_row.addWidget(sp_w)
        sec_pre.addWidget(self._sp_widget)

        self.intensity_combo = QComboBox()
        self.intensity_combo.addItems([
            "Clip HU & Scale [0, 1]",
            "Clip HU & Z-Score",
            "Foreground Z-Score (nnU-Net CT)",
            "Raw HU",
        ])
        sec_pre.addWidget(QLabel("Intensity Normalization"))
        sec_pre.addWidget(self.intensity_combo)

        hu_f = QFormLayout()
        hu_f.setContentsMargins(0, 0, 0, 0)
        self.hu_min_spin = self._dspin(-3000.0, 3000.0, -1000.0, 0, 50.0)
        self.hu_max_spin = self._dspin(-3000.0, 5000.0, 1000.0, 0, 50.0)
        hu_f.addRow("HU Min:", self.hu_min_spin)
        hu_f.addRow("HU Max:", self.hu_max_spin)
        sec_pre.addLayout(hu_f)
        self.remove_bed_cb = QCheckBox("Remove mouse bed / holder", checked=True)
        sec_pre.addWidget(self.remove_bed_cb)

        # 3. CPU & Patch Inference
        _, sec_inf = self._amp_section("CPU & Patch Inference", sb, expanded=False)
        inf_f = QFormLayout()
        inf_f.setContentsMargins(0, 0, 0, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "MPS"] if _mps_available() else ["CPU"])
        self.threads_spin = NoScrollSpinBox()
        max_cpus = max(1, os.cpu_count() or 4)
        self.threads_spin.setRange(1, max_cpus)
        self.threads_spin.setValue(max(1, max_cpus // 2))
        self.patch_mode_combo = QComboBox()
        self.patch_mode_combo.addItems(["Sliding Window 3D", "Full Volume"])
        self.patch_mode_combo.currentIndexChanged.connect(self._on_patch_mode_changed)
        inf_f.addRow("Device:", self.device_combo)
        inf_f.addRow("CPU Threads:", self.threads_spin)
        inf_f.addRow("Patch Mode:", self.patch_mode_combo)
        sec_inf.addLayout(inf_f)

        self._patch_widget = QWidget()
        p_lay = QVBoxLayout(self._patch_widget)
        p_lay.setContentsMargins(0, 0, 0, 0)
        p_lay.setSpacing(4)
        p_lay.addWidget(QLabel("Patch Size X / Y / Z (voxels)"))
        p_row = QHBoxLayout()
        p_row.setContentsMargins(0, 0, 0, 0)
        p_row.setSpacing(4)
        self.patch_x_spin = self._ispin(8, 512, 96, 16)
        self.patch_y_spin = self._ispin(8, 512, 96, 16)
        self.patch_z_spin = self._ispin(8, 512, 96, 16)
        for pw in (self.patch_x_spin, self.patch_y_spin, self.patch_z_spin):
            p_row.addWidget(pw)
        p_lay.addLayout(p_row)
        ov_f = QFormLayout()
        ov_f.setContentsMargins(0, 0, 0, 0)
        self.overlap_spin = self._dspin(0.0, 0.75, 0.25, 2, 0.05)
        ov_f.addRow("Overlap:", self.overlap_spin)
        p_lay.addLayout(ov_f)
        sec_inf.addWidget(self._patch_widget)

        ax_f = QFormLayout()
        ax_f.setContentsMargins(0, 0, 0, 0)
        self.axis_order_combo = QComboBox()
        self.axis_order_combo.addItems(["ZYX (Standard)", "XYZ"])
        self.thresh_spin = self._dspin(0.05, 0.95, 0.50, 2, 0.05)
        ax_f.addRow("Axis Order:", self.axis_order_combo)
        ax_f.addRow("Binary Thresh:", self.thresh_spin)
        sec_inf.addLayout(ax_f)

        # 4. Postprocessing
        _, sec_post = self._amp_section("Postprocessing", sb, expanded=False)
        post_f = QFormLayout()
        post_f.setContentsMargins(0, 0, 0, 0)
        self.min_island_spin = self._dspin(0.0, 5000.0, 0.50, 2, 0.25)
        post_f.addRow("Min Island (mm³):", self.min_island_spin)
        sec_post.addLayout(post_f)
        self.fill_holes_cb = QCheckBox("Fill 3D holes", checked=False)
        sec_post.addWidget(self.fill_holes_cb)
        self.btn_reapply_post = QPushButton("Re-apply Postprocessing")
        self.btn_reapply_post.setToolTip("Re-run connected-component and hole cleanup without re-running model inference.")
        self.btn_reapply_post.clicked.connect(self.reapply_postprocessing)
        sec_post.addWidget(self.btn_reapply_post)

        # 5. Import & Export
        _, sec_io = self._amp_section("Import & Export", sb, expanded=True)
        self.replace_cb = QCheckBox("Replace existing structures with same name", checked=True)
        sec_io.addWidget(self.replace_cb)
        ptv_f = QFormLayout()
        ptv_f.setContentsMargins(0, 0, 0, 0)
        self.set_ptv_combo = QComboBox()
        self.set_ptv_combo.addItem("(Keep current)")
        ptv_f.addRow("Set Target (PTV):", self.set_ptv_combo)
        sec_io.addLayout(ptv_f)
        self.btn_import_ct = _AmpPushButton("Import to CT & DVH")
        self.btn_import_ct.setToolTip("Register checked segmented masks on the CT and DVH views.")
        self.btn_import_ct.clicked.connect(self.import_to_workspace)
        sec_io.addWidget(self.btn_import_ct)
        self.btn_export_nifti = QPushButton("Export Mask (NIfTI)…")
        self.btn_export_nifti.setToolTip("Save integer labelmap NIfTI and companion .labels.csv sidecar.")
        self.btn_export_nifti.clicked.connect(self._on_export_nifti)
        sec_io.addWidget(self.btn_export_nifti)

    @staticmethod
    def _dspin(lo: float, hi: float, val: float, dec: int, step: float) -> NoScrollDoubleSpinBox:
        sp = NoScrollDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    @staticmethod
    def _ispin(lo: int, hi: int, val: int, step: int) -> NoScrollSpinBox:
        sp = NoScrollSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    # ── Sidebar state & model/label loaders ──────────────────────────────

    def _backend_key(self) -> str:
        txt = self.backend_combo.currentText().lower()
        if "built-in" in txt:
            return "builtin"
        if "onnx" in txt:
            return "onnx"
        if "cli" in txt or "nnu-net" in txt:
            return "cli"
        return "pytorch"

    def _on_backend_changed(self) -> None:
        bk = self._backend_key()
        self._arch_row.setVisible(bk == "pytorch")
        self.cli_edit.setVisible(bk == "cli")
        self.btn_load_model.setEnabled(bk != "builtin")
        if bk == "builtin":
            self.model_lbl.setText("")
            self.model_lbl.setVisible(False)
            if not self._loaded_labels:
                self.labels_lbl.setText("")
                self.labels_lbl.setVisible(False)
        elif self._model_path:
            self.model_lbl.setText(Path(self._model_path).name)
            self.model_lbl.setVisible(True)
        else:
            self.model_lbl.setText("No model file selected")
            self.model_lbl.setVisible(True)

    def _on_spacing_mode_changed(self) -> None:
        self._sp_widget.setVisible(self.spacing_combo.currentIndex() == 1)

    def _on_patch_mode_changed(self) -> None:
        self._patch_widget.setVisible(self.patch_mode_combo.currentIndex() == 0)

    def set_model_path(self, path: str | Path) -> None:
        """Configure model file or folder path and auto-discover companion label metadata."""
        p = Path(path)
        self._model_path = str(p)
        suf = p.suffix.lower()
        if p.is_dir():
            self.backend_combo.setCurrentText("nnU-Net / Custom CLI")
        elif suf == ".onnx":
            self.backend_combo.setCurrentText("ONNX Runtime (.onnx)")
        elif suf in (".pt", ".pth", ".ts", ".ckpt"):
            self.backend_combo.setCurrentText("PyTorch / TorchScript (.pt, .pth)")
        self.model_lbl.setText(p.name)
        self.model_lbl.setVisible(True)
        disc, src = seg_engine.discover_model_labels(p)
        if disc:
            self._loaded_labels = disc
            self.labels_lbl.setText(f"{len(disc)} organs ({src.name})")
            self.labels_lbl.setVisible(True)

    def _on_load_model(self) -> None:
        if self._backend_key() == "cli":
            folder = QFileDialog.getExistingDirectory(self, "Select nnU-Net Model Folder")
            if folder:
                self.set_model_path(folder)
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Segmentation Model", "",
            "Models (*.pt *.pth *.ts *.ckpt *.onnx);;All Files (*)",
        )
        if path:
            self.set_model_path(path)

    def _on_load_labels(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Organ Labels", "", "Label Files (*.csv *.json);;All Files (*)"
        )
        if path:
            parsed = seg_engine.load_label_metadata(path)
            if parsed:
                self._loaded_labels = parsed
                self.labels_lbl.setText(f"{len(parsed)} organs ({Path(path).name})")
                self.labels_lbl.setVisible(True)

    def _on_apply_mouse_preset(self) -> None:
        self._loaded_labels = {k: dict(v) for k, v in seg_engine.MOUSE_ORGAN_PRESET.items()}
        self.labels_lbl.setText(f"Mouse Thorax & Abdomen ({len(self._loaded_labels)} organs)")
        self.labels_lbl.setVisible(True)
        if self._raw_masks:
            for lid, ent in self._entries.items():
                if lid in self._loaded_labels:
                    ent["name"] = self._loaded_labels[lid]["name"]
                    ent["color"] = self._loaded_labels[lid]["color"]
            self._populate_table()
            self._redraw_preview()

    def build_config(self) -> seg_engine.SegmentationConfig:
        """Assemble a ``SegmentationConfig`` from current sidebar controls."""
        resample = (
            (float(self.sp_x_spin.value()), float(self.sp_y_spin.value()), float(self.sp_z_spin.value()))
            if self.spacing_combo.currentIndex() == 1
            else None
        )
        return seg_engine.SegmentationConfig(
            backend=self._backend_key(),
            model_path=self._model_path,
            arch_hint=self.arch_combo.currentText(),
            cli_command=self.cli_edit.text().strip(),
            labels={k: dict(v) for k, v in self._loaded_labels.items()},
            resample_mm=resample,
            intensity_mode=self.intensity_combo.currentText(),
            hu_min=float(self.hu_min_spin.value()),
            hu_max=float(self.hu_max_spin.value()),
            remove_bed=bool(self.remove_bed_cb.isChecked()),
            device=self.device_combo.currentText().lower(),
            cpu_threads=int(self.threads_spin.value()),
            full_volume=(self.patch_mode_combo.currentIndex() == 1),
            patch_xyz=(int(self.patch_x_spin.value()), int(self.patch_y_spin.value()), int(self.patch_z_spin.value())),
            overlap=float(self.overlap_spin.value()),
            axis_order="XYZ" if self.axis_order_combo.currentText().startswith("XYZ") else "ZYX",
            binary_threshold=float(self.thresh_spin.value()),
        )

    # ── Execution, Progress, Postprocessing & Workspace Handoff ──────────

    def _validate_ready_to_run(self, cfg: seg_engine.SegmentationConfig) -> str | None:
        if not self.workspace.has_ct:
            return "Load a CT volume before running segmentation."
        if cfg.backend in ("pytorch", "onnx") and not (cfg.model_path and Path(cfg.model_path).is_file()):
            return "Select a valid model file before running inference."
        if cfg.backend == "cli" and not (cfg.cli_command or (cfg.model_path and Path(cfg.model_path).is_dir())):
            return "Provide a CLI command or select an nnU-Net model folder."
        return None

    def run_segmentation_sync(self) -> dict[str, np.ndarray]:
        """Run segmentation synchronously (used by automated tests and scripting)."""
        self._sync_ct_volume()
        cfg = self.build_config()
        err = self._validate_ready_to_run(cfg)
        if err:
            raise ValueError(err)
        assert self._ct_hu is not None
        t0 = time.monotonic()
        raw_masks, labels = seg_engine.run_auto_segmentation(
            self._ct_hu, self._ct_spacing, self._ct_origin, cfg
        )
        self._apply_raw_results(raw_masks, labels, time.monotonic() - t0)
        return dict(self.selected_masks())

    def _on_run_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._sync_ct_volume()
        cfg = self.build_config()
        err = self._validate_ready_to_run(cfg)
        if err:
            QMessageBox.warning(self, "Segmentation", err)
            return
        assert self._ct_hu is not None
        hu_copy = self._ct_hu.copy()
        sp, orig = self._ct_spacing, self._ct_origin

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self._run_t0 = time.monotonic()
        self._last_prog_ui = 0.0
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Starting segmentation on CPU…")
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)

        sigs = _WorkerSignals(self)
        sigs.progress.connect(self._on_worker_progress)
        sigs.finished.connect(self._on_worker_finished)
        sigs.cancelled.connect(self._on_worker_cancelled)
        sigs.failed.connect(self._on_worker_failed)
        self._active_signals = sigs

        def _target() -> None:
            t_start = time.monotonic()
            try:
                raw_masks, labels = seg_engine.run_auto_segmentation(
                    hu_copy, sp, orig, cfg,
                    progress_cb=lambda d, tot: sigs.progress.emit(int(d), int(tot)),
                    cancel_event=cancel_ev,
                )
                sigs.finished.emit(raw_masks, labels, time.monotonic() - t_start)
            except seg_engine.SegmentationCancelled:
                sigs.cancelled.emit()
            except Exception as exc:
                sigs.failed.emit(str(exc))

        self._worker_thread = threading.Thread(target=_target, name="AutoSegWorker", daemon=True)
        self._worker_thread.start()

    def _on_stop_clicked(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_lbl.setText("Cancelling segmentation…")

    def _on_worker_progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done not in (0, total) and (now - self._last_prog_ui) < 1.0:
            return
        self._last_prog_ui = now
        tot = max(1, int(total))
        self.progress_bar.setRange(0, tot)
        self.progress_bar.setValue(min(tot, max(0, int(done))))
        elapsed = max(now - self._run_t0, 1e-3)
        if done > 0 and tot > 1:
            rate = done / elapsed
            rem = max(0.0, (tot - done) / max(rate, 1e-6))
            mm, ss = divmod(int(round(rem)), 60)
            self.status_lbl.setText(f"Patch {done} / {tot} · {rate:.1f} patches/s · ETA {mm:02d}:{ss:02d}")
        else:
            self.status_lbl.setText(f"Running step {done} / {tot}…")

    def _finish_ui_run_state(self) -> None:
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._cancel_event = None

    def _on_worker_cancelled(self) -> None:
        self._finish_ui_run_state()
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Segmentation cancelled.")

    def _on_worker_failed(self, msg: str) -> None:
        self._finish_ui_run_state()
        self.progress_bar.setValue(0)
        self.status_lbl.setText(f"Segmentation failed: {msg}")
        QMessageBox.warning(self, "Segmentation Error", msg)

    def _on_worker_finished(self, raw_masks: dict, labels: dict, elapsed_s: float) -> None:
        self._finish_ui_run_state()
        self._apply_raw_results(raw_masks, labels, elapsed_s)

    def _apply_raw_results(self, raw_masks: dict[int, np.ndarray], labels: dict[int, dict[str, Any]], elapsed_s: float) -> None:
        self._raw_masks = {int(k): np.asarray(v, dtype=np.uint8) for k, v in raw_masks.items()}
        self._entries.clear()
        for lid in sorted(self._raw_masks):
            meta = labels.get(lid, {})
            name = str(meta.get("name") or f"Organ_{lid}")
            col = tuple(meta.get("color") or seg_engine.default_label_color(lid))
            default_lcc = name.lower() in ("mouse_body", "body", "heart", "liver", "brain")
            self._entries[lid] = {"name": name, "color": col, "import": True, "largest_cc": default_lcc}

        self.reapply_postprocessing()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_lbl.setText(f"Segmented {len(self._post_masks)} structures in {elapsed_s:.1f} s")
        self._jump_to_informative_slice()
        if self.app is not None and hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def reapply_postprocessing(self) -> None:
        """Re-apply island removal, largest-CC, and 3D hole filling on cached raw masks."""
        if not self._raw_masks or self._ct_hu is None:
            self._post_masks.clear()
            self._populate_table()
            self._redraw_preview()
            return
        min_mm3 = float(self.min_island_spin.value())
        fill_3d = bool(self.fill_holes_cb.isChecked())
        self._post_masks = {
            lid: seg_engine.postprocess_mask(
                raw, self._ct_spacing,
                keep_largest_cc=bool((self._entries.get(lid) or {}).get("largest_cc", False)),
                min_island_mm3=min_mm3,
                fill_holes_3d=fill_3d,
            )
            for lid, raw in self._raw_masks.items()
        }
        self._populate_table()
        self._redraw_preview()

    def _populate_table(self) -> None:
        self._updating_table = True
        lids = sorted(self._entries)
        self.table.setRowCount(len(lids))
        for row, lid in enumerate(lids):
            ent = self._entries[lid]
            mask = self._post_masks.get(lid)
            stats = (
                seg_engine.compute_structure_metrics(self._ct_hu, mask, self._ct_spacing)
                if (mask is not None and self._ct_hu is not None)
                else {"volume_mm3": 0.0, "volume_cc": 0.0, "mean_hu": 0.0}
            )
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if ent["import"] else Qt.Unchecked)
            chk.setIcon(_swatch_icon(ent["color"]))
            chk.setData(Qt.UserRole, lid)
            self.table.setItem(row, 0, chk)

            id_it = QTableWidgetItem(str(lid))
            id_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            id_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, 1, id_it)

            name_it = QTableWidgetItem(ent["name"])
            name_it.setFlags(Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, 2, name_it)

            lcc_it = QTableWidgetItem()
            lcc_it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            lcc_it.setCheckState(Qt.Checked if ent["largest_cc"] else Qt.Unchecked)
            self.table.setItem(row, 3, lcc_it)

            for col, txt in (
                (4, f"{stats['volume_mm3']:.1f}"),
                (5, format_volume_cc(stats["volume_cc"])),
                (6, f"{stats['mean_hu']:.0f}"),
            ):
                st_it = QTableWidgetItem(txt)
                st_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                st_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col, st_it)

        self._updating_table = False
        self._refresh_set_ptv_combo()

    def _refresh_set_ptv_combo(self) -> None:
        prev = self.set_ptv_combo.currentText()
        names = [self._entries[lid]["name"] for lid in sorted(self._entries) if self._entries[lid]["import"]]
        self.set_ptv_combo.blockSignals(True)
        self.set_ptv_combo.clear()
        self.set_ptv_combo.addItem("(Keep current)")
        for n in names:
            self.set_ptv_combo.addItem(n)
        if prev in names:
            self.set_ptv_combo.setCurrentText(prev)
        else:
            ptv_cand = next((n for n in names if "ptv" in n.lower() or "tumor" in n.lower()), None)
            if ptv_cand:
                self.set_ptv_combo.setCurrentText(ptv_cand)
        self.set_ptv_combo.blockSignals(False)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table:
            return
        row, col = item.row(), item.column()
        lid_item = self.table.item(row, 0)
        if lid_item is None:
            return
        lid = int(lid_item.data(Qt.UserRole))
        ent = self._entries.get(lid)
        if ent is None:
            return
        if col == 0:
            ent["import"] = item.checkState() == Qt.Checked
            self._refresh_set_ptv_combo()
            self._redraw_preview()
        elif col == 2:
            cleaned = item.text().strip() or f"Organ_{lid}"
            ent["name"] = cleaned
            self._refresh_set_ptv_combo()
            self._redraw_preview()
        elif col == 3:
            ent["largest_cc"] = item.checkState() == Qt.Checked
            if lid in self._raw_masks and self._ct_hu is not None:
                self._post_masks[lid] = seg_engine.postprocess_mask(
                    self._raw_masks[lid], self._ct_spacing,
                    keep_largest_cc=ent["largest_cc"],
                    min_island_mm3=float(self.min_island_spin.value()),
                    fill_holes_3d=bool(self.fill_holes_cb.isChecked()),
                )
                self._populate_table()
                self._redraw_preview()

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        lid_item = self.table.item(row, 0)
        if lid_item is None:
            return
        mask = self._post_masks.get(int(lid_item.data(Qt.UserRole)))
        if mask is None or not np.any(mask):
            return
        axis = self.orient_combo.currentIndex()
        proj_axes = tuple(i for i in range(3) if i != axis)
        counts = np.count_nonzero(mask, axis=proj_axes)
        if counts.max() > 0:
            self.slice_slider.setValue(int(np.argmax(counts)))

    def selected_masks(self) -> dict[str, np.ndarray]:
        """Return checked ``{structure_name: mask_zyx}`` ready for import or export."""
        out: dict[str, np.ndarray] = {}
        for lid in sorted(self._entries):
            ent = self._entries[lid]
            mask = self._post_masks.get(lid)
            if ent["import"] and mask is not None and np.any(mask):
                out[ent["name"]] = mask
        return out

    def selected_colors(self) -> dict[str, tuple[float, float, float]]:
        return {ent["name"]: ent["color"] for ent in self._entries.values() if ent["import"]}

    def import_to_workspace(self) -> list[str]:
        """Import checked segmented masks into the ``CT`` and ``DVH`` panels."""
        masks = self.selected_masks()
        if not masks:
            return []
        ptv_choice = self.set_ptv_combo.currentText()
        set_ptv = None if ptv_choice.startswith("(") else ptv_choice
        imported = self.workspace.import_structures(
            masks,
            colors=self.selected_colors(),
            replace_existing=bool(self.replace_cb.isChecked()),
            set_ptv=set_ptv,
        )
        self.workspace.show_status(f"Imported {len(imported)} segmented structures into CT and DVH.")
        return imported

    def _on_export_nifti(self) -> None:
        masks = self.selected_masks()
        if not masks:
            QMessageBox.information(self, "Export Mask", "Run segmentation and select at least one structure first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Segmentation Mask (NIfTI)", "mouse_segmentation.nii.gz",
            "NIfTI Volume (*.nii.gz *.nii)",
        )
        if path:
            nii_p, csv_p = seg_engine.export_labelmap_nifti(
                masks, path, self._ct_spacing, self._ct_origin, colors=self.selected_colors()
            )
            self.workspace.show_status(f"Exported {nii_p.name} and {csv_p.name}")

    # ── 2D Slice Preview & Lifecycle Hooks ───────────────────────────────

    def _sync_ct_volume(self) -> None:
        ct = getattr(self.app, "ct_panel", None) if self.app is not None else None
        img = getattr(ct, "image", None) if ct is not None else None
        img_id = id(img) if img is not None else None
        if img is None:
            self._ct_hu = None
            self._ct_image_id = None
            self._raw_masks.clear()
            self._post_masks.clear()
            self._entries.clear()
            self.progress_bar.setValue(0)
            self.slice_slider.setRange(0, 0)
            self.slice_lbl.setText("0 / 0")
            self.status_lbl.setText("Load a CT volume to run preclinical segmentation.")
            self._populate_table()
            return
        if img_id == self._ct_image_id and self._ct_hu is not None:
            return
        vol_info = self.workspace.ct_volume()
        if vol_info is None:
            return
        hu, sp, orig = vol_info
        if self._ct_image_id is not None and img_id != self._ct_image_id:
            self._raw_masks.clear()
            self._post_masks.clear()
            self._entries.clear()
            self.progress_bar.setValue(0)
            self._populate_table()
        self._ct_hu, self._ct_spacing, self._ct_origin = hu, sp, orig
        self._ct_image_id = img_id
        self._reset_slice_slider(center=True)
        z, y, x = hu.shape
        if not self._post_masks:
            self.status_lbl.setText(f"Ready · CT {x}×{y}×{z} ({sp[0]:.3g}×{sp[1]:.3g}×{sp[2]:.3g} mm)")

    def _axis_dim(self) -> int:
        if self._ct_hu is None:
            return 0
        return int(self._ct_hu.shape[self.orient_combo.currentIndex()])

    def _reset_slice_slider(self, center: bool = False) -> None:
        n = self._axis_dim()
        self.slice_slider.blockSignals(True)
        if n <= 0:
            self.slice_slider.setRange(0, 0)
            self.slice_slider.setValue(0)
            self.slice_lbl.setText("0 / 0")
        else:
            self.slice_slider.setRange(0, n - 1)
            val = (n // 2) if center else min(self.slice_slider.value(), n - 1)
            self.slice_slider.setValue(val)
            self.slice_lbl.setText(f"{val + 1} / {n}")
        self.slice_slider.blockSignals(False)

    def _jump_to_informative_slice(self) -> None:
        if not self._post_masks or self._ct_hu is None:
            return
        axis = self.orient_combo.currentIndex()
        proj_axes = tuple(i for i in range(3) if i != axis)
        non_body = [m for lid, m in self._post_masks.items() if "body" not in self._entries[lid]["name"].lower() and np.any(m)]
        target_list = non_body or [m for m in self._post_masks.values() if np.any(m)]
        if not target_list:
            return
        score = sum(np.count_nonzero(m, axis=proj_axes) for m in target_list)
        if int(np.max(score)) > 0:
            self.slice_slider.setValue(int(np.argmax(score)))

    def _on_orientation_changed(self) -> None:
        self._reset_slice_slider(center=True)
        self._jump_to_informative_slice()
        self._redraw_preview()

    def _on_slice_changed(self, val: int) -> None:
        n = self._axis_dim()
        self.slice_lbl.setText(f"{val + 1} / {n}" if n > 0 else "0 / 0")
        self._redraw_preview()

    def _on_opacity_changed(self, val: int) -> None:
        self.opacity_lbl.setText(f"{int(val)}%")
        self._redraw_preview()

    def _extract_2d(self, vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
        idx = max(0, min(int(idx), vol.shape[axis] - 1))
        if axis == 0:
            return vol[idx, :, :]
        if axis == 1:
            return vol[:, idx, :]
        return vol[:, :, idx]

    def _redraw_preview(self) -> None:
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        c = apply_mpl_theme(self.figure, ax)
        ax.grid(False)

        if self._ct_hu is None:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Load a CT volume to preview slices and segmented contours",
                    ha="center", va="center", transform=ax.transAxes, color=c["muted"])
            safe_tight_layout(self.figure, self.canvas)
            self.canvas.draw_idle()
            return

        axis = self.orient_combo.currentIndex()
        idx = self.slice_slider.value()
        sl_hu = self._extract_2d(self._ct_hu, axis, idx)
        sx, sy, sz = self._ct_spacing
        z_dim, y_dim, x_dim = self._ct_hu.shape
        if axis == 0:
            extent, origin, xlab, ylab = [0.0, x_dim * sx, y_dim * sy, 0.0], "upper", "R / L (mm)", "A / P (mm)"
        elif axis == 1:
            extent, origin, xlab, ylab = [0.0, x_dim * sx, 0.0, z_dim * sz], "lower", "R / L (mm)", "I / S (mm)"
        else:
            extent, origin, xlab, ylab = [0.0, y_dim * sy, 0.0, z_dim * sz], "lower", "A / P (mm)", "I / S (mm)"

        preset = _WINDOW_PRESETS.get(self.win_combo.currentText())
        if preset is None:
            fg = sl_hu[sl_hu > -950.0]
            vmin, vmax = (np.percentile(fg, [1.0, 99.5]) if fg.size >= 16 else (float(sl_hu.min()), float(sl_hu.max()) + 1.0))
        else:
            vmin, vmax = preset

        ax.imshow(sl_hu, cmap="gray", vmin=float(vmin), vmax=float(vmax), origin=origin, extent=extent, aspect="equal", interpolation="bilinear")

        alpha = float(self.opacity_slider.value()) / 100.0
        checked_lids = [lid for lid in sorted(self._entries) if self._entries[lid]["import"] and lid in self._post_masks]
        # Paint larger structures (e.g. Mouse_Body) first so internal organs remain clearly visible on top
        ordered_lids = sorted(checked_lids, key=lambda k: int(np.count_nonzero(self._post_masks[k])), reverse=True)

        if ordered_lids and alpha > 0.0:
            rgba = np.zeros((*sl_hu.shape, 4), dtype=np.float32)
            handles: list[Line2D] = []
            xs = np.linspace(extent[0], extent[1], sl_hu.shape[1])
            ys = np.linspace(extent[3], extent[2], sl_hu.shape[0]) if origin == "upper" else np.linspace(extent[2], extent[3], sl_hu.shape[0])
            for lid in ordered_lids:
                m2d = self._extract_2d(self._post_masks[lid], axis, idx) > 0
                if not np.any(m2d):
                    continue
                col = legible_color(self._entries[lid]["color"])
                fill_a = alpha * (0.28 if "body" in self._entries[lid]["name"].lower() else 0.52)
                rgba[m2d, 0], rgba[m2d, 1], rgba[m2d, 2], rgba[m2d, 3] = col[0], col[1], col[2], fill_a
                if not np.all(m2d):
                    ax.contour(xs, ys, m2d.astype(np.float32), levels=[0.5], colors=[col], linewidths=1.35)
                handles.append(Line2D([0], [0], color=col, lw=2.2, label=self._entries[lid]["name"]))
            ax.imshow(rgba, origin=origin, extent=extent, aspect="equal", interpolation="nearest")
            if handles:
                ax.legend(handles=handles, loc="upper right", frameon=True, facecolor=c["card"], edgecolor=c["border"], labelcolor=c["text"])

        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(f"{self.orient_combo.currentText()} Slice {idx + 1} / {self._axis_dim()}", pad=6)
        safe_tight_layout(self.figure, self.canvas)
        self.canvas.draw_idle()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_ct_volume()
        if self._dirty or self._ct_hu is not None:
            self._redraw_preview()

    def closeEvent(self, event) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        super().closeEvent(event)

    def is_ready(self) -> tuple[bool, str]:
        ok = bool(self.workspace.has_ct and self._post_masks)
        return ok, (f"{len(self._post_masks)} segmented structures" if ok else "Run segmentation on a loaded CT")

    def on_study_changed(self) -> None:
        ct = getattr(self.app, "ct_panel", None) if self.app is not None else None
        img = getattr(ct, "image", None) if ct is not None else None
        img_id = id(img) if img is not None else None
        if img_id != self._ct_image_id and (self._raw_masks or self._post_masks):
            self._raw_masks.clear()
            self._post_masks.clear()
            self._entries.clear()
            self.progress_bar.setValue(0)
            self._populate_table()
            if img is None:
                self._ct_hu = None
                self._ct_image_id = None
                self.status_lbl.setText("Load a CT volume to run preclinical segmentation.")
        if not self.isVisible():
            self._dirty = True
            return
        self._sync_ct_volume()
        self._redraw_preview()

    def save_state(
        self,
        study_dir: Path | None = None,
        study_stem: str | None = None,
    ) -> dict:
        state: dict[str, Any] = {
            "backend": self.backend_combo.currentText(),
            "model_path": self._model_path,
            "arch_hint": self.arch_combo.currentText(),
            "cli_command": self.cli_edit.text(),
            "spacing_mode": self.spacing_combo.currentText(),
            "resample_xyz": [float(self.sp_x_spin.value()), float(self.sp_y_spin.value()), float(self.sp_z_spin.value())],
            "intensity_mode": self.intensity_combo.currentText(),
            "hu_min": float(self.hu_min_spin.value()),
            "hu_max": float(self.hu_max_spin.value()),
            "remove_bed": bool(self.remove_bed_cb.isChecked()),
            "device": self.device_combo.currentText(),
            "cpu_threads": int(self.threads_spin.value()),
            "patch_mode": self.patch_mode_combo.currentText(),
            "patch_xyz": [int(self.patch_x_spin.value()), int(self.patch_y_spin.value()), int(self.patch_z_spin.value())],
            "overlap": float(self.overlap_spin.value()),
            "axis_order": self.axis_order_combo.currentText(),
            "binary_threshold": float(self.thresh_spin.value()),
            "min_island_mm3": float(self.min_island_spin.value()),
            "fill_holes_3d": bool(self.fill_holes_cb.isChecked()),
            "replace_existing": bool(self.replace_cb.isChecked()),
            "orientation": self.orient_combo.currentText(),
            "window_preset": self.win_combo.currentText(),
            "overlay_opacity": int(self.opacity_slider.value()),
        }
        if study_dir is not None and study_stem:
            npz_path = Path(study_dir) / f"{study_stem}_seg.npz"
            non_empty = {
                str(lid): m.astype(np.uint8)
                for lid, m in self._raw_masks.items()
                if m is not None and np.any(m)
            }
            if non_empty:
                try:
                    np.savez_compressed(npz_path, **non_empty)
                    state["seg_npz"] = npz_path.name
                    state["entries"] = {
                        str(lid): {
                            "name": str(self._entries[lid]["name"]),
                            "color": [float(c) for c in self._entries[lid]["color"]],
                            "import": bool(self._entries[lid]["import"]),
                            "largest_cc": bool(self._entries[lid]["largest_cc"]),
                        }
                        for lid in sorted(self._raw_masks)
                        if str(lid) in non_empty and lid in self._entries
                    }
                except Exception:
                    pass
            elif npz_path.exists():
                try:
                    npz_path.unlink()
                except OSError:
                    pass
        return state

    def load_state(self, state: dict, study_dir: Path | None = None) -> None:
        if not isinstance(state, dict):
            return
        self._model_path = str(state.get("model_path") or "")
        pairs = (
            (self.backend_combo, "setCurrentText", "backend"),
            (self.arch_combo, "setCurrentText", "arch_hint"),
            (self.cli_edit, "setText", "cli_command"),
            (self.spacing_combo, "setCurrentText", "spacing_mode"),
            (self.intensity_combo, "setCurrentText", "intensity_mode"),
            (self.hu_min_spin, "setValue", "hu_min"),
            (self.hu_max_spin, "setValue", "hu_max"),
            (self.remove_bed_cb, "setChecked", "remove_bed"),
            (self.device_combo, "setCurrentText", "device"),
            (self.threads_spin, "setValue", "cpu_threads"),
            (self.patch_mode_combo, "setCurrentText", "patch_mode"),
            (self.overlap_spin, "setValue", "overlap"),
            (self.axis_order_combo, "setCurrentText", "axis_order"),
            (self.thresh_spin, "setValue", "binary_threshold"),
            (self.min_island_spin, "setValue", "min_island_mm3"),
            (self.fill_holes_cb, "setChecked", "fill_holes_3d"),
            (self.replace_cb, "setChecked", "replace_existing"),
            (self.orient_combo, "setCurrentText", "orientation"),
            (self.win_combo, "setCurrentText", "window_preset"),
            (self.opacity_slider, "setValue", "overlay_opacity"),
        )
        for widget, setter, key in pairs:
            if key in state and state[key] is not None:
                widget.blockSignals(True)
                getattr(widget, setter)(state[key])
                widget.blockSignals(False)
        if isinstance(state.get("resample_xyz"), (list, tuple)) and len(state["resample_xyz"]) == 3:
            for sp_w, val in zip((self.sp_x_spin, self.sp_y_spin, self.sp_z_spin), state["resample_xyz"]):
                sp_w.blockSignals(True)
                sp_w.setValue(float(val))
                sp_w.blockSignals(False)
        if isinstance(state.get("patch_xyz"), (list, tuple)) and len(state["patch_xyz"]) == 3:
            for pw, val in zip((self.patch_x_spin, self.patch_y_spin, self.patch_z_spin), state["patch_xyz"]):
                pw.blockSignals(True)
                pw.setValue(int(val))
                pw.blockSignals(False)
        self.opacity_lbl.setText(f"{int(self.opacity_slider.value())}%")
        self._on_backend_changed()
        self._on_spacing_mode_changed()
        self._on_patch_mode_changed()

        self._raw_masks.clear()
        self._post_masks.clear()
        self._entries.clear()
        self.progress_bar.setValue(0)
        self._ct_image_id = None
        self._sync_ct_volume()

        seg_npz = state.get("seg_npz")
        if study_dir is not None and seg_npz and self._ct_hu is not None:
            npz_path = Path(study_dir) / str(seg_npz)
            if npz_path.is_file():
                try:
                    saved_entries = state.get("entries") or {}
                    with np.load(npz_path) as bundle:
                        for k in bundle.files:
                            lid = int(k)
                            arr = np.asarray(bundle[k], dtype=np.uint8)
                            if arr.shape != self._ct_hu.shape:
                                continue
                            self._raw_masks[lid] = arr
                            meta = saved_entries.get(str(lid)) or {}
                            name = str(meta.get("name") or f"Organ_{lid}")
                            raw_col = meta.get("color") or seg_engine.default_label_color(lid)
                            col = (float(raw_col[0]), float(raw_col[1]), float(raw_col[2]))
                            default_lcc = name.lower() in ("mouse_body", "body", "heart", "liver", "brain")
                            self._entries[lid] = {
                                "name": name,
                                "color": col,
                                "import": bool(meta.get("import", True)),
                                "largest_cc": bool(meta.get("largest_cc", default_lcc)),
                            }
                    if self._raw_masks:
                        self.reapply_postprocessing()
                        self.progress_bar.setRange(0, 100)
                        self.progress_bar.setValue(100)
                        self.status_lbl.setText(f"Segmented {len(self._post_masks)} structures (restored)")
                        self._jump_to_informative_slice()
                except Exception:
                    self._raw_masks.clear()
                    self._post_masks.clear()
                    self._entries.clear()
        if not self._raw_masks:
            self._populate_table()

        if self.isVisible():
            self._redraw_preview()
        else:
            self._dirty = True
