"""CT Viewer panel — VTK 2x2 MPR + 3D + RT overlays + sidebar controls.

Owns the entire CT visualisation pipeline: DICOM/NIfTI ingest, MPR reslicers,
3D smart-volume mapper, isosurface, RTStruct/NIfTI segmentation overlays,
RTDose colourwash + isodose lines, save NIfTI / DICOM exporters.
Reads ``self.app.recents`` and writes to ``self.app.statusBar()`` /
``self.app.home_panel.refresh_status()``.
"""

import csv
import os

import numpy as np
import vtk
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils
from panels.base import BasePanel, NoScrollDoubleSpinBox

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

VIEWPORTS = {
    "Axial": (0.0, 0.5, 0.5, 1.0),
    "Coronal": (0.5, 0.5, 1.0, 1.0),
    "Sagittal": (0.0, 0.0, 0.5, 0.5),
    "3D": (0.5, 0.0, 1.0, 0.5),
}


def _nifti_label_metadata(path):
    """Return label names/colors from a Slicer ``.labels.csv`` sidecar.

    A segmentation named ``Segmentation.nii`` or ``Segmentation.nii.gz`` is
    paired with ``Segmentation.labels.csv``. Missing or malformed metadata is
    ignored per row so the NIfTI labelmap still loads with generic names.
    """
    lower_path = path.lower()
    if lower_path.endswith(".nii.gz"):
        sidecar = path[:-7] + ".labels.csv"
    elif lower_path.endswith(".nii"):
        sidecar = path[:-4] + ".labels.csv"
    else:
        sidecar = os.path.splitext(path)[0] + ".labels.csv"
    if not os.path.isfile(sidecar):
        return {}, None

    metadata = {}
    try:
        with open(sidecar, newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                try:
                    label = int(row.get("LabelValue", ""))
                except (TypeError, ValueError):
                    continue
                name = (row.get("Name") or "").strip()
                color = None
                try:
                    rgb = [float(row[f"Color_{channel}"]) for channel in "RGB"]
                    if all(np.isfinite(c) and 0.0 <= c <= 255.0 for c in rgb):
                        # Slicer writes 0-255, some tools write 0-1.  Anything
                        # above 1.0 settles it; an all-<=1.0 row is read as
                        # already normalized, since RGB(1,0,0) on a 0-255 scale
                        # (near-black) is far less likely than normalized red.
                        scale = 255.0 if max(rgb) > 1.0 else 1.0
                        color = tuple(c / scale for c in rgb)
                except (KeyError, TypeError, ValueError):
                    pass
                metadata[label] = {"name": name, "color": color}
    except (OSError, UnicodeError, csv.Error):
        return {}, sidecar
    return metadata, sidecar



class CTViewerPanel(BasePanel):
    title = "CT"

    _ISODOSE_LEVELS = [
        (1.10, (1.0, 0.0, 0.5)),
        (1.00, (1.0, 0.0, 0.0)),
        (0.95, (1.0, 1.0, 0.0)),
        (0.80, (0.0, 1.0, 0.0)),
        (0.50, (0.0, 1.0, 1.0)),
        (0.20, (0.0, 0.0, 1.0)),
    ]
    # Absolute Gy/s contour levels for dose-rate iso mode.
    # 40 Gy/s = FLASH threshold; colors match the two-zone LUT.
    _ISODOSE_DR_DEFAULTS = [
        (10,  (0.10, 0.10, 0.80)),   # deep blue  (sub-FLASH)
        (40,  (0.00, 0.80, 0.20)),   # green      (FLASH threshold)
        (100, (1.00, 1.00, 0.00)),   # yellow
        (200, (1.00, 0.40, 0.00)),   # orange
        (400, (1.00, 0.00, 0.50)),   # magenta
    ]

    # MPR cameras use parallel projection looking down -Z, so +Z is toward
    # the viewer.  Sub-voxel, purely for compositing order.
    RCF_DEPTH_OFFSET_MM = 0.05

    @staticmethod
    def _spin_row(label, spinbox):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        row.addWidget(spinbox)
        return row

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self):
        # ---- State ----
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

        self.structures = {}
        self.rtstruct_path = None
        self._rtdose_path = None
        self._nifti_seg_path = None
        self._dose_rate_Ttotal = None   # set by DVH panel when DRVH is computed
        self._rtstruct_ds = None              # retained pydicom RTSTRUCT Dataset (DVH input)
        self._dose_ds = None                  # retained pydicom RTDose Dataset (DVH input)
        self.dose_image = None
        self.dose_reslices = {}
        self.dose_actors = {}
        self.isodose_actors = {}
        self.isodose_legend_actors = {}   # view_name → [vtkTextActor, ...]
        self._max_dose = 1.0
        # Per-instance isodose state: levels (% of max → colour) plus an
        # optional body-mask reslice that clips contours to inside a chosen
        # structure. Both are user-editable through the right sidebar.
        self._isodose_levels = list(self._ISODOSE_LEVELS)
        self._isodose_dr_levels = list(self._ISODOSE_DR_DEFAULTS)
        self._isodose_body_name: str | None = None
        self._isodose_body_reslices: dict = {}

        # Reference Point / Dose Normalization state
        self.ref_anchor_mode = "click"          # "click" | "centroid" | "dvh_stat"
        self.ref_structure_name = None
        self.ref_dvh_stat = "D95"
        self.ref_target_pct = 100.0
        self.ref_point_world = None
        self.ref_point_voxel = None
        self.ref_point_actor = None
        self.ref_dose_scale_factor = 1.0
        self.ref_point_radius_mm = 2.0
        self.ref_point_anchor_value = None
        self.prescription_dose = 2.0

        # RCF film image overlay (registered in the Coronal MPR output frame)
        self.rcf_image_path = None
        self.rcf_image = None
        self.rcf_actor = None
        self.rcf_image_dims = (0, 0)
        self.rcf_film_coronal_index = None
        self.rcf_direction_cosines = None

        self.dicom_series_path = None

        # ---- Layout ----
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ---- Sidebar ----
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

        _, flip_layout = self._collapsible_section("Flip", sb)
        flip_row = QHBoxLayout()
        for axis in ("X", "Y", "Z"):
            btn = QPushButton(f"Flip {axis}")
            btn.clicked.connect(lambda checked=False, a=axis: self._on_flip(a))
            flip_row.addWidget(btn)
        flip_layout.addLayout(flip_row)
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

        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLineEdit

        # ── Contours (RTStruct / NIfTI seg) ─────────────────────────────────
        _, ct = self._collapsible_section("Contours", sb)

        btn_rtstruct = QPushButton("Load RTStruct (.dcm)")
        btn_rtstruct.clicked.connect(self._on_load_rtstruct)
        ct.addWidget(btn_rtstruct)
        btn_nifti_seg = QPushButton("Load NIfTI Seg (.nii/.nii.gz)")
        btn_nifti_seg.clicked.connect(self._on_load_nifti_seg)
        ct.addWidget(btn_nifti_seg)
        ct.addWidget(self._separator())

        ct.addWidget(QLabel("Structures"))
        self.struct_list = QListWidget()
        self.struct_list.setMaximumHeight(120)
        self.struct_list.itemChanged.connect(self._on_struct_item_changed)
        self.struct_list.itemClicked.connect(self._on_struct_item_clicked)
        ct.addWidget(self.struct_list)
        self.struct_opacity_slider = self._make_slider(0, 100, 50)
        self.struct_opacity_slider.valueChanged.connect(self._on_struct_opacity_changed)
        ct.addLayout(self._labeled_slider("Opacity %:", self.struct_opacity_slider))
        self.struct_fill_cb = QCheckBox("Show fill")
        self.struct_fill_cb.setChecked(True)
        self.struct_fill_cb.toggled.connect(self._on_struct_fill_toggled)
        ct.addWidget(self.struct_fill_cb)

        # ── Dose (Import → Normalize → Visualize) ───────────────────────────
        _, ds = self._collapsible_section("Dose", sb)

        # ---- Import --------------------------------------------------------
        _lbl_import = QLabel("Import")
        _lbl_import.setStyleSheet("font-weight: bold; color: #aaa; margin-top: 2px;")
        ds.addWidget(_lbl_import)

        btn_rtdose = QPushButton("Load RTDose (.dcm)")
        btn_rtdose.clicked.connect(self._on_load_rtdose)
        ds.addWidget(btn_rtdose)

        ds.addWidget(self._separator())

        # ---- Normalize -----------------------------------------------------
        _lbl_norm = QLabel("Normalize")
        _lbl_norm.setStyleSheet("font-weight: bold; color: #aaa; margin-top: 2px;")
        ds.addWidget(_lbl_norm)

        ds.addWidget(QLabel("Prescription Dose (Gy)"))
        self.prescription_dose_spin = NoScrollDoubleSpinBox()
        self.prescription_dose_spin.setRange(0.0, 1.0e6)
        self.prescription_dose_spin.setDecimals(3)
        self.prescription_dose_spin.setSingleStep(0.5)
        self.prescription_dose_spin.setValue(self.prescription_dose)
        self.prescription_dose_spin.setMaximumWidth(130)
        self.prescription_dose_spin.valueChanged.connect(
            self._on_prescription_dose_changed
        )
        ds.addWidget(self.prescription_dose_spin)

        ds.addWidget(QLabel("Target (% of Rx)"))
        self.ref_target_spin = NoScrollDoubleSpinBox()
        self.ref_target_spin.setRange(0.0, 1000.0)
        self.ref_target_spin.setDecimals(1)
        self.ref_target_spin.setSingleStep(1.0)
        self.ref_target_spin.setSuffix(" %")
        self.ref_target_spin.setValue(self.ref_target_pct)
        self.ref_target_spin.setMaximumWidth(130)
        self.ref_target_spin.setToolTip(
            "Anchor value as a percentage of Rx (e.g. 95 → D95 = 95 % of Rx)"
        )
        self.ref_target_spin.valueChanged.connect(self._on_ref_target_changed)
        ds.addWidget(self.ref_target_spin)

        ds.addWidget(QLabel("Anchor"))
        self.ref_anchor_combo = QComboBox()
        self.ref_anchor_combo.addItems([
            "Click point",
            "Structure centroid",
            "Structure DVH stat",
        ])
        self.ref_anchor_combo.currentIndexChanged.connect(
            self._on_ref_anchor_mode_changed
        )
        ds.addWidget(self.ref_anchor_combo)

        # Structure picker (centroid + DVH-stat modes)
        self._ref_structure_row = QWidget()
        sr = QVBoxLayout(self._ref_structure_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(2)
        sr.addWidget(QLabel("Structure"))
        self.ref_structure_combo = QComboBox()
        self.ref_structure_combo.addItem("(none)")
        self.ref_structure_combo.currentIndexChanged.connect(
            self._on_ref_structure_changed
        )
        sr.addWidget(self.ref_structure_combo)
        ds.addWidget(self._ref_structure_row)

        # DVH stat picker (DVH-stat mode only)
        self._ref_dvh_row = QWidget()
        dr = QVBoxLayout(self._ref_dvh_row)
        dr.setContentsMargins(0, 0, 0, 0)
        dr.setSpacing(2)
        dr.addWidget(QLabel("DVH stat"))
        self.ref_dvh_stat_combo = QComboBox()
        self.ref_dvh_stat_combo.addItems([
            "D5", "D10", "D25", "D50", "D75", "D90", "D95", "D98", "D99", "Mean"
        ])
        self.ref_dvh_stat_combo.setCurrentText(self.ref_dvh_stat)
        self.ref_dvh_stat_combo.currentIndexChanged.connect(
            self._on_ref_dvh_stat_changed
        )
        dr.addWidget(self.ref_dvh_stat_combo)
        ds.addWidget(self._ref_dvh_row)

        # Click toggle + ROI radius (click + centroid modes)
        self._ref_click_row_widget = QWidget()
        cwl = QVBoxLayout(self._ref_click_row_widget)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.setSpacing(4)
        self.ref_point_btn = QPushButton("Set / Move Ref Point")
        self.ref_point_btn.setCheckable(True)
        self.ref_point_btn.setToolTip(
            "Toggle ON, then click any MPR view to place or move the "
            "reference point. Toggle OFF when finished."
        )
        self.ref_point_btn.toggled.connect(self._on_ref_point_toggle)
        cwl.addWidget(self.ref_point_btn)
        cwl.addWidget(QLabel("ROI Radius"))
        self.ref_point_radius_spin = NoScrollDoubleSpinBox()
        self.ref_point_radius_spin.setRange(0.1, 20.0)
        self.ref_point_radius_spin.setDecimals(2)
        self.ref_point_radius_spin.setSingleStep(0.1)
        self.ref_point_radius_spin.setSuffix(" mm")
        self.ref_point_radius_spin.setMaximumWidth(130)
        self.ref_point_radius_spin.setValue(self.ref_point_radius_mm)
        self.ref_point_radius_spin.setToolTip(
            "Sphere radius for ROI averaging (modes: Click, Centroid)"
        )
        self.ref_point_radius_spin.valueChanged.connect(
            self._on_ref_point_radius_changed
        )
        cwl.addWidget(self.ref_point_radius_spin)
        ds.addWidget(self._ref_click_row_widget)

        self.ref_point_lbl = QLabel("Click: not set")
        self.ref_point_lbl.setWordWrap(True)
        self.ref_point_lbl.setStyleSheet("color: #888; font-size: 11px;")
        ds.addWidget(self.ref_point_lbl)

        self._btn_normalize = QPushButton("Normalize")
        self._btn_normalize.setEnabled(False)
        self._btn_normalize.setToolTip(
            "Apply normalization: compute scale factor from the current "
            "anchor value and update the dose display."
        )
        self._btn_normalize.clicked.connect(self._update_ref_point_dose)
        ds.addWidget(self._btn_normalize)

        self._apply_ref_anchor_visibility()

        ds.addWidget(self._separator())

        # ---- Visualize -----------------------------------------------------
        _lbl_vis = QLabel("Visualize")
        _lbl_vis.setStyleSheet("font-weight: bold; color: #aaa; margin-top: 2px;")
        ds.addWidget(_lbl_vis)

        # Mutually-exclusive dose display: off, colour wash, or isodose lines.
        ds.addWidget(QLabel("Dose display"))
        self.dose_display_combo = QComboBox()
        self.dose_display_combo.addItems([
            "Off", "Color wash", "Isodose contours",
            "Dose Rate – Wash", "Dose Rate – Isodose",
        ])
        self.dose_display_combo.currentIndexChanged.connect(
            self._on_dose_display_changed
        )
        ds.addWidget(self.dose_display_combo)

        self.dose_opacity_slider = self._make_slider(0, 100, 40)
        self.dose_opacity_slider.valueChanged.connect(self._on_dose_opacity_changed)
        ds.addLayout(self._labeled_slider("Opacity %:", self.dose_opacity_slider))

        self._dose_scale_lbl = QLabel("Dose Scale (×)")
        ds.addWidget(self._dose_scale_lbl)
        self.dose_scale_spin = NoScrollDoubleSpinBox()
        self.dose_scale_spin.setRange(0.0, 1.0e9)
        self.dose_scale_spin.setDecimals(3)
        self.dose_scale_spin.setSingleStep(1.0)
        self.dose_scale_spin.setValue(1.0)
        self.dose_scale_spin.setMaximumWidth(130)
        self.dose_scale_spin.valueChanged.connect(self._on_dose_scale_changed)
        ds.addWidget(self.dose_scale_spin)

        ds.addWidget(self._separator())
        self._isodose_label = QLabel("Isodose Levels (% of max)")
        ds.addWidget(self._isodose_label)
        self.isodose_levels_edit = QLineEdit("20, 50, 80, 95, 100, 110")
        self.isodose_levels_edit.setToolTip(
            "Comma-separated list of isodose levels as percentages of the "
            "maximum dose, e.g. '20, 50, 80, 95, 100, 110'."
        )
        self.isodose_levels_edit.editingFinished.connect(
            self._on_isodose_levels_changed
        )
        ds.addWidget(self.isodose_levels_edit)

        ds.addWidget(QLabel("Clip to body"))
        self.isodose_body_combo = QComboBox()
        self.isodose_body_combo.addItem("(none)")
        self.isodose_body_combo.setToolTip(
            "Limit isodose contours to inside the selected structure (e.g. body)."
        )
        self.isodose_body_combo.currentIndexChanged.connect(
            self._on_isodose_body_changed
        )
        ds.addWidget(self.isodose_body_combo)

        self.isodose_width_slider = self._make_slider(1, 20, 4)
        self.isodose_width_slider.valueChanged.connect(self._on_isodose_width_changed)
        ds.addLayout(self._labeled_slider("Line width:", self.isodose_width_slider))

        # Slider value × 0.1 → sigma in pixels (so 0..50 maps to 0.0..5.0).
        self.isodose_smooth_slider = self._make_slider(0, 50, 10)
        self.isodose_smooth_slider.setToolTip(
            "Gaussian smoothing applied to the dose slab before contouring "
            "(higher = smoother but contours pull toward each other)."
        )
        self.isodose_smooth_slider.valueChanged.connect(
            self._on_isodose_smooth_changed
        )
        ds.addLayout(self._labeled_slider("Smoothness:", self.isodose_smooth_slider))

        sb.addWidget(self._separator())

        # ── RCF film overlay ------------------------------------------------
        _, rcf = self._collapsible_section("RCF Film Overlay", sb)
        rcf_note = QLabel(
            "Import a coronal film image and manually register its anatomical "
            "landmarks to the CT/dose plane. This is a visual relative-dose "
            "comparison; image colors are not converted to Gy."
        )
        rcf_note.setWordWrap(True)
        rcf_note.setStyleSheet("color: #888; font-size: 11px;")
        rcf.addWidget(rcf_note)

        self.rcf_load_btn = QPushButton("Load RCF Image...")
        self.rcf_load_btn.clicked.connect(self._on_load_rcf_image)
        rcf.addWidget(self.rcf_load_btn)
        self.rcf_file_lbl = QLabel("No RCF image loaded")
        self.rcf_file_lbl.setWordWrap(True)
        self.rcf_file_lbl.setStyleSheet("color: #888; font-size: 11px;")
        rcf.addWidget(self.rcf_file_lbl)

        self.rcf_show_cb = QCheckBox("Show film overlay")
        self.rcf_show_cb.setChecked(True)
        self.rcf_show_cb.toggled.connect(self._update_rcf_visibility)
        rcf.addWidget(self.rcf_show_cb)
        self.rcf_opacity_slider = self._make_slider(0, 100, 45)
        self.rcf_opacity_slider.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._labeled_slider("Opacity %:", self.rcf_opacity_slider))

        rcf.addWidget(QLabel("Registration"))
        self.rcf_pixel_size_spin = NoScrollDoubleSpinBox()
        self.rcf_pixel_size_spin.setRange(0.0001, 100.0)
        self.rcf_pixel_size_spin.setDecimals(4)
        self.rcf_pixel_size_spin.setSingleStep(0.01)
        self.rcf_pixel_size_spin.setSuffix(" mm/px")
        self.rcf_pixel_size_spin.setValue(0.1)
        self.rcf_pixel_size_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Pixel size:", self.rcf_pixel_size_spin))

        self.rcf_offset_x_spin = NoScrollDoubleSpinBox()
        self.rcf_offset_x_spin.setRange(-1000.0, 1000.0)
        self.rcf_offset_x_spin.setDecimals(2)
        self.rcf_offset_x_spin.setSingleStep(0.5)
        self.rcf_offset_x_spin.setSuffix(" mm")
        self.rcf_offset_x_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Horizontal:", self.rcf_offset_x_spin))

        self.rcf_offset_y_spin = NoScrollDoubleSpinBox()
        self.rcf_offset_y_spin.setRange(-1000.0, 1000.0)
        self.rcf_offset_y_spin.setDecimals(2)
        self.rcf_offset_y_spin.setSingleStep(0.5)
        self.rcf_offset_y_spin.setSuffix(" mm")
        self.rcf_offset_y_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Vertical:", self.rcf_offset_y_spin))

        self.rcf_rotation_spin = NoScrollDoubleSpinBox()
        self.rcf_rotation_spin.setRange(-180.0, 180.0)
        self.rcf_rotation_spin.setDecimals(1)
        self.rcf_rotation_spin.setSingleStep(1.0)
        self.rcf_rotation_spin.setSuffix("°")
        self.rcf_rotation_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Rotation:", self.rcf_rotation_spin))

        flip_row = QHBoxLayout()
        self.rcf_flip_h_cb = QCheckBox("Flip H")
        self.rcf_flip_v_cb = QCheckBox("Flip V")
        self.rcf_flip_h_cb.toggled.connect(self._on_rcf_transform_changed)
        self.rcf_flip_v_cb.toggled.connect(self._on_rcf_transform_changed)
        flip_row.addWidget(self.rcf_flip_h_cb)
        flip_row.addWidget(self.rcf_flip_v_cb)
        rcf.addLayout(flip_row)

        self.rcf_set_depth_btn = QPushButton("Set Film Depth = Current Coronal Slice")
        self.rcf_set_depth_btn.clicked.connect(self._set_rcf_film_depth)
        rcf.addWidget(self.rcf_set_depth_btn)
        self.rcf_go_depth_btn = QPushButton("Go to Film Depth")
        self.rcf_go_depth_btn.clicked.connect(self._go_to_rcf_film_depth)
        rcf.addWidget(self.rcf_go_depth_btn)
        self.rcf_depth_lbl = QLabel("Film depth: not set")
        self.rcf_depth_lbl.setStyleSheet("color: #888; font-size: 11px;")
        self.rcf_depth_lbl.setWordWrap(True)
        rcf.addWidget(self.rcf_depth_lbl)

        reset_row = QHBoxLayout()
        self.rcf_reset_btn = QPushButton("Reset Registration")
        self.rcf_reset_btn.clicked.connect(self._reset_rcf_registration)
        reset_row.addWidget(self.rcf_reset_btn)
        self.rcf_clear_btn = QPushButton("Clear")
        self.rcf_clear_btn.clicked.connect(self._clear_rcf_overlay)
        reset_row.addWidget(self.rcf_clear_btn)
        rcf.addLayout(reset_row)

        sb.addStretch()

        # ---- VTK widget ----
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.iren = self.render_window.GetInteractor()

        self.ren_axial = self._make_renderer(VIEWPORTS["Axial"])
        self.ren_coronal = self._make_renderer(VIEWPORTS["Coronal"])
        self.ren_sagittal = self._make_renderer(VIEWPORTS["Sagittal"])
        self.ren_3d = self._make_renderer(VIEWPORTS["3D"], bg=(0.05, 0.05, 0.12))

        self.image_style = vtk.vtkInteractorStyleImage()
        self.image_style.SetInteractionModeToImage2D()

        self._drag_renderer = None
        self._drag_left = False
        self._drag_right = False
        self._last_xy = (0, 0)

        self.iren.SetInteractorStyle(self.image_style)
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
            ("EndInteractionEvent", self._on_interaction_end),
        ]
        for event, callback in observers:
            self._obs_tags[event] = self.iren.AddObserver(event, callback, 100.0)
        self.iren.RemoveObservers("CharEvent")
        self.iren.RemoveObservers("KeyPressEvent")
        self.iren.AddObserver("KeyPressEvent", self._on_key_press)

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(300)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(self.vtk_widget, 1)
        main_layout.addWidget(scroll)

        self.app.statusBar().showMessage(
            "Ready — click 'Open DICOM / NIfTI...' to load data"
        )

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
        self.vtk_widget.clearFocus()
        self.app.activateWindow()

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
            self.dicom_series_path = path
            self.image, self.F, self.G, self.N = utils.read_dicom_to_vtk(path)
            self.reader = None
        elif path.endswith((".nii", ".nii.gz")):
            reader = vtk.vtkNIFTIImageReader()
            reader.SetFileName(path)
            reader.Update()
            self.reader = reader
            raw = reader.GetOutput()
            self.image = vtk.vtkImageData()
            self.image.DeepCopy(raw)
            self.F, self.G, self.N = utils.extract_orientation(reader)
        else:
            QMessageBox.critical(self, "Error", f"Unsupported: {path}")
            return

        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        print(f"\n[LOAD] {path}")
        print(f"  IOP from reader: F={[round(v,3) for v in self.F]}  G={[round(v,3) for v in self.G]}  N={[round(v,3) for v in self.N]}")
        print(f"  Dims={dims}  Spacing={tuple(round(s,4) for s in spacing)}")
        print(f"  Origin={tuple(round(v,3) for v in self.image.GetOrigin())}")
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

        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(True)
        self.wl_window_slider.setValue(int(init_ww))
        self.wl_level_slider.setValue(int(init_wl))
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(False)

        self.app.recents.add("ct", path)
        self.app.home_panel.refresh_status()
        self.render_window.Render()
        # Initial Render runs before Qt has finalized widget layout, so the
        # render window's size during ResetCamera is transitional and the
        # parallel-projection scale comes out wrong (text/edge labels render
        # huge, content tiny). A click would normally fix it via the resulting
        # resize event; we trigger the same effect by deferring one extra
        # camera reset + render to the next event-loop tick.
        QTimer.singleShot(0, self._refit_after_load)
        self.app.statusBar().showMessage(f"Loaded: {path}")

    def _refit_after_load(self):
        if not self.image:
            return
        self._update_mpr_orientations()
        self.ren_3d.ResetCamera()
        self.ren_3d.ResetCameraClippingRange()
        self.render_window.Render()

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

        lut = utils.make_lut(init_wl - init_ww / 2.0, init_wl + init_ww / 2.0)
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

        bottom_axis = utils.make_ruler_axis(RULER_COLOR)
        left_axis = utils.make_ruler_axis(RULER_COLOR)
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
                "?", nx, ny, size=30, color=RULER_COLOR,
                h_align=h, v_align=v, bold=True,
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

            proj = utils.dot(origin, params["n_img"])
            span = params["bounds_max"] - params["bounds_min"]
            spacing_n = max(params["spacing_n"], 1e-6)
            total = max(1, round(span / spacing_n)) + 1

            if proj < params["bounds_min"] or proj > params["bounds_max"]:
                center = self.image.GetCenter()
                proj = utils.dot(list(center), params["n_img"])
                proj = max(params["bounds_min"], min(params["bounds_max"], proj))
                d["reslice"].SetResliceAxesOrigin(*center)
                origin = list(center)

            current = min(
                total,
                max(1, round((proj - params["bounds_min"]) / spacing_n) + 1),
            )
            d["total"] = total
            d["slice_actor"].SetInput(f"Slice {current} / {total}")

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

            for which in ("h", "v"):
                key = f"crosshair_{which}"
                if key in d:
                    d[key][1].VisibilityOff()

            d["renderer"].ResetCamera()
            d["renderer"].GetActiveCamera().Zoom(0.85)

            for which in ("h", "v"):
                key = f"crosshair_{which}"
                if key in d:
                    d[key][1].VisibilityOn()

        self._sync_slice_planes()
        self._update_crosshairs()
        self._update_rcf_visibility()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # 3D volume / slice planes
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
        # Defensive: a fresh press may follow a release that landed outside
        # the window (Qt drops the release in that case). Clear both flags
        # before setting the one for this event — otherwise a stale
        # _drag_right from an MPR zoom can keep dollying the 3D camera on
        # every hover until the user explicitly right-clicks there.
        self._drag_left = False
        self._drag_right = False
        if "Left" in event:
            self._drag_left = True
            if (getattr(self, "ref_point_btn", None) is not None
                    and self.ref_point_btn.isChecked()
                    and self._drag_renderer is not None
                    and self._drag_renderer is not self.ren_3d):
                self._capture_ref_point(x, y, self._drag_renderer)
                self._abort_event(event)
                return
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
        if not self._drag_left and not self._drag_right:
            return                          # hover with no button held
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

    def _on_interaction_end(self, obj, event):
        pass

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

        proj = utils.dot(origin, normal)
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

        # Derive the slider index with the same mapping _on_slice_slider uses
        # (slider value k -> origin[axis] = image.origin[axis] + k*spacing[axis]),
        # so wheel-scroll and slider-click stay consistent regardless of the
        # sign of n_img along the slice axis.
        axis = d["axis"]
        img_origin = self.image.GetOrigin()
        img_spacing = self.image.GetSpacing()
        idx = round((origin[axis] - img_origin[axis]) / img_spacing[axis])
        idx = max(0, min(d["total"] - 1, idx))
        current = idx + 1

        d["slice_actor"].SetInput(f'Slice {current} / {d["total"]}')
        self._sync_slice_plane(view)

        slider = self._slider_for_view(view)
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(idx)
            slider.blockSignals(False)

        bounds = d["reslice"].GetOutput().GetBounds()
        utils.update_rulers(d["bottom_axis"], d["left_axis"], bounds)
        self._update_crosshairs()
        self._update_rt_overlays(view)
        self._update_ref_point_marker_visibility()
        self._update_rcf_visibility()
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
            self.app.statusBar().showMessage("Saved: reoriented_scan.nii.gz")
        elif key == "d":
            if self.image:
                utils.save_dicom(
                    self.image, self.F, self.G, self.N, "dicom_export", self.reader,
                    dicom_series_path=self.dicom_series_path,
                )
                self.app.statusBar().showMessage("Saved: dicom_export/")
        elif key in ("q", "Q", "Escape"):
            self.app.close()

    # ------------------------------------------------------------------
    # Sidebar handlers
    # ------------------------------------------------------------------

    def _apply_preset(self, level, window):
        if not self.views:
            return
        lo, hi = level - window / 2.0, level + window / 2.0
        for d in self.views.values():
            d["lut"].SetRange(lo, hi)
            d["lut"].Modified()
        self._set_slice_plane_window_level(level, window)
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(True)
        self.wl_window_slider.setValue(int(round(window)))
        self.wl_level_slider.setValue(int(round(level)))
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(False)
        self.render_window.Render()
        self.app.statusBar().showMessage(f"Windowing: WL={level}  WW={window}")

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
        print(f"[FLIP {axis}] F={[round(v,3) for v in self.F]}  G={[round(v,3) for v in self.G]}  N={[round(v,3) for v in self.N]}")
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
        print(f"[ROT  {axis}] F={[round(v,3) for v in self.F]}  G={[round(v,3) for v in self.G]}  N={[round(v,3) for v in self.N]}")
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
        self.app.statusBar().showMessage(f"Rulers: {'ON' if self.show_rulers else 'OFF'}")

    def _on_save_nifti(self):
        if not self.image:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save NIfTI", "reoriented_scan.nii.gz", "NIfTI (*.nii.gz)"
        )
        if path:
            utils.save_nifti(self.image, self.F, self.G, self.N, path)
            self.app.statusBar().showMessage(f"Saved NIfTI: {path}")

    def _on_save_dicom(self):
        if not self.image:
            return
        path = QFileDialog.getExistingDirectory(
            self, "Select output folder for DICOM series"
        )
        if path:
            utils.save_dicom(self.image, self.F, self.G, self.N, path, self.reader,
                             dicom_series_path=self.dicom_series_path)
            self.app.statusBar().showMessage(f"Saved DICOM: {path}")
            QMessageBox.information(
                self,
                "Export Complete",
                f"DICOM series exported to:\n{path}\n\n"
                f"TOPAS usage:\n"
                f'  s:Ge/Patient/DicomDirectory = "{os.path.abspath(path)}"',
            )

    def _update_orient_label(self):
        def fmt(v):
            r = round(v, 1)
            return 0.0 if r == 0.0 else r   # strip -0.0
        f = [fmt(v) for v in self.F]
        g = [fmt(v) for v in self.G]
        n = [fmt(v) for v in self.N]
        self.orient_label.setText(f"F={f}\nG={g}\nN={n}")

    # ------------------------------------------------------------------
    # W/L + slice sliders
    # ------------------------------------------------------------------

    def _on_wl_sliders_changed(self):
        ww = self.wl_window_slider.value()
        wl = self.wl_level_slider.value()
        self._apply_preset(wl, ww)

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
        self._update_ref_point_marker_visibility()
        self._update_rcf_visibility()
        self.render_window.Render()

    def _slider_for_view(self, view_name):
        return {"Axial": self.slice_axial, "Coronal": self.slice_coronal,
                "Sagittal": self.slice_sagittal}.get(view_name)

    # ------------------------------------------------------------------
    # Crosshairs
    # ------------------------------------------------------------------

    def _init_crosshairs(self):
        # Each view's local frame:
        #   Axial:    screen-X = LPS-X (sagittal axis), screen-Y = -LPS-Y (coronal axis)
        #   Coronal:  screen-X = LPS-X (sagittal axis), screen-Y = LPS-Z   (axial axis)
        #   Sagittal: screen-X = LPS-Y (coronal axis),  screen-Y = LPS-Z   (axial axis)
        # The "h" (horizontal) line marks the slice indexed by the screen-Y axis;
        # the "v" (vertical) line marks the slice indexed by the screen-X axis.
        # Colours follow the slice they mark: blue=axial, green=coronal, red=sagittal.
        _CROSSHAIR_COLORS = {
            "Axial":    {"h": (0.0, 1.0, 0.0), "v": (1.0, 0.0, 0.0)},
            "Coronal":  {"h": (0.0, 0.0, 1.0), "v": (1.0, 0.0, 0.0)},
            "Sagittal": {"h": (0.0, 0.0, 1.0), "v": (0.0, 1.0, 0.0)},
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
                # Axial screen-Y runs along -LPS-Y (anterior at top), so the
                # coronal slider's increment (toward +LPS-Y, posterior) is
                # opposite the screen-Y direction — invert the mapping.
                cor_y = by1 - (cor / max(dims[1] - 1, 1)) * (by1 - by0)
                sag_x = bx0 + (sag / max(dims[0] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, cor_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, cor_y, 0)
                d["crosshair_v"][0].SetPoint1(sag_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(sag_x, by1, 0)

            elif name == "Coronal":
                ax_y = by0 + (ax / max(dims[2] - 1, 1)) * (by1 - by0)
                sag_x = bx0 + (sag / max(dims[0] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, ax_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, ax_y, 0)
                d["crosshair_v"][0].SetPoint1(sag_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(sag_x, by1, 0)

            elif name == "Sagittal":
                # Sagittal screen-X = LPS-Y (coronal axis); screen-Y = LPS-Z (axial axis).
                ax_y = by0 + (ax / max(dims[2] - 1, 1)) * (by1 - by0)
                cor_x = bx0 + (cor / max(dims[1] - 1, 1)) * (bx1 - bx0)
                d["crosshair_h"][0].SetPoint1(bx0, ax_y, 0)
                d["crosshair_h"][0].SetPoint2(bx1, ax_y, 0)
                d["crosshair_v"][0].SetPoint1(cor_x, by0, 0)
                d["crosshair_v"][0].SetPoint2(cor_x, by1, 0)

    # ------------------------------------------------------------------
    # 3D surface (marching cubes)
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
    # RCF film overlay — manually registered in the Coronal MPR frame
    # ------------------------------------------------------------------

    def _on_load_rcf_image(self):
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image or "Coronal" not in self.views:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open RCF Film Image",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)",
        )
        if path:
            self._on_load_rcf_image_path(path)

    def _on_load_rcf_image_path(self, path):
        """Path-based loader — used by the dialog above and by study restore."""
        if not self.image or "Coronal" not in self.views:
            return
        image = QImage(path)
        if image.isNull():
            QMessageBox.critical(self, "RCF Image", f"Could not read image:\n{path}")
            return
        image = image.convertToFormat(QImage.Format_RGBA8888)
        width, height = image.width(), image.height()
        bytes_per_line = image.bytesPerLine()
        rgba = np.frombuffer(
            image.constBits(), dtype=np.uint8, count=image.sizeInBytes()
        ).reshape(height, bytes_per_line)[:, :width * 4]
        # QImage rows run top-to-bottom; VTK image Y runs bottom-to-top.
        rgba = np.flipud(rgba.reshape(height, width, 4)).copy()

        self._remove_rcf_actor()
        vtk_pixels = numpy_to_vtk(
            rgba.reshape(-1, 4), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR
        )
        vtk_pixels.SetNumberOfComponents(4)
        film = vtk.vtkImageData()
        film.SetDimensions(width, height, 1)
        film.SetExtent(0, width - 1, 0, height - 1, 0, 0)
        film.GetPointData().SetScalars(vtk_pixels)

        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputData(film)
        actor.PickableOff()
        actor.UseBoundsOff()  # Film registration must not change CT camera framing.
        actor.GetProperty().SetInterpolationTypeToLinear()
        self.rcf_image_path = path
        self.rcf_image = film
        self.rcf_image_dims = (width, height)
        self.rcf_actor = actor
        self.ren_coronal.AddActor(actor)
        self.rcf_file_lbl.setText(os.path.basename(path))

        self._reset_rcf_registration(auto_fit=True)
        self._update_rcf_visibility()
        self.render_window.Render()
        self.app.statusBar().showMessage(
            f"RCF film loaded: {width} × {height} px — register it in Coronal view."
        )

    def _remove_rcf_actor(self):
        if self.rcf_actor is not None:
            self.ren_coronal.RemoveActor(self.rcf_actor)
            self.rcf_actor = None

    def _clear_rcf_overlay(self, _checked=False):
        self._remove_rcf_actor()
        self.rcf_image_path = None
        self.rcf_image = None
        self.rcf_image_dims = (0, 0)
        self.rcf_film_coronal_index = None
        self.rcf_direction_cosines = None
        if hasattr(self, "rcf_file_lbl"):
            self.rcf_file_lbl.setText("No RCF image loaded")
            self.rcf_depth_lbl.setText("Film depth: not set")
        if hasattr(self, "render_window"):
            self.render_window.Render()

    def _reset_rcf_registration(self, _checked=False, auto_fit=False):
        widgets = (
            self.rcf_pixel_size_spin,
            self.rcf_offset_x_spin,
            self.rcf_offset_y_spin,
            self.rcf_rotation_spin,
            self.rcf_flip_h_cb,
            self.rcf_flip_v_cb,
        )
        for widget in widgets:
            widget.blockSignals(True)
        self.rcf_offset_x_spin.setValue(0.0)
        self.rcf_offset_y_spin.setValue(0.0)
        self.rcf_rotation_spin.setValue(0.0)
        self.rcf_flip_h_cb.setChecked(False)
        self.rcf_flip_v_cb.setChecked(False)

        if auto_fit and self.rcf_actor is not None:
            width, height = self.rcf_image_dims
            bounds = self.views["Coronal"]["image_actor"].GetBounds()
            view_width = max(float(bounds[1] - bounds[0]), 1.0e-6)
            view_height = max(float(bounds[3] - bounds[2]), 1.0e-6)
            fit = 0.9 * min(view_width / max(width, 1), view_height / max(height, 1))
            self.rcf_pixel_size_spin.setValue(max(fit, 0.0001))
        for widget in widgets:
            widget.blockSignals(False)
        self._set_rcf_film_depth()
        self._apply_rcf_overlay_transform()

    def _on_rcf_transform_changed(self, _value=None):
        self._apply_rcf_overlay_transform()

    def _apply_rcf_overlay_transform(self):
        if self.rcf_actor is None or self.rcf_image is None:
            return
        d = self.views.get("Coronal")
        if d is None:
            return
        width, height = self.rcf_image_dims
        pixel_size = float(self.rcf_pixel_size_spin.value())
        self.rcf_image.SetSpacing(pixel_size, pixel_size, 1.0)
        self.rcf_image.SetOrigin(
            -0.5 * (width - 1) * pixel_size,
            -0.5 * (height - 1) * pixel_size,
            0.0,
        )
        self.rcf_image.Modified()

        bounds = d["image_actor"].GetBounds()
        center_x = 0.5 * (bounds[0] + bounds[1])
        center_y = 0.5 * (bounds[2] + bounds[3])
        self.rcf_actor.SetOrigin(0.0, 0.0, 0.0)
        self.rcf_actor.SetScale(
            -1.0 if self.rcf_flip_h_cb.isChecked() else 1.0,
            -1.0 if self.rcf_flip_v_cb.isChecked() else 1.0,
            1.0,
        )
        self.rcf_actor.SetOrientation(0.0, 0.0, self.rcf_rotation_spin.value())
        # Every other 2D prop (CT slice, dose wash, structure fills and
        # contours) sits at z=0 in the reslice output frame and relies on draw
        # order.  Nudge the film toward the camera so it composites above them
        # deterministically instead of z-fighting.  UseBoundsOff() keeps this
        # out of ResetCamera, and the offset is far below one voxel.
        self.rcf_actor.SetPosition(
            center_x + self.rcf_offset_x_spin.value(),
            center_y + self.rcf_offset_y_spin.value(),
            self.RCF_DEPTH_OFFSET_MM,
        )
        self.rcf_actor.SetOpacity(self.rcf_opacity_slider.value() / 100.0)
        self.rcf_actor.Modified()
        self._update_rcf_visibility()
        self.render_window.Render()

    def _set_rcf_film_depth(self, _checked=False):
        if self.rcf_actor is None or not self.image or "Coronal" not in self.views:
            return
        self.rcf_film_coronal_index = self._slice_index_for_view("Coronal")
        self.rcf_direction_cosines = (
            self.views["Coronal"]["reslice"].GetResliceAxesDirectionCosines()
        )
        self._refresh_rcf_depth_label()
        self._update_rcf_visibility()
        self.render_window.Render()

    def _go_to_rcf_film_depth(self, _checked=False):
        if self.rcf_film_coronal_index is None:
            return
        if not self._rcf_orientation_matches():
            self._refresh_rcf_depth_label()
            return
        self.slice_coronal.setValue(self.rcf_film_coronal_index)
        # Orientation refreshes can update the slider with signals blocked.
        # Explicitly navigate even when the slider already shows this index.
        self._on_slice_slider("Coronal", self.rcf_film_coronal_index)

    def _rcf_orientation_matches(self):
        view = self.views.get("Coronal")
        return (
            view is not None and self.rcf_direction_cosines is not None
            and np.allclose(
                view["reslice"].GetResliceAxesDirectionCosines(),
                self.rcf_direction_cosines, rtol=0, atol=1e-6,
            )
        )

    def _refresh_rcf_depth_label(self):
        if self.rcf_film_coronal_index is None or "Coronal" not in self.views:
            self.rcf_depth_lbl.setText("Film depth: not set")
            return
        if not self._rcf_orientation_matches():
            self.rcf_depth_lbl.setText(
                "Film hidden: CT orientation changed. Restore the orientation "
                "or reset registration and align the film again."
            )
            return
        d = self.views["Coronal"]
        axis = int(d.get("axis", 1))
        image_origin = self.image.GetOrigin()
        image_spacing = self.image.GetSpacing()
        coord = image_origin[axis] + self.rcf_film_coronal_index * image_spacing[axis]
        axis_name = "XYZ"[axis]
        self.rcf_depth_lbl.setText(
            f"Film depth: Coronal slice {self.rcf_film_coronal_index + 1} "
            f"({axis_name} = {coord:.2f} mm)"
        )

    def _update_rcf_visibility(self, _value=None):
        if self.rcf_actor is None:
            return
        at_depth = (
            self.rcf_film_coronal_index is not None
            and self._rcf_orientation_matches()
            and self._slice_index_for_view("Coronal") == self.rcf_film_coronal_index
        )
        self.rcf_actor.SetVisibility(bool(self.rcf_show_cb.isChecked() and at_depth))
        self._refresh_rcf_depth_label()
        if hasattr(self, "render_window"):
            self.render_window.Render()

    # ------------------------------------------------------------------
    # RT Overlays — RTStruct + RTDose
    # ------------------------------------------------------------------

    @property
    def _ren_map(self):
        return {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                "Sagittal": self.ren_sagittal}

    def _clear_rt_overlays(self):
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
        self.rtstruct_path = None
        self._rtdose_path = None
        self._nifti_seg_path = None
        for view_name, actor in self.dose_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                ren.RemoveActor(actor)
        self.dose_actors.clear()
        self.dose_reslices.clear()
        for view_name, actors in self.isodose_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                for a in actors:
                    ren.RemoveActor(a)
        self.isodose_actors.clear()
        for view_name, actors in self.isodose_legend_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                for a in actors:
                    ren.RemoveActor(a)
        self.isodose_legend_actors.clear()
        self.dose_image = None
        self._max_dose = 1.0
        self._dose_ds = None
        self._rtstruct_ds = None
        if hasattr(self, "struct_list"):
            self.struct_list.blockSignals(True)
            self.struct_list.clear()
            self.struct_list.blockSignals(False)
        self._isodose_body_name = None
        self._isodose_body_reslices = {}
        self._refresh_isodose_body_combo()
        # Reference-point cleanup
        self.ref_point_world = None
        self.ref_point_voxel = None
        self.ref_point_anchor_value = None
        self.ref_structure_name = None
        self.ref_dose_scale_factor = 1.0
        if self.ref_point_actor is not None:
            for ren in self._all_renderers():
                ren.RemoveActor(self.ref_point_actor)
            self.ref_point_actor = None
        self._clear_rcf_overlay()
        self._refresh_ref_structure_combo()
        self._refresh_ref_point_label()

    def _on_load_rtstruct(self):
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_rtstruct_path(path)

    def _on_load_rtstruct_path(self, path):
        if not self.dicom_series_path:
            QMessageBox.warning(
                self, "DICOM CT required",
                "RTStruct loading requires the CT to be loaded from a DICOM directory.",
            )
            return
        try:
            from rt_utils import RTStructBuilder
            rtstruct = RTStructBuilder.create_from(
                dicom_series_path=self.dicom_series_path,
                rt_struct_path=path,
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load RTStruct:\n{e}")
            return

        names = rtstruct.get_roi_names()
        roi_colors = self._rtstruct_roi_colors(path)
        # Retain the parsed RTSTRUCT Dataset and a name→ROINumber map for
        # dicompyler-core (DVH panel uses these to compute contour-based DVHs).
        try:
            import pydicom
            self._rtstruct_ds = pydicom.dcmread(path)
            name_to_roi = {
                getattr(it, "ROIName", f"ROI_{it.ROINumber}"): int(it.ROINumber)
                for it in getattr(self._rtstruct_ds, "StructureSetROISequence", [])
            }
        except Exception:
            self._rtstruct_ds = None
            name_to_roi = {}
        opacity = self.struct_opacity_slider.value() / 100.0
        new_structures = {}
        # rt-utils allocates each OpenCV mask as (Columns, Rows), although
        # OpenCV interprets a 2D array as (Rows, Columns). Square clinical
        # images hide the bug; this mouse CT is non-square (191 x 164), so the
        # contours otherwise rasterize on a swapped/clipped canvas. Temporarily
        # exchange only these metadata values so rt-utils allocates the correct
        # (Rows, Columns) canvas, then restore the DICOM datasets immediately.
        series_dimensions = []
        for series_slice in getattr(rtstruct, "series_data", []):
            rows = int(series_slice.Rows)
            columns = int(series_slice.Columns)
            series_dimensions.append((series_slice, rows, columns))
            if rows != columns:
                series_slice.Rows = columns
                series_slice.Columns = rows
        series_data = getattr(rtstruct, "series_data", None)
        failed, empty = [], []
        try:
            for i, name in enumerate(names):
                try:
                    mask = rtstruct.get_roi_mask_by_name(name)
                except Exception as e:
                    failed.append(f"{name}: could not rasterize contours ({e})")
                    continue
                if not mask.any():
                    # Placeholder ROIs are common in clinical sets — note them
                    # in the status line rather than interrupting with a dialog.
                    empty.append(name)
                    continue
                color = roi_colors.get(name) or self._auto_color(i, len(names))
                try:
                    mask_vtk = self._build_mask_vtk_image_from_rtutils(mask, series_data)
                except (ValueError, KeyError, AttributeError, TypeError) as e:
                    # Better a named, missing structure than one drawn in the
                    # wrong place: a mirrored ROI still looks plausible.
                    failed.append(f"{name}: {e}")
                    continue
                actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
                self.ren_3d.AddActor(actor_3d)
                overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
                new_structures[name] = {
                    "color": color, "vtk_mask": mask_vtk,
                    "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                    "roi_number": name_to_roi.get(name),
                }
        finally:
            for series_slice, rows, columns in series_dimensions:
                series_slice.Rows = rows
                series_slice.Columns = columns

        if failed:
            QMessageBox.warning(
                self, "RTStruct",
                "Some ROIs could not be loaded:\n\n" + "\n".join(failed),
            )
        if not new_structures:
            QMessageBox.information(self, "RTStruct", "No non-empty structures found.")
            return

        self._add_structures_to_list(new_structures)
        self.rtstruct_path = path
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        empty_note = f" ({len(empty)} empty ROI(s) skipped)" if empty else ""
        self.app.statusBar().showMessage(
            f"Loaded {len(new_structures)} structures{empty_note} from {path}"
        )

    def _rtstruct_roi_colors(self, rtstruct_path):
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
        # Push the new structures to the CC tab so the user doesn't have to
        # click "Use CT structures" / "Extract BEV" — they appear ready to go.
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        # Keep the isodose "Clip to body" dropdown in sync with the loaded
        # structure list.
        self._refresh_isodose_body_combo()
        self._refresh_ref_structure_combo()

    def _build_mask_vtk_image_from_rtutils(self, mask, series_data=None):
        # rt-utils rasterizes in raw DICOM index order, but the CT was
        # canonicalized to LPS on load, so the mask gets the same treatment
        # before it may borrow the CT's dimensions/spacing/origin.
        vol = utils.rtutils_mask_to_canonical(mask, series_data)
        dims = self.image.GetDimensions()
        expected = (dims[2], dims[1], dims[0])
        if tuple(vol.shape) != expected:
            raise ValueError(
                f"mask grid {tuple(vol.shape)} does not match the CT grid "
                f"{expected} (Z, Y, X)"
            )
        return self._build_mask_vtk_image(
            vol, dims, self.image.GetSpacing(), self.image.GetOrigin()
        )

    def _build_mask_vtk_image(self, vol_uint8, dims, spacing, origin):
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
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
            reslice.Update()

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
        if view_name not in self.views:
            return
        sp = self.views[view_name]["reslice"].GetOutputSpacing()
        for s in self.structures.values():
            ov = s.get("overlays", {}).get(view_name)
            if ov:
                ov["reslice"].SetOutputSpacing(*sp)

    def _on_struct_item_clicked(self, item):
        new_state = Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked
        item.setCheckState(new_state)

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
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open NIfTI Segmentation", "",
            "NIfTI (*.nii *.nii.gz);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_nifti_seg_path(path)

    def _on_load_nifti_seg_path(self, path):
        try:
            seg_img, _F, _G, _N = utils.read_nifti_to_vtk(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read NIfTI:\n{e}")
            return

        from vtkmodules.util.numpy_support import vtk_to_numpy
        dims = seg_img.GetDimensions()
        raw = vtk_to_numpy(seg_img.GetPointData().GetScalars())
        arr = raw.reshape(dims[2], dims[1], dims[0])
        labels = [int(v) for v in np.unique(arr) if v != 0]
        if not labels:
            QMessageBox.information(self, "NIfTI Seg", "No non-zero labels found.")
            return
        label_metadata, label_sidecar = _nifti_label_metadata(path)

        spacing = seg_img.GetSpacing()
        origin = seg_img.GetOrigin()
        base = os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
        opacity = self.struct_opacity_slider.value() / 100.0

        new_structures = {}
        for idx, label in enumerate(labels):
            mask_vol = (arr == label).astype(np.uint8)
            if not mask_vol.any():
                continue
            metadata = label_metadata.get(label, {})
            color = metadata.get("color") or self._auto_color(idx, len(labels))
            mask_vtk = self._build_mask_vtk_image(mask_vol, dims, spacing, origin)
            actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
            self.ren_3d.AddActor(actor_3d)
            overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
            name = metadata.get("name") or f"{base}_L{label}"
            while name in self.structures or name in new_structures:
                name += "_"
            new_structures[name] = {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                "roi_number": None,    # NIfTI seg has no RTSTRUCT — DVH uses mask fallback
                "label_value": label,
            }

        if not new_structures:
            QMessageBox.information(self, "NIfTI Seg", "No non-empty labels found.")
            return

        self._add_structures_to_list(new_structures)
        self._nifti_seg_path = path
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        metadata_note = (
            f" using {os.path.basename(label_sidecar)}" if label_metadata else ""
        )
        self.app.statusBar().showMessage(
            f"Loaded {len(new_structures)} label(s){metadata_note} from {path}"
        )

    def _on_load_rtdose(self):
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTDose DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if not path:
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        self.app.recents.add("dose", path)
        self._on_load_rtdose_path(path)

    def _on_load_rtdose_path(self, path):
        try:
            import pydicom
            ds = pydicom.dcmread(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read file:\n{e}")
            return
        # Retain the parsed Dataset for the DVH panel (dicompyler-core
        # accepts pydicom Datasets directly via dvhcalc.get_dvh).
        self._dose_ds = ds

        try:
            scaling = float(ds.DoseGridScaling)
            # raw shape: (n_frames, n_rows, n_cols) = (Z, Y, X) — VTK order, no transpose needed.
            self._dose_raw = ds.pixel_array.astype(np.float32) * scaling

            n_frames, n_rows, n_cols = self._dose_raw.shape

            dose_origin = np.array([float(v) for v in ds.ImagePositionPatient])
            iop = [float(v) for v in ds.ImageOrientationPatient]
            row_dir = np.array(iop[0:3])
            col_dir = np.array(iop[3:6])
            normal_dir = np.cross(row_dir, col_dir)

            spacing_xy = [float(v) for v in ds.PixelSpacing]
            col_spacing = float(spacing_xy[0])
            row_spacing = float(spacing_xy[1])

            offsets = [float(v) for v in ds.GridFrameOffsetVector]
            spacing_z = (offsets[-1] - offsets[0]) / max(len(offsets) - 1, 1)

            self._dose_iop = (row_dir, col_dir, normal_dir, dose_origin, spacing_z)
            self._dose_dims = (n_cols, n_rows, n_frames)
            self._dose_spacing = (row_spacing, col_spacing, abs(spacing_z))
            self._dose_origin_lps = dose_origin

            self._rebuild_dose_vtk()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse RTDose:\n{e}")
            return

        self.dose_scale_spin.blockSignals(True)
        self.dose_scale_spin.setValue(1.0)
        self.dose_scale_spin.blockSignals(False)
        # Re-anchor ref point against the new dose grid (origin/spacing
        # may differ from any previous dose), and enable the Normalize button.
        if hasattr(self, "_btn_normalize"):
            self._btn_normalize.setEnabled(True)
        if (self.ref_anchor_mode != "click"
                or self.ref_point_world is not None):
            self._update_ref_point_dose()
        self._setup_dose_overlays()
        # Default to colour wash on dose load — user can switch to isodose
        # via the "Dose display" combo.
        self.dose_display_combo.blockSignals(True)
        self._rtdose_path = path
        self.dose_display_combo.setCurrentIndex(1)
        self.dose_display_combo.blockSignals(False)
        self._on_dose_display_changed(1)
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        self.app.statusBar().showMessage(f"RTDose loaded: max {self._max_dose:.3f} Gy — {path}")

    def _rebuild_dose_vtk(self):
        """Build self.dose_image by scaling _dose_raw.

        In "dose_rate" mode the effective scale is divided by T_total so
        each voxel shows MDR (Gy/s).  In-place scalar update lets the already-
        connected VTK reslice/actor pipeline see the new values without
        needing to reconnect anything.
        """
        scale = self.dose_scale_spin.value() if hasattr(self, "dose_scale_spin") else 1.0
        scale *= getattr(self, "ref_dose_scale_factor", 1.0)
        if (self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso")
                and self._dose_rate_Ttotal and self._dose_rate_Ttotal > 0):
            scale /= self._dose_rate_Ttotal
        scaled = self._dose_raw * scale
        self._max_dose = float(scaled.max()) if scaled.max() > 0 else 1.0
        arr = np.ascontiguousarray(scaled)
        vtk_arr = numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
        if self.dose_image is not None:
            # Update scalars in-place — existing reslicers stay connected and
            # pick up the new values automatically on the next Render().
            self.dose_image.GetPointData().SetScalars(vtk_arr)
            self.dose_image.Modified()
        else:
            dose_vtk = vtk.vtkImageData()
            dose_vtk.SetDimensions(*self._dose_dims)
            dose_vtk.SetSpacing(*self._dose_spacing)
            dose_vtk.SetOrigin(*self._dose_origin_lps)
            dose_vtk.GetPointData().SetScalars(vtk_arr)
            self.dose_image = dose_vtk

    def _on_dose_scale_changed(self, _value):
        if not hasattr(self, "_dose_raw"):
            return
        self._rebuild_dose_vtk()
        self._setup_dose_overlays()
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        self.render_window.Render()
        self.app.statusBar().showMessage(f"Dose scale ×{_value:.3f} — max {self._max_dose:.3f} Gy")

    def _make_dose_lut(self):
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        is_rate_mode = self._dose_display_mode() == "dose_rate_wash"

        if is_rate_mode:
            # Two-zone FLASH colormap:
            #   sub-FLASH (below threshold): dark blue → purple
            #   FLASH zone (above threshold): green → yellow → red
            dvh = getattr(self.app, "dvh_panel", None)
            threshold = (float(dvh._uhdr_spin.value())
                         if dvh and hasattr(dvh, "_uhdr_spin") else 40.0)
            max_val = max(self._max_dose, threshold * 1.001)
            lut.SetRange(0, max_val)
            lut.SetTableValue(0, 0, 0, 0, 0)   # transparent at zero
            sub_colors = [
                (0.05, 0.05, 0.50),   # dark blue
                (0.20, 0.00, 0.60),   # purple
                (0.40, 0.00, 0.70),   # violet
            ]
            flash_colors = [
                (0.00, 0.80, 0.20),   # green    (FLASH boundary)
                (1.00, 1.00, 0.00),   # yellow
                (1.00, 0.40, 0.00),   # orange
                (1.00, 0.00, 0.00),   # red
            ]
            t_thresh = threshold / max_val          # 0–1 position of threshold
            n_sub = max(1, int(t_thresh * 255))     # table entries below threshold
            n_flash = 255 - n_sub                   # entries in FLASH zone

            def _lerp(colors, t):
                seg = t * (len(colors) - 1)
                lo = int(seg)
                hi = min(lo + 1, len(colors) - 1)
                f = seg - lo
                return tuple(colors[lo][c] * (1 - f) + colors[hi][c] * f for c in range(3))

            for i in range(1, n_sub + 1):
                t = (i - 1) / max(n_sub - 1, 1)
                r, g, b = _lerp(sub_colors, t)
                lut.SetTableValue(i, r, g, b, 0.8)
            for i in range(n_sub + 1, 256):
                t = (i - n_sub - 1) / max(n_flash - 1, 1)
                r, g, b = _lerp(flash_colors, t)
                lut.SetTableValue(i, r, g, b, 0.8)
        else:
            # Standard rainbow dose colormap (absolute dose wash / iso).
            if self._is_dose_normalized():
                lut.SetRange(0, self.prescription_dose * 1.2)
            else:
                lut.SetRange(0, self._max_dose)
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

    def _setup_dose_overlays(self):
        if not self.dose_image or not self.views:
            return
        lut = self._make_dose_lut()
        opacity = self.dose_opacity_slider.value() / 100.0
        show = self._dose_display_mode() in ("wash", "dose_rate_wash")

        ren_map = self._ren_map
        for view_name, d in self.views.items():
            old = self.dose_actors.get(view_name)
            if old:
                ren_map[view_name].RemoveActor(old)

            ct_reslice = d["reslice"]

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(self.dose_image)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToLinear()
            reslice.SetBackgroundLevel(0)
            # Copy CT reslice axes directly — both images are in LPS world space.
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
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
        if not self.dose_image or not self.views:
            return
        ren_map = self._ren_map
        mode = self._dose_display_mode()
        show = mode in ("iso", "dose_rate_iso")
        is_dr = mode == "dose_rate_iso"

        if is_dr:
            # Dose-rate mode: contours at absolute Gy/s values.
            # dose_image scalars are already in Gy/s (divided by T_irr in
            # _rebuild_dose_vtk), so levels map directly to image values.
            level_list = self._isodose_dr_levels   # (gy_s, color)
            header_txt = "Dose Rate (Gy/s)"
        else:
            # Absolute dose mode: contours are fractions of basis dose.
            level_list = self._isodose_levels      # (fraction, color)
            if self._is_dose_normalized():
                basis = self.prescription_dose
                basis_label = "Rx"
            else:
                basis = self._max_dose
                basis_label = "max"
            header_txt = f"Isodose (% of {basis_label})"

        for view_name in ("Axial", "Coronal", "Sagittal"):
            for a in self.isodose_actors.get(view_name, []):
                ren_map[view_name].RemoveActor(a)
            self.isodose_actors[view_name] = []
            for a in self.isodose_legend_actors.get(view_name, []):
                ren_map[view_name].RemoveActor(a)
            self.isodose_legend_actors[view_name] = []

            header = self._text(
                header_txt,
                0.98, 0.97, size=11, color=(1, 1, 1),
                h_align="right", v_align="top", bold=True,
            )
            header.SetVisibility(show)
            ren_map[view_name].AddActor2D(header)
            self.isodose_legend_actors[view_name].append(header)

            for i, (val, color) in enumerate(level_list):
                if is_dr:
                    level_gy = float(val)          # already Gy/s
                else:
                    level_gy = float(val) * basis  # fraction × basis Gy

                actor = vtk.vtkActor()
                actor.GetProperty().SetColor(*color)
                actor.GetProperty().SetLineWidth(self.isodose_width_slider.value())
                actor.PickableOff()
                actor.SetVisibility(show)
                ren_map[view_name].AddActor(actor)
                actor._isodose_level = level_gy
                self.isodose_actors[view_name].append(actor)

                ny = 0.93 - i * 0.035
                if ny < 0.05:
                    continue
                if is_dr:
                    flash_tag = "  ← FLASH" if abs(val - 40.0) < 1.0 else ""
                    legend_txt = f"{val:g} Gy/s{flash_tag}"
                else:
                    legend_txt = f"{val*100:g} %  —  {level_gy:.2f} Gy"
                legend = self._text(
                    legend_txt,
                    0.98, ny, size=11, color=color,
                    h_align="right", v_align="top", bold=True,
                )
                legend.SetVisibility(show)
                ren_map[view_name].AddActor2D(legend)
                self.isodose_legend_actors[view_name].append(legend)

    def _update_dose_overlay(self, view_name):
        if view_name not in self.dose_reslices or view_name not in self.views:
            return
        ct_reslice = self.views[view_name]["reslice"]
        reslice = self.dose_reslices[view_name]
        reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
        reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
        reslice.Update()

    def _update_isodose_overlay(self, view_name):
        """Build smooth isodose contours on the current dose slab.

        Standard TPS smoothness recipe:
          1. Mask dose to inside body (optional; kills contours that would
             trail off into air or table noise).
          2. Light Gaussian smooth on the dose to kill voxel-scale noise
             that would otherwise produce hairy contours.
          3. Cubic upsample 3x so the marching-squares step has subpixel
             detail to walk through — this is what actually makes the
             contours look "drawn" rather than staircased.
          4. vtkContourFilter at each isodose level.
          5. vtkSplineFilter to interpolate a smooth curve through the
             contour points.
        """
        if view_name not in self.dose_reslices:
            return
        dose_reslice = self.dose_reslices[view_name]

        # Step 1: optional body-mask stencil.
        contour_input_port = dose_reslice.GetOutputPort()
        body_reslice = self._isodose_body_reslices.get(view_name)
        if body_reslice is not None:
            ct_reslice = self.views[view_name]["reslice"]
            body_reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            body_reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
            body_reslice.Update()
            stencil_src = vtk.vtkImageToImageStencil()
            stencil_src.SetInputData(body_reslice.GetOutput())
            stencil_src.ThresholdByUpper(0.5)
            stencil_src.Update()
            stencil = vtk.vtkImageStencil()
            stencil.SetInputConnection(dose_reslice.GetOutputPort())
            stencil.SetStencilData(stencil_src.GetOutput())
            stencil.SetBackgroundValue(0.0)
            stencil.ReverseStencilOff()
            stencil.Update()
            contour_input_port = stencil.GetOutputPort()

        # Step 2: Gaussian smooth on the 2D dose slab. Sigma is set from the
        # smoothness slider (0 → no smoothing, ~5 → very soft contours).
        sigma = self.isodose_smooth_slider.value() * 0.1
        smooth = vtk.vtkImageGaussianSmooth()
        smooth.SetInputConnection(contour_input_port)
        smooth.SetDimensionality(2)
        smooth.SetStandardDeviations(sigma, sigma, 0.0)
        smooth.SetRadiusFactors(max(sigma * 2.0, 0.5), max(sigma * 2.0, 0.5), 0.0)

        # Step 3: cubic upsample 3x in-plane.
        resample = vtk.vtkImageResample()
        resample.SetInputConnection(smooth.GetOutputPort())
        resample.SetAxisMagnificationFactor(0, 3.0)
        resample.SetAxisMagnificationFactor(1, 3.0)
        resample.SetInterpolationModeToCubic()
        resample.Update()

        # Step 4 + 5: per-level contour + spline smoothing.
        for actor in self.isodose_actors.get(view_name, []):
            level_gy = actor._isodose_level
            contour = vtk.vtkContourFilter()
            contour.SetInputConnection(resample.GetOutputPort())
            contour.SetValue(0, level_gy)

            spline = vtk.vtkSplineFilter()
            spline.SetInputConnection(contour.GetOutputPort())
            spline.SetSubdivideToLength()
            spline.SetLength(0.5)  # mm; smaller → smoother but more verts

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(spline.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor.SetMapper(mapper)

    def _update_rt_overlays(self, view_name):
        self._update_dose_overlay(view_name)
        self._update_isodose_overlay(view_name)

    def _dose_display_mode(self):
        """One of "off", "wash", "iso", "dose_rate_wash", "dose_rate_iso"."""
        idx = self.dose_display_combo.currentIndex() if hasattr(self, "dose_display_combo") else 0
        modes = ("off", "wash", "iso", "dose_rate_wash", "dose_rate_iso")
        return modes[idx] if 0 <= idx < len(modes) else "off"

    def _on_dose_display_changed(self, _idx):
        mode = self._dose_display_mode()
        is_dose_rate = mode in ("dose_rate_wash", "dose_rate_iso")
        if is_dose_rate and hasattr(self, "_dose_raw"):
            dvh = getattr(self.app, "dvh_panel", None)
            if dvh and hasattr(dvh, "_prf_spin"):
                prf = dvh._prf_spin.value()
                pulse_s = dvh._pulse_us_spin.value() / 1_000_000.0   # µs → s
                n_p = dvh._n_pulses_spin.value()
                self._dose_rate_Ttotal = max((n_p - 1) / prf + pulse_s, 1e-12)
            elif not self._dose_rate_Ttotal:
                self._dose_rate_Ttotal = 0.001
            self._rebuild_dose_vtk()
        elif hasattr(self, "_dose_raw") and not is_dose_rate:
            self._dose_rate_Ttotal = None
            self._rebuild_dose_vtk()
        # Update sidebar label to reflect current units.
        if hasattr(self, "_dose_scale_lbl"):
            self._dose_scale_lbl.setText(
                "Dose Scale (×)  →  DR (Gy/s)" if is_dose_rate else "Dose Scale (×)"
            )
        # Update isodose levels label + text field for the active mode.
        if hasattr(self, "_isodose_label"):
            if mode == "dose_rate_iso":
                self._isodose_label.setText("DR Isodose Levels (Gy/s)")
                self.isodose_levels_edit.setText(
                    ", ".join(f"{v:g}" for v, _ in self._isodose_dr_levels)
                )
                self.isodose_levels_edit.setToolTip(
                    "Absolute dose rate levels in Gy/s (e.g. '10, 40, 100, 200, 400'). "
                    "40 Gy/s = FLASH threshold."
                )
            else:
                self._isodose_label.setText("Isodose Levels (% of max)")
                self.isodose_levels_edit.setText(
                    ", ".join(f"{v*100:g}" for v, _ in self._isodose_levels)
                )
                self.isodose_levels_edit.setToolTip(
                    "Comma-separated list of isodose levels as percentages of the "
                    "maximum dose, e.g. '20, 50, 80, 95, 100, 110'."
                )
        if is_dose_rate and hasattr(self, "dose_image") and self.dose_image:
            self._setup_dose_overlays()
        wash = mode in ("wash", "dose_rate_wash")
        iso = mode in ("iso", "dose_rate_iso")
        for actor in self.dose_actors.values():
            actor.SetVisibility(wash)
        # Rebuild isodose actors + legend (basis and unit may have changed between
        # Gy and Gy/s), then fill in contour geometry for each view.
        if iso:
            self._setup_isodose_actors()
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        for actors in self.isodose_actors.values():
            for a in actors:
                a.SetVisibility(iso)
        for actors in self.isodose_legend_actors.values():
            for a in actors:
                a.SetVisibility(iso)
        self.render_window.Render()

    def _on_dose_opacity_changed(self, value):
        opacity = value / 100.0
        for actor in self.dose_actors.values():
            actor.SetOpacity(opacity)
        self.render_window.Render()

    def _on_isodose_width_changed(self, value):
        for actors in self.isodose_actors.values():
            for a in actors:
                a.GetProperty().SetLineWidth(value)
        self.render_window.Render()

    def _on_isodose_smooth_changed(self, _value):
        if self._dose_display_mode() not in ("iso", "dose_rate_iso"):
            return
        for view_name in self.isodose_actors:
            self._update_isodose_overlay(view_name)
        self.render_window.Render()

    def _on_isodose_levels_changed(self):
        """Re-parse the levels textbox and rebuild the isodose actors."""
        text = self.isodose_levels_edit.text().strip()
        is_dr = self._dose_display_mode() == "dose_rate_iso"
        try:
            values = []
            for part in text.replace(";", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                values.append(float(part))
        except ValueError:
            self.app.statusBar().showMessage(
                f"Invalid isodose levels: {text!r}. Use comma-separated numbers."
            )
            return
        if not values:
            return
        if is_dr:
            # Dose-rate mode: values are absolute Gy/s.
            # Colour palette consistent with the two-zone FLASH LUT.
            dr_palette = [
                (0.10, 0.10, 0.80),   # deep blue  (sub-FLASH)
                (0.00, 0.80, 0.20),   # green      (FLASH threshold)
                (1.00, 1.00, 0.00),   # yellow
                (1.00, 0.40, 0.00),   # orange
                (1.00, 0.00, 0.50),   # magenta
            ]
            self._isodose_dr_levels = [
                (v, dr_palette[i % len(dr_palette)]) for i, v in enumerate(values)
            ]
        else:
            # Absolute dose mode: values are percentages.
            palette = [
                (1.0, 0.0, 0.5), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, 1.0, 1.0), (0.0, 0.0, 1.0),
            ]
            self._isodose_levels = [
                (v / 100.0, palette[i % len(palette)]) for i, v in enumerate(values)
            ]
        if not self.dose_image:
            return
        self._setup_isodose_actors()
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        self.render_window.Render()

    def _on_isodose_body_changed(self, _idx):
        """Set the structure used to clip the isodose contours."""
        name = self.isodose_body_combo.currentText()
        if name == "(none)":
            self._isodose_body_name = None
            self._isodose_body_reslices = {}
        else:
            mask_vtk = self.structures.get(name, {}).get("vtk_mask")
            if mask_vtk is None:
                self._isodose_body_name = None
                self._isodose_body_reslices = {}
            else:
                self._isodose_body_name = name
                self._isodose_body_reslices = {}
                for view_name in ("Axial", "Coronal", "Sagittal"):
                    r = vtk.vtkImageReslice()
                    r.SetInputData(mask_vtk)
                    r.SetOutputDimensionality(2)
                    r.SetInterpolationModeToNearestNeighbor()
                    r.SetAutoCropOutput(True)
                    self._isodose_body_reslices[view_name] = r
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
            self.render_window.Render()

    def _refresh_isodose_body_combo(self):
        """Repopulate the body-clip dropdown from current structures, keeping
        the current selection if still present."""
        if not hasattr(self, "isodose_body_combo"):
            return
        current = self.isodose_body_combo.currentText()
        self.isodose_body_combo.blockSignals(True)
        self.isodose_body_combo.clear()
        self.isodose_body_combo.addItem("(none)")
        for name in self.structures:
            self.isodose_body_combo.addItem(name)
        idx = self.isodose_body_combo.findText(current)
        self.isodose_body_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.isodose_body_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Reference Point / Dose Normalization
    # ------------------------------------------------------------------

    def _refresh_ref_structure_combo(self):
        """Repopulate the ref-point structure dropdown, preserving selection."""
        if not hasattr(self, "ref_structure_combo"):
            return
        current = self.ref_structure_combo.currentText()
        self.ref_structure_combo.blockSignals(True)
        self.ref_structure_combo.clear()
        self.ref_structure_combo.addItem("(none)")
        for name in self.structures:
            self.ref_structure_combo.addItem(name)
        idx = self.ref_structure_combo.findText(current)
        self.ref_structure_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ref_structure_combo.blockSignals(False)
        # Signals are deliberately blocked while the combo is rebuilt, so
        # keep the cached selection in sync explicitly.  Otherwise the UI can
        # show a structure while normalization still sees the previous value.
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if selected == "(none)" else selected

    def _apply_ref_anchor_visibility(self):
        """Show/hide ref-point widgets based on the current anchor mode."""
        if not hasattr(self, "ref_anchor_combo"):
            return
        mode = self.ref_anchor_mode
        self._ref_structure_row.setVisible(mode in ("centroid", "dvh_stat"))
        self._ref_dvh_row.setVisible(mode == "dvh_stat")
        self._ref_click_row_widget.setVisible(mode in ("click", "centroid"))

    def _all_renderers(self):
        """The 3 MPR renderers + the 3D renderer."""
        return [self.views[v]["renderer"] for v in ("Axial", "Coronal", "Sagittal")] + [self.ren_3d]

    def _is_dose_normalized(self):
        """True when a reference point has been set and produced a valid
        anchor value. Drives prescription-relative LUT range and isodose
        thresholds so the rescale is visible in the wash AND the contours."""
        return (
            getattr(self, "ref_point_anchor_value", None) is not None
            and getattr(self, "prescription_dose", 0.0) > 0.0
        )

    # ── Click capture ────────────────────────────────────────────────────

    def _on_ref_point_toggle(self, checked):
        # Sticky: while checked, every click on an MPR captures a new point.
        # User explicitly clicks the button again (or presses Esc) to stop.
        self.ref_point_btn.setText(
            "Click MPR, Toggle"
            if checked else "Set / Move Ref Point"
        )

    def _capture_ref_point(self, x_pixel, y_pixel, renderer):
        """Convert click pixel coords → world LPS (mm), drop a sphere, normalize.

        vtkPropPicker on a 2D vtkImageReslice → vtkImageActor pipeline
        returns the position in the *reslicer's output frame* (out_x, out_y, 0)
        — NOT in world LPS. We must transform back through the reslice axes
        matrix to recover the actual slice-axis component (otherwise axial
        clicks come out at world Z=0, the marker floats in space in the 3D
        view, and the dose ROI bbox falls outside the dose grid).
        """
        # 1) Identify which view was clicked.
        view_name = None
        for name, d in self.views.items():
            if d.get("renderer") is renderer:
                view_name = name
                break
        if view_name is None:
            return
        d = self.views[view_name]

        # 2) Pick on the actor to get position in the output (reslice) frame.
        picker = vtk.vtkPropPicker()
        if picker.Pick(x_pixel, y_pixel, 0, renderer):
            out_pt = picker.GetPickPosition()
        else:
            wp = vtk.vtkWorldPointPicker()
            wp.Pick(x_pixel, y_pixel, 0, renderer)
            out_pt = wp.GetPickPosition()

        # 3) Transform output-frame → world LPS via the reslice axes matrix.
        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            self.ref_point_world = tuple(out_pt)
        else:
            in_h = [out_pt[0], out_pt[1], out_pt[2], 1.0]
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint(in_h, lps_h)
            # 4) Snap the slice-axis component to the actual slice plane —
            #    the picker's "0" along the slice normal means "on the focal
            #    plane", which equals the slice plane's world position along
            #    that axis.
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            axis = d.get("axis", 2)
            lps_world = [lps_h[0], lps_h[1], lps_h[2]]
            lps_world[axis] = plane_origin[axis]
            self.ref_point_world = tuple(lps_world)

        self._compute_ref_point_voxel()
        self._place_ref_point_marker()
        # Toggle stays ON so the user can keep clicking to refine the
        # position. They turn it off explicitly when satisfied.
        self.render_window.Render()

    def _compute_ref_point_voxel(self):
        """Map ref_point_world (mm) → center voxel index into _dose_raw, clamped."""
        if self.ref_point_world is None or not hasattr(self, "_dose_raw"):
            self.ref_point_voxel = None
            return
        wx, wy, wz = self.ref_point_world
        ox, oy, oz = self._dose_origin_lps
        sx, sy, sz = self._dose_spacing
        nx, ny, nz = self._dose_dims                        # VTK order (X, Y, Z)
        ix = int(round((wx - ox) / sx)); ix = max(0, min(nx - 1, ix))
        iy = int(round((wy - oy) / sy)); iy = max(0, min(ny - 1, iy))
        iz = int(round((wz - oz) / sz)); iz = max(0, min(nz - 1, iz))
        self.ref_point_voxel = (ix, iy, iz)

    def _ref_point_mean_dose(self):
        """Mean of self._dose_raw inside the spherical ROI centered on
        self.ref_point_world. Returns (mean_dose_gy, n_voxels) or None."""
        if self.ref_point_world is None or not hasattr(self, "_dose_raw"):
            return None
        wx, wy, wz = self.ref_point_world
        ox, oy, oz = self._dose_origin_lps
        sx, sy, sz = self._dose_spacing
        nx, ny, nz = self._dose_dims
        r = float(self.ref_point_radius_mm)
        ix0 = max(0, int(np.floor((wx - r - ox) / sx)))
        ix1 = min(nx, int(np.ceil((wx + r - ox) / sx)) + 1)
        iy0 = max(0, int(np.floor((wy - r - oy) / sy)))
        iy1 = min(ny, int(np.ceil((wy + r - oy) / sy)) + 1)
        iz0 = max(0, int(np.floor((wz - r - oz) / sz)))
        iz1 = min(nz, int(np.ceil((wz + r - oz) / sz)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            return None
        zs = np.arange(iz0, iz1) * sz + oz
        ys = np.arange(iy0, iy1) * sy + oy
        xs = np.arange(ix0, ix1) * sx + ox
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        mask = (X - wx) ** 2 + (Y - wy) ** 2 + (Z - wz) ** 2 <= r * r
        if not mask.any():
            if self.ref_point_voxel is None:
                return None
            ix, iy, iz = self.ref_point_voxel
            return float(self._dose_raw[iz, iy, ix]), 1
        sub = self._dose_raw[iz0:iz1, iy0:iy1, ix0:ix1]
        return float(sub[mask].mean()), int(mask.sum())

    def _place_ref_point_marker(self):
        """Render a yellow sphere at ref_point_world in the 3D view, and
        per-slice ring markers in each MPR view using reslice-output coords."""
        # Clear old 3D sphere
        if self.ref_point_actor is not None:
            self.ren_3d.RemoveActor(self.ref_point_actor)
            self.ref_point_actor = None
        # Clear old per-MPR ring actors
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d and d.get("ref_point_actor_2d") is not None:
                d["renderer"].RemoveActor(d["ref_point_actor_2d"])
                d["ref_point_actor_2d"] = None
        if self.ref_point_world is None:
            return

        # 3D world-space sphere
        src = vtk.vtkSphereSource()
        src.SetRadius(self.ref_point_radius_mm)
        src.SetCenter(*self.ref_point_world)
        src.SetThetaResolution(24)
        src.SetPhiResolution(24)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 1.0, 0.0)
        actor.GetProperty().SetOpacity(0.55)
        self.ref_point_actor = actor
        self.ren_3d.AddActor(actor)

        # Per-MPR ring markers in reslice-output coords so they render
        # correctly regardless of view orientation or flip.
        wx, wy, wz = self.ref_point_world
        r = self.ref_point_radius_mm
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None:
                continue
            reslice = d["reslice"]
            axes = reslice.GetResliceAxes()
            if axes is None:
                continue
            inv = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(axes, inv)
            out_h = [0.0, 0.0, 0.0, 1.0]
            inv.MultiplyPoint([wx, wy, wz, 1.0], out_h)
            out_x, out_y = out_h[0], out_h[1]

            disk = vtk.vtkRegularPolygonSource()
            disk.SetNumberOfSides(40)
            disk.SetRadius(r)
            disk.SetCenter(out_x, out_y, 0.0)
            disk.GeneratePolygonOff()
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(disk.GetOutputPort())
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(1.0, 1.0, 0.0)
            a.GetProperty().SetLineWidth(2.0)
            a.GetProperty().SetOpacity(0.9)
            d["ref_point_actor_2d"] = a
            d["renderer"].AddActor(a)

        self._update_ref_point_marker_visibility()

    def _update_ref_point_marker_visibility(self):
        """Show/hide per-MPR ref-point rings based on whether the ref point
        falls within ±½ voxel of the current slice plane."""
        if self.ref_point_world is None:
            return
        wx, wy, wz = self.ref_point_world
        world = (wx, wy, wz)
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None or d.get("ref_point_actor_2d") is None:
                continue
            axis = d.get("axis", 2)
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            sp = d["spacing"] if d.get("spacing") else 1.0
            visible = abs(world[axis] - plane_origin[axis]) <= abs(sp) * 0.5
            # Comparisons involving NumPy-derived centroids yield np.bool_,
            # while VTK's Python wrapper requires a native bool/int.
            d["ref_point_actor_2d"].SetVisibility(bool(visible))

    # ── Mode-dispatch & param-change handlers ────────────────────────────

    def _update_ref_point_dose(self):
        """Compute the anchor value for the active mode, set scale factor,
        rebuild dose pipeline."""
        # Treat the controls as the source of truth at the moment Normalize is
        # clicked.  Combo boxes can be repopulated with signals blocked, and a
        # stale cached value previously made this action return silently even
        # though the requested mode and structure were visible in the UI.
        mode_index = self.ref_anchor_combo.currentIndex()
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[mode_index]
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if selected == "(none)" else selected
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()
        self.ref_target_pct = float(self.ref_target_spin.value())
        self.prescription_dose = float(self.prescription_dose_spin.value())

        if not hasattr(self, "_dose_raw"):
            self.ref_dose_scale_factor = 1.0
            self.ref_point_anchor_value = None
            self.ref_point_lbl.setText("Normalization failed: load an RTDose first.")
            return

        anchor_value, n_voxels, summary = None, None, ""
        mode = self.ref_anchor_mode

        if mode == "click":
            if self.ref_point_world is None:
                self._refresh_ref_point_label()
                return
            result = self._ref_point_mean_dose()
            if result is None:
                self._refresh_ref_point_label()
                return
            anchor_value, n_voxels = result
            summary = f"ROI mean (r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"

        elif mode == "centroid":
            if not self.ref_structure_name:
                self.ref_point_lbl.setText(
                    "Normalization failed: select a structure."
                )
                return
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is None:
                self._refresh_ref_point_label()
                return
            self.ref_point_world = centroid
            self._compute_ref_point_voxel()
            self._place_ref_point_marker()
            result = self._ref_point_mean_dose()
            if result is None:
                self._refresh_ref_point_label()
                return
            anchor_value, n_voxels = result
            summary = (
                f"Centroid of '{self.ref_structure_name}' "
                f"(r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"
            )

        elif mode == "dvh_stat":
            if not self.ref_structure_name:
                self.ref_point_lbl.setText(
                    "Normalization failed: select a structure."
                )
                return
            anchor_value, n_voxels, coverage = self._compute_dvh_stat(
                self.ref_structure_name, self.ref_dvh_stat
            )
            if anchor_value is None:
                self.ref_point_lbl.setText(
                    "Normalization failed: the selected structure does not "
                    "overlap the dose grid."
                )
                return
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is not None:
                self.ref_point_world = centroid
                self._place_ref_point_marker()
            summary = (
                f"{self.ref_dvh_stat} of '{self.ref_structure_name}' (n={n_voxels})"
            )
            if (coverage is not None
                    and coverage < utils.DOSE_COVERAGE_WARN_THRESHOLD):
                # The scale factor below rescales the whole plan, so a
                # statistic taken from a partly-scored ROI must not pass
                # unremarked.
                summary += (
                    f"\n⚠ only {100.0 * coverage:.1f}% of "
                    f"'{self.ref_structure_name}' is inside the dose grid — "
                    f"{self.ref_dvh_stat} is from the covered part only"
                )

        self.ref_point_anchor_value = anchor_value
        if anchor_value is None or anchor_value <= 0.0:
            self.ref_dose_scale_factor = 1.0
            self._refresh_ref_point_label(summary=summary, zero=True)
            return

        target_dose = self.prescription_dose * (self.ref_target_pct / 100.0)
        new_scale = target_dose / anchor_value
        # Fold the normalization into the Dose Scale spinner so the user
        # sees the actual effective scale and there's a single source of
        # truth. ref_dose_scale_factor stays at 1.0 (no-op multiplier).
        self.ref_dose_scale_factor = 1.0
        if hasattr(self, "dose_scale_spin"):
            self.dose_scale_spin.blockSignals(True)
            self.dose_scale_spin.setValue(new_scale)
            self.dose_scale_spin.blockSignals(False)
        self._refresh_ref_point_label(summary=summary)
        self._rebuild_dose_vtk()
        self._setup_dose_overlays()
        # _setup_dose_overlays recreates the actors with new levels but
        # doesn't build the contour pipeline — that's per-view.
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        self.render_window.Render()

    def _refresh_ref_point_label(self, summary="", zero=False):
        if not hasattr(self, "ref_point_lbl"):
            return
        head = {"click": "Click", "centroid": "Centroid", "dvh_stat": "DVH"}[
            self.ref_anchor_mode
        ]
        if self.ref_point_anchor_value is None:
            self.ref_point_lbl.setText(f"{head}: not set")
            return
        target_dose = self.prescription_dose * (self.ref_target_pct / 100.0)
        coord = ""
        if self.ref_point_world is not None and self.ref_anchor_mode != "dvh_stat":
            wx, wy, wz = self.ref_point_world
            coord = f"[{wx:.1f}, {wy:.1f}, {wz:.1f}] mm\n"
        if zero:
            self.ref_point_lbl.setText(f"{coord}{summary}\nValue: 0 Gy (cannot normalize)")
        else:
            # The effective scale lives in dose_scale_spin (we fold the
            # ref-point factor in there so the user can see + tweak it).
            eff_scale = (
                self.dose_scale_spin.value()
                if hasattr(self, "dose_scale_spin") else 1.0
            )
            self.ref_point_lbl.setText(
                f"{coord}{summary}\n"
                f"Raw {self.ref_point_anchor_value:.6g} Gy → "
                f"{target_dose:.2f} Gy "
                f"({self.ref_target_pct:.1f}% × Rx, ×{eff_scale:.3f})"
            )

    def _on_prescription_dose_changed(self, value):
        self.prescription_dose = float(value)

    def _on_ref_point_radius_changed(self, value):
        self.ref_point_radius_mm = float(value)
        self._place_ref_point_marker()

    def _on_ref_anchor_mode_changed(self, idx):
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[idx]
        self._apply_ref_anchor_visibility()

    def _on_ref_structure_changed(self, _idx):
        name = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if name == "(none)" else name

    def _on_ref_dvh_stat_changed(self, _idx):
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()

    def _on_ref_target_changed(self, value):
        self.ref_target_pct = float(value)

    # ── Structure helpers ────────────────────────────────────────────────

    def _compute_structure_centroid_mm(self, name):
        """Center-of-mass of the structure mask in world (mm), or None."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None
        dims = mask_vtk.GetDimensions()                   # (nx, ny, nz)
        spacing = mask_vtk.GetSpacing()
        origin = mask_vtk.GetOrigin()
        arr = vtk_to_numpy(mask_vtk.GetPointData().GetScalars())
        arr = arr.reshape((dims[2], dims[1], dims[0]))    # (nz, ny, nx)
        idx = np.argwhere(arr > 0)
        if idx.size == 0:
            return None
        cz, cy, cx = idx.mean(axis=0)
        return (
            origin[0] + cx * spacing[0],
            origin[1] + cy * spacing[1],
            origin[2] + cz * spacing[2],
        )

    def _compute_dvh_stat(self, name, stat):
        """Resample the structure mask onto the dose grid, mask _dose_raw,
        return (value_gy, n_voxels, coverage). `stat` ∈ {D5..D99, Mean}.

        `coverage` is the fraction of the structure inside the dose grid
        (TPS-008); anchoring a normalization on a truncated ROI rescales the
        whole plan off a statistic computed from only part of it."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None or not hasattr(self, "_dose_raw"):
            return None, None, None

        reslicer = vtk.vtkImageReslice()
        reslicer.SetInputData(mask_vtk)
        reslicer.SetOutputOrigin(*self._dose_origin_lps)
        reslicer.SetOutputSpacing(*self._dose_spacing)
        reslicer.SetOutputExtent(
            0, self._dose_dims[0] - 1,
            0, self._dose_dims[1] - 1,
            0, self._dose_dims[2] - 1,
        )
        reslicer.SetInterpolationModeToNearestNeighbor()
        reslicer.Update()
        out = reslicer.GetOutput()
        mask_arr = vtk_to_numpy(out.GetPointData().GetScalars())
        mask_arr = mask_arr.reshape(
            (self._dose_dims[2], self._dose_dims[1], self._dose_dims[0])
        ).astype(bool)
        if not mask_arr.any():
            return None, 0, 0.0
        try:
            coverage, _, _ = utils.dose_grid_coverage(
                mask_vtk, self._dose_origin_lps, self._dose_spacing, self._dose_dims
            )
        except Exception:
            coverage = None
        values = self._dose_raw[mask_arr]
        n = int(values.size)
        if stat == "Mean":
            return float(values.mean()), n, coverage
        if not stat.startswith("D"):
            return None, n, coverage
        pct = float(stat[1:])                # D95 → 95
        return float(np.percentile(values, 100.0 - pct)), n, coverage

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "render_window"):
            self.render_window.Render()

    def cleanup(self):
        """Called by MainWindow.closeEvent — disable widgets, finalize VTK."""
        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        if hasattr(self, "vtk_widget"):
            self.vtk_widget.Finalize()
