"""CT Viewer panel — VTK 2x2 MPR + 3D + RT overlays + sidebar controls.

Owns the entire CT visualisation pipeline: DICOM/NIfTI ingest, MPR reslicers,
3D smart-volume mapper, isosurface, RTStruct/NIfTI segmentation overlays,
RTDose colourwash + isodose lines, save NIfTI / DICOM exporters.
Reads ``self.app.recents`` and writes to ``self.app.statusBar()`` /
``self.app.home_panel.refresh_status()``.
"""

import csv
import os
import sys

import numpy as np
import vtk
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils
from panels import contouring
from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox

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

# Height in pixels reserved at the top of each MPR viewport for the slice bar.
# The VTK viewport normalized coords are inset by this amount so the bar strip
# is never overdrawn by OpenGL rendering.
_BAR_H = 26

# Sentinel viewports — actual normalized coords are computed dynamically in
# _reposition_overlay_bars() once the widget is sized.  These are used only
# for the initial renderer creation (they get updated on first resize).
VIEWPORTS = {
    "Axial":    (0.0, 0.5,  0.5, 1.0),
    "Coronal":  (0.5, 0.5,  1.0, 1.0),
    "Sagittal": (0.0, 0.0,  0.5, 0.5),
    "3D":       (0.5, 0.0,  1.0, 0.5),
}


class _VtkArea(QWidget):
    """Container that holds the VTK widget + overlay slice-bar widgets.

    Children have no layout — they are positioned via absolute setGeometry()
    calls from CTViewerPanel._reposition_overlay_bars().  The container fires
    that method whenever it is resized so everything stays in sync.
    """
    def __init__(self, reposition_fn):
        super().__init__()
        self._reposition_fn = reposition_fn
        self.setMinimumSize(200, 200)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_fn()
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

    # Sub-voxel +Z nudge (cameras look down -Z) so the film composites above
    # the other 2D props, which are all coplanar at z=0.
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
        self.ptv_name = None          # structure chosen as PTV (planning target)
        self.rtstruct_path = None
        self._rtdose_path = None
        self._nifti_seg_path = None
        self._dose_rate_Ttotal = None   # set by DVH panel when DRVH is computed
        self._rtstruct_ds = None              # retained pydicom RTSTRUCT Dataset (DVH input)
        self._dose_ds = None                  # retained pydicom RTDose Dataset (DVH input)
        self.dose_image = None
        self.dose_reslices = {}
        self.dose_actors = {}
        # 3D dose cloud in the bottom-right viewport (built on first dose load)
        self.dose_volume_actor = None
        self._dose_3d_opacity_tf = None
        self._dose_3d_color_tf = None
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

        # Reference Point / Dose Normalization state.
        # Default anchor is the structure centroid — it needs no viewport
        # interaction, so normalization works straight after a dose load.
        self.ref_anchor_mode = "centroid"       # "click" | "centroid" | "dvh_stat"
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
        self.ct_path = None            # DICOM folder *or* NIfTI file (study save)

        # Interactive contouring (section 6). ``contour_volumes`` holds the
        # editable uint8 (nz, ny, nx) mask for each hand-drawn structure; the
        # rendered copy lives in self.structures[name]["vtk_mask"].
        self.contour_volumes = {}
        self.contour_axis_hint = {}    # name → last drawn slice axis
        self._contour_active = None
        self._contour_stroke = None
        self._contour_undo = []        # (name, axis, index, previous slice)
        self._contour_last_slice = None

        # ---- Layout ----
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        # Splitter added later — keep reference so we can set initial sizes
        self._main_splitter = None

        # ---- Sidebar ----
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(10, 10, 10, 10)
        sb.setSpacing(8)

        # ── 1 · Load Data (essential — all loaders in one place) ────────────
        _, ld = self._collapsible_section("1 · Load Data", sb, expanded=True)

        btn_load = QPushButton("Open CT  (DICOM / NIfTI)…")
        btn_load.setObjectName("primaryButton")
        btn_load.clicked.connect(self._on_load)
        ld.addWidget(btn_load)

        btn_rtstruct = QPushButton("Load RTStruct (.dcm)")
        btn_rtstruct.clicked.connect(self._on_load_rtstruct)
        ld.addWidget(btn_rtstruct)
        btn_nifti_seg = QPushButton("Load NIfTI Seg (.nii / .nii.gz)")
        btn_nifti_seg.clicked.connect(self._on_load_nifti_seg)
        ld.addWidget(btn_nifti_seg)
        btn_rtdose = QPushButton("Load RTDose (.dcm)")
        btn_rtdose.clicked.connect(self._on_load_rtdose)
        ld.addWidget(btn_rtdose)

        self.info_label = QLabel("No data loaded.")
        self.info_label.setWordWrap(True)
        self.info_label.setObjectName("mutedLabel")
        ld.addWidget(self.info_label)

        # ── 2 · View Controls ───────────────────────────────────────────────
        _, vc = self._collapsible_section("2 · View Controls", sb, expanded=True)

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

        # Slice sliders are created later as per-panel overlay bars above VTK.
        # Placeholders here so existing code that accesses self.slice_* still works.
        self.slice_axial = self._make_slider(0, 0, 0)
        self.slice_coronal = self._make_slider(0, 0, 0)
        self.slice_sagittal = self._make_slider(0, 0, 0)
        for slider in (self.slice_axial, self.slice_coronal, self.slice_sagittal):
            slider.setEnabled(False)
            slider.setVisible(False)
        self.slice_axial.valueChanged.connect(lambda v: self._on_slice_slider("Axial", v))
        self.slice_coronal.valueChanged.connect(lambda v: self._on_slice_slider("Coronal", v))
        self.slice_sagittal.valueChanged.connect(lambda v: self._on_slice_slider("Sagittal", v))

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

        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLineEdit

        # ── 3 · Contours (RTStruct / NIfTI seg) ─────────────────────────────
        _, ct = self._collapsible_section("3 · Contours", sb, expanded=True)

        ct.addWidget(QLabel("Structures  (click name to toggle visibility)"))
        self.struct_list = QListWidget()
        self.struct_list.setMaximumHeight(120)
        self.struct_list.itemClicked.connect(self._on_struct_item_clicked)
        ct.addWidget(self.struct_list)
        self.struct_opacity_slider = self._make_slider(0, 100, 50)
        self.struct_opacity_slider.valueChanged.connect(self._on_struct_opacity_changed)
        ct.addLayout(self._labeled_slider("Opacity %:", self.struct_opacity_slider))
        self.struct_fill_cb = QCheckBox("Show fill")
        self.struct_fill_cb.setChecked(True)
        self.struct_fill_cb.toggled.connect(self._on_struct_fill_toggled)
        ct.addWidget(self.struct_fill_cb)

        ct.addWidget(self._separator())
        _lbl_ptv = QLabel("PTV — planning target")
        _lbl_ptv.setStyleSheet("font-weight: 600;")
        ct.addWidget(_lbl_ptv)
        self.ptv_combo = QComboBox()
        self.ptv_combo.addItem("(select PTV…)")
        self.ptv_combo.setToolTip(
            "Choose which structure is the planning target volume.\n"
            "The Collimator tab designs its aperture around this structure —\n"
            "selecting a PTV unlocks that step."
        )
        self.ptv_combo.currentIndexChanged.connect(self._on_ptv_changed)
        ct.addWidget(self.ptv_combo)

        # ── 4 · Dose Visualization ──────────────────────────────────────────
        _, dv = self._collapsible_section("4 · Dose Visualization", sb, expanded=True)

        # Mutually-exclusive dose display: off, colour wash, or isodose lines.
        dv.addWidget(QLabel("Dose display"))
        self.dose_display_combo = QComboBox()
        self.dose_display_combo.addItems([
            "Off", "Color wash", "Isodose contours",
            "Dose Rate – Wash", "Dose Rate – Isodose",
        ])
        self.dose_display_combo.currentIndexChanged.connect(
            self._on_dose_display_changed
        )
        dv.addWidget(self.dose_display_combo)

        self.dose_opacity_slider = self._make_slider(0, 100, 40)
        self.dose_opacity_slider.valueChanged.connect(self._on_dose_opacity_changed)
        dv.addLayout(self._labeled_slider("Opacity %:", self.dose_opacity_slider))

        self._dose_scale_lbl = QLabel("Dose Scale (×)")
        dv.addWidget(self._dose_scale_lbl)
        self.dose_scale_spin = NoScrollDoubleSpinBox()
        self.dose_scale_spin.setRange(0.0, 1.0e9)
        self.dose_scale_spin.setDecimals(3)
        self.dose_scale_spin.setSingleStep(1.0)
        self.dose_scale_spin.setValue(1.0)
        self.dose_scale_spin.setMaximumWidth(130)
        self.dose_scale_spin.valueChanged.connect(self._on_dose_scale_changed)
        dv.addWidget(self.dose_scale_spin)

        dv.addWidget(self._separator())
        self._isodose_label = QLabel("Isodose Levels (% of max)")
        dv.addWidget(self._isodose_label)
        self.isodose_levels_edit = QLineEdit("20, 50, 80, 95, 100, 110")
        self.isodose_levels_edit.setToolTip(
            "Comma-separated list of isodose levels as percentages of the "
            "maximum dose, e.g. '20, 50, 80, 95, 100, 110'."
        )
        self.isodose_levels_edit.editingFinished.connect(
            self._on_isodose_levels_changed
        )
        dv.addWidget(self.isodose_levels_edit)

        dv.addWidget(QLabel("Clip to body"))
        self.isodose_body_combo = QComboBox()
        self.isodose_body_combo.addItem("(none)")
        self.isodose_body_combo.setToolTip(
            "Limit isodose contours to inside the selected structure (e.g. body)."
        )
        self.isodose_body_combo.currentIndexChanged.connect(
            self._on_isodose_body_changed
        )
        dv.addWidget(self.isodose_body_combo)

        self.isodose_width_slider = self._make_slider(1, 20, 4)
        self.isodose_width_slider.valueChanged.connect(self._on_isodose_width_changed)
        dv.addLayout(self._labeled_slider("Line width:", self.isodose_width_slider))

        self.isodose_smooth_slider = self._make_slider(0, 50, 10)
        self.isodose_smooth_slider.setToolTip(
            "Gaussian smoothing applied to the dose slab before contouring "
            "(higher = smoother but contours pull toward each other)."
        )
        self.isodose_smooth_slider.valueChanged.connect(
            self._on_isodose_smooth_changed
        )
        dv.addLayout(self._labeled_slider("Smoothness:", self.isodose_smooth_slider))

        # ── 3D dose rendering (bottom-right viewport) ───────────────────────
        dv.addWidget(self._separator())
        self.dose_3d_cb = QCheckBox("Show dose in 3D view")
        self.dose_3d_cb.setChecked(True)
        self.dose_3d_cb.setToolTip(
            "Volume-render the dose cloud on top of the CT in the 3D "
            "(bottom-right) viewport. Appears automatically once a dose "
            "distribution is loaded."
        )
        self.dose_3d_cb.toggled.connect(self._on_dose_3d_toggled)
        dv.addWidget(self.dose_3d_cb)

        self.dose_3d_opacity_slider = self._make_slider(0, 100, 45)
        self.dose_3d_opacity_slider.setToolTip(
            "Overall opacity of the 3D dose cloud."
        )
        self.dose_3d_opacity_slider.valueChanged.connect(
            self._on_dose_3d_opacity_changed
        )
        dv.addLayout(
            self._labeled_slider("3D dose %:", self.dose_3d_opacity_slider)
        )

        self.dose_3d_floor_slider = self._make_slider(1, 90, 20)
        self.dose_3d_floor_slider.setToolTip(
            "Lower display threshold as a % of the dose maximum — voxels "
            "below it are fully transparent, which keeps low-dose haze from "
            "hiding the anatomy."
        )
        self.dose_3d_floor_slider.valueChanged.connect(
            self._on_dose_3d_floor_changed
        )
        dv.addLayout(
            self._labeled_slider("3D threshold %:", self.dose_3d_floor_slider)
        )

        # ── 5 · Dose Normalization / Planning ───────────────────────────────
        self._dn_section_body, dn = self._collapsible_section(
            "5 · Dose Normalization", sb
        )

        dn.addWidget(QLabel(
            "Set a reference point and prescription dose to rescale\n"
            "the display so D_anchor = Target% × Rx."
        ))
        dn.addWidget(self._separator())

        dn.addWidget(QLabel("Prescription Dose (Gy)"))
        self.prescription_dose_spin = NoScrollDoubleSpinBox()
        self.prescription_dose_spin.setRange(0.0, 1.0e6)
        self.prescription_dose_spin.setDecimals(3)
        self.prescription_dose_spin.setSingleStep(0.5)
        self.prescription_dose_spin.setValue(self.prescription_dose)
        self.prescription_dose_spin.setMaximumWidth(130)
        self.prescription_dose_spin.valueChanged.connect(
            self._on_prescription_dose_changed
        )
        dn.addWidget(self.prescription_dose_spin)

        dn.addWidget(QLabel("Target (% of Rx)"))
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
        dn.addWidget(self.ref_target_spin)

        dn.addWidget(QLabel("Anchor method"))
        self.ref_anchor_combo = QComboBox()
        self.ref_anchor_combo.addItems([
            "Click point",
            "Structure centroid",
            "Structure DVH stat",
        ])
        # Centroid is the default (see ref_anchor_mode above) — set the index
        # before connecting so the handler doesn't fire during construction.
        self.ref_anchor_combo.setCurrentIndex(
            ("click", "centroid", "dvh_stat").index(self.ref_anchor_mode)
        )
        self.ref_anchor_combo.currentIndexChanged.connect(
            self._on_ref_anchor_mode_changed
        )
        dn.addWidget(self.ref_anchor_combo)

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
        dn.addWidget(self._ref_structure_row)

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
        dn.addWidget(self._ref_dvh_row)

        # Click toggle + ROI radius (click + centroid modes)
        self._ref_click_row_widget = QWidget()
        cwl = QVBoxLayout(self._ref_click_row_widget)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.setSpacing(4)
        self.ref_point_btn = QPushButton("Set / Move Ref Point")
        self.ref_point_btn.setCheckable(True)
        self.ref_point_btn.setToolTip(
            "Only available with the 'Click point' anchor method. Toggle ON, "
            "then click any MPR view to place or move the reference point. "
            "Toggle OFF when finished."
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
        dn.addWidget(self._ref_click_row_widget)

        self.ref_point_lbl = QLabel("Click: not set")
        self.ref_point_lbl.setWordWrap(True)
        self.ref_point_lbl.setObjectName("mutedLabel")
        dn.addWidget(self.ref_point_lbl)

        self._btn_normalize = QPushButton("Normalize")
        self._btn_normalize.setObjectName("primaryButton")
        self._btn_normalize.setEnabled(False)
        self._btn_normalize.setToolTip(
            "Apply normalization: compute scale factor from the current "
            "anchor value and update the dose display (MPR wash, isodose "
            "contours, 3D dose and the DVH tab)."
        )
        self._btn_normalize.clicked.connect(self._on_normalize_clicked)
        dn.addWidget(self._btn_normalize)

        self._apply_ref_anchor_visibility()

        # ── 6 · Contouring (optional — draw your own structures) ────────────
        self._contour_body, cn = self._collapsible_section("6 · Contouring", sb)

        cn.addWidget(QLabel(
            "Draw a structure directly on the MPR views. Contours are shared\n"
            "by all views and the 3D scene, and behave like any loaded ROI\n"
            "(PTV selection, collimator, DVH)."
        ))

        row = QHBoxLayout()
        self.contour_struct_combo = QComboBox()
        self.contour_struct_combo.addItem("(none)")
        self.contour_struct_combo.setToolTip("Structure that strokes are painted into.")
        self.contour_struct_combo.currentIndexChanged.connect(
            self._on_contour_struct_changed
        )
        row.addWidget(self.contour_struct_combo, 1)
        btn_new = QPushButton("New…")
        btn_new.setToolTip("Create a new, empty structure to contour.")
        btn_new.clicked.connect(self._on_contour_new_structure)
        row.addWidget(btn_new)
        cn.addLayout(row)

        self.contour_draw_btn = QPushButton("Draw Contour")
        self.contour_draw_btn.setObjectName("primaryButton")
        self.contour_draw_btn.setCheckable(True)
        self.contour_draw_btn.setToolTip(
            "Toggle ON, then drag in any MPR view to trace the structure on "
            "that slice. The loop closes automatically when you release."
        )
        self.contour_draw_btn.toggled.connect(self._on_contour_draw_toggled)
        cn.addWidget(self.contour_draw_btn)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Brush:"))
        self.contour_mode_combo = QComboBox()
        self.contour_mode_combo.addItems(["Add", "Erase"])
        mode_row.addWidget(self.contour_mode_combo, 1)
        cn.addLayout(mode_row)

        undo_row = QHBoxLayout()
        self._btn_contour_undo = QPushButton("Undo Stroke")
        self._btn_contour_undo.setEnabled(False)
        self._btn_contour_undo.clicked.connect(self._on_contour_undo)
        undo_row.addWidget(self._btn_contour_undo)
        btn_clear = QPushButton("Clear Slice")
        btn_clear.setToolTip("Erase this structure from the slice last drawn on.")
        btn_clear.clicked.connect(self._on_contour_clear_slice)
        undo_row.addWidget(btn_clear)
        cn.addLayout(undo_row)

        cn.addWidget(self._separator())

        cn.addWidget(QLabel("Interpolate between drawn slices"))
        interp_row = QHBoxLayout()
        interp_row.addWidget(QLabel("Plane:"))
        self.contour_interp_axis_combo = QComboBox()
        self.contour_interp_axis_combo.addItems(
            ["Auto (last drawn)", "Axial", "Coronal", "Sagittal"]
        )
        interp_row.addWidget(self.contour_interp_axis_combo, 1)
        cn.addLayout(interp_row)

        gap_row = QHBoxLayout()
        gap_row.addWidget(QLabel("Max gap:"))
        self.contour_gap_spin = NoScrollSpinBox()
        self.contour_gap_spin.setRange(1, 500)
        self.contour_gap_spin.setValue(30)
        self.contour_gap_spin.setSuffix(" slices")
        self.contour_gap_spin.setToolTip(
            "Wider gaps between two drawn slices are left alone, so a stray "
            "contour far from the rest can't generate a bogus volume."
        )
        gap_row.addWidget(self.contour_gap_spin)
        gap_row.addStretch()
        cn.addLayout(gap_row)

        self._btn_contour_interp = QPushButton("Interpolate Slices")
        self._btn_contour_interp.setToolTip(
            "Shape-based (signed-distance) interpolation: fills every slice "
            "between the ones you drew, morphing smoothly from one contour "
            "to the next."
        )
        self._btn_contour_interp.clicked.connect(self._on_contour_interpolate)
        cn.addWidget(self._btn_contour_interp)

        cn.addWidget(self._separator())

        exp_row = QHBoxLayout()
        self._btn_contour_export_nifti = QPushButton("Export NIfTI…")
        self._btn_contour_export_nifti.clicked.connect(
            self._on_contour_export_nifti
        )
        exp_row.addWidget(self._btn_contour_export_nifti)
        self._btn_contour_export_rt = QPushButton("Export RTSTRUCT…")
        self._btn_contour_export_rt.setToolTip(
            "Write the drawn structures to a new RTSTRUCT DICOM "
            "(requires the CT to have been loaded from a DICOM folder)."
        )
        self._btn_contour_export_rt.clicked.connect(self._on_contour_export_rtstruct)
        exp_row.addWidget(self._btn_contour_export_rt)
        cn.addLayout(exp_row)

        self.contour_status_lbl = QLabel("No structure being contoured.")
        self.contour_status_lbl.setWordWrap(True)
        self.contour_status_lbl.setObjectName("mutedLabel")
        cn.addWidget(self.contour_status_lbl)

        # ════ Non-essential tools (kept at the bottom, collapsed) ═══════════

        # ── Orientation / Flip ──────────────────────────────────────────────
        _, flip_layout = self._collapsible_section("Orientation · Flip", sb)
        flip_row = QHBoxLayout()
        for axis in ("X", "Y", "Z"):
            btn = QPushButton(f"Flip {axis}")
            btn.clicked.connect(lambda checked=False, a=axis: self._on_flip(a))
            flip_row.addWidget(btn)
        flip_layout.addLayout(flip_row)
        self.orient_label = QLabel("F=  G=  N=")
        self.orient_label.setFont(QFont("Menlo", 9))
        self.orient_label.setObjectName("mutedLabel")
        flip_layout.addWidget(self.orient_label)

        # ── Export ──────────────────────────────────────────────────────────
        _, ex = self._collapsible_section("Export", sb)
        btn_nifti = QPushButton("Save NIfTI (.nii.gz)")
        btn_nifti.clicked.connect(self._on_save_nifti)
        ex.addWidget(btn_nifti)
        btn_dicom = QPushButton("Save DICOM (for TOPAS/TPS)")
        btn_dicom.clicked.connect(self._on_save_dicom)
        ex.addWidget(btn_dicom)

        # ── Advanced · Trim Contours ────────────────────────────────────────
        _, tr = self._collapsible_section("Advanced · Trim Contours", sb)

        _trim_note = QLabel(
            "⚠ Only use if the CT's ImagePositionPatient was NOT corrected.\n"
            "Set to 0 and re-apply if you already ran fix_trimmed_ct_ipp.py."
        )
        _trim_note.setWordWrap(True)
        _trim_note.setStyleSheet("color: #f59e0b; font-size: 10px;")
        tr.addWidget(_trim_note)

        tr.addWidget(QLabel("Row offset  (absolute — re-apply changes it)"))
        self._trim_offset_spin = QSpinBox()
        self._trim_offset_spin.setRange(-2000, 2000)
        self._trim_offset_spin.setValue(0)
        self._trim_offset_spin.setToolTip(
            "Absolute shift in CT rows applied to all contour masks.\n"
            "Negative = shift toward anterior (use when CT had its anterior rows removed).\n"
            "Example: CT trimmed by removing rows 0–123 → enter –124.\n"
            "Set to 0 and re-apply to reset."
        )
        self._trim_offset_spin.setSuffix(" rows")
        tr.addWidget(self._trim_offset_spin)

        self._trim_applied_lbl = QLabel("No trim applied.")
        self._trim_applied_lbl.setObjectName("mutedLabel")
        tr.addWidget(self._trim_applied_lbl)

        btn_trim = QPushButton("Apply Trim Offset")
        btn_trim.setToolTip(
            "Shift ALL loaded structure masks by this row count (absolute from\n"
            "original loaded position). Apply with 0 to reset."
        )
        btn_trim.clicked.connect(self._on_trim_contours)
        tr.addWidget(btn_trim)

        btn_export_rs = QPushButton("Export Trimmed RTStruct (.dcm)…")
        btn_export_rs.setToolTip(
            "Save a new RTStruct DICOM with contour coordinates shifted to match\n"
            "the trimmed CT.  Requires the original RTStruct to have been loaded."
        )
        btn_export_rs.clicked.connect(self._on_export_rtstruct)
        tr.addWidget(btn_export_rs)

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

        # ---- VTK area: toolbar + _VtkArea (VTK widget + overlay slice bars) --
        outer_vtk = QWidget()
        outer_vtk_vbox = QVBoxLayout(outer_vtk)
        outer_vtk_vbox.setContentsMargins(0, 0, 0, 0)
        outer_vtk_vbox.setSpacing(0)

        # ── Common tools toolbar ────────────────────────────────────────────
        toolbar = QFrame()
        toolbar.setFrameShape(QFrame.StyledPanel)
        toolbar.setStyleSheet(
            "QFrame { background: #131a26; border: none;"
            " border-bottom: 1px solid #263143; }"
            "QPushButton { padding: 2px 8px; font-size: 12px; min-height: 22px; }"
        )
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(4, 2, 4, 2)
        tb_layout.setSpacing(4)
        _preset_label = QLabel("Preset:")
        _preset_label.setStyleSheet(
            "color: #8b98ad; font-size: 11px; background: transparent; border: none;"
        )
        tb_layout.addWidget(_preset_label)
        for preset_name in ("Soft Tissue", "Lung", "Bone", "Brain"):
            btn_p = QPushButton(preset_name)
            btn_p.setStyleSheet("QPushButton { padding: 2px 6px; font-size: 11px; }")
            btn_p.clicked.connect(
                lambda checked=False, n=preset_name: self._apply_preset(
                    *WINDOWING_PRESETS[n]
                )
            )
            tb_layout.addWidget(btn_p)
        _vsep = QFrame()
        _vsep.setFrameShape(QFrame.VLine)
        _vsep.setFrameShadow(QFrame.Sunken)
        _vsep.setStyleSheet("color: #555;")
        tb_layout.addWidget(_vsep)
        btn_zoom_in = QPushButton("🔍+")
        btn_zoom_in.setFixedWidth(40)
        btn_zoom_in.setToolTip("Zoom in all MPR views (or Shift+scroll / Shift+two-finger drag)")
        btn_zoom_in.clicked.connect(self._on_zoom_in)
        tb_layout.addWidget(btn_zoom_in)
        btn_zoom_out = QPushButton("🔍−")
        btn_zoom_out.setFixedWidth(40)
        btn_zoom_out.setToolTip("Zoom out all MPR views")
        btn_zoom_out.clicked.connect(self._on_zoom_out)
        tb_layout.addWidget(btn_zoom_out)
        btn_reset_cam = QPushButton("⊡ Fit")
        btn_reset_cam.setToolTip("Reset camera / fit all views")
        btn_reset_cam.clicked.connect(self._on_reset_camera_all)
        tb_layout.addWidget(btn_reset_cam)
        tb_layout.addStretch()
        outer_vtk_vbox.addWidget(toolbar)

        # ── _VtkArea: VTK widget fills it; slice bars float on top ──────────
        self._vtk_area = _VtkArea(self._reposition_overlay_bars)
        outer_vtk_vbox.addWidget(self._vtk_area, 1)

        # Build slice bar overlay widgets (children of _vtk_area, no layout —
        # positioned via absolute setGeometry in _reposition_overlay_bars).
        def _make_slice_bar(view_name, color_hex):
            bar = QWidget(self._vtk_area)
            bar.setStyleSheet(
                "background: rgba(15,20,29,230); border-bottom: 1px solid #263143;"
            )
            bar.setAttribute(Qt.WA_TranslucentBackground, False)
            bl = QHBoxLayout(bar)
            bl.setContentsMargins(6, 1, 4, 1)
            bl.setSpacing(4)
            lbl = QLabel(view_name)
            lbl.setStyleSheet(
                f"color: {color_hex}; font-size: 11px; font-weight: bold;"
                " background: transparent; border: none;"
            )
            lbl.setFixedWidth(52)
            bl.addWidget(lbl)
            sl = self._make_slider(0, 0, 0)
            sl.setEnabled(False)
            sl.setFixedHeight(16)
            sl.setStyleSheet("background: transparent; border: none;")
            bl.addWidget(sl, 1)
            sp = QSpinBox()
            sp.setRange(1, 1)
            sp.setValue(1)
            sp.setEnabled(False)
            sp.setToolTip("Current slice (1-indexed). Edit to jump directly.")
            sp.setFixedWidth(52)
            sp.setStyleSheet(
                "background: #131a26; color: #dfe6f1; border: 1px solid #2e3b52;"
                " border-radius: 4px; font-size: 11px;"
            )
            bl.addWidget(sp)
            bar.setFixedHeight(_BAR_H)
            bar.hide()   # shown once CT is loaded
            return bar, sl, sp

        ax_bar, ax_sl, ax_sp = _make_slice_bar("Axial",    "#5588ff")
        co_bar, co_sl, co_sp = _make_slice_bar("Coronal",  "#55cc55")
        sa_bar, sa_sl, sa_sp = _make_slice_bar("Sagittal", "#ff5555")
        self._slice_bar_widgets = {"Axial": ax_bar, "Coronal": co_bar, "Sagittal": sa_bar}

        # Store overlay slice controls
        self._ovl_sliders   = {"Axial": ax_sl, "Coronal": co_sl, "Sagittal": sa_sl}
        self._ovl_spinboxes = {"Axial": ax_sp, "Coronal": co_sp, "Sagittal": sa_sp}

        ax_sl.valueChanged.connect(lambda v: self._on_ovl_slice_slider("Axial",    v))
        co_sl.valueChanged.connect(lambda v: self._on_ovl_slice_slider("Coronal",  v))
        sa_sl.valueChanged.connect(lambda v: self._on_ovl_slice_slider("Sagittal", v))
        ax_sp.valueChanged.connect(lambda v: self._on_ovl_slice_spinbox("Axial",    v))
        co_sp.valueChanged.connect(lambda v: self._on_ovl_slice_spinbox("Coronal",  v))
        sa_sp.valueChanged.connect(lambda v: self._on_ovl_slice_spinbox("Sagittal", v))

        # ── VTK widget fills _vtk_area (positioned in _reposition_overlay_bars)
        self.vtk_widget = QVTKRenderWindowInteractor(self._vtk_area)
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
            ("MouseMoveEvent", self._on_mouse_move),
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

        # VTK widget is a child of _vtk_area; positioned by _reposition_overlay_bars.
        # (do not add it to a layout — it will be setGeometry'd instead)

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(220)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # ── Splitter lets the user drag to give more space to the sidebar.
        # The width is shared with every other tab (see panels/base.py).
        self._main_splitter = self._make_sidebar_splitter(outer_vtk, scroll)
        main_layout.addWidget(self._main_splitter)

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

        self.ct_path = path        # remembered for study save (DICOM or NIfTI)
        if os.path.isdir(path):
            self.dicom_series_path = path
            self.image, self.F, self.G, self.N = utils.read_dicom_to_vtk(path)
            self.reader = None
        elif path.endswith((".nii", ".nii.gz")):
            # NIfTI CT — no DICOM folder backing it (clear any stale one).
            self.dicom_series_path = None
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

        # Show the per-panel slice bar overlays now that CT is loaded
        for bar in self._slice_bar_widgets.values():
            bar.show()
            bar.raise_()

        self.app.recents.add("ct", path)
        self.app.home_panel.refresh_status()
        self._reposition_overlay_bars()   # ensure viewports + bars are correct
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
        self._reposition_overlay_bars()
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

        coord_actor = self._text("", 0.02, 0.96, size=12, color=(0.8, 1.0, 0.8),
                                  v_align="top")
        renderer.AddActor2D(coord_actor)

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
            "coord_actor": coord_actor,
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
            # Sync overlay slice bars
            if hasattr(self, "_ovl_sliders"):
                ovl_sl = self._ovl_sliders.get(view_name)
                ovl_sp = self._ovl_spinboxes.get(view_name)
                if ovl_sl is not None:
                    ovl_sl.blockSignals(True)
                    ovl_sl.setRange(0, total - 1)
                    ovl_sl.setValue(max(0, current - 1))
                    ovl_sl.setEnabled(True)
                    ovl_sl.blockSignals(False)
                if ovl_sp is not None:
                    ovl_sp.blockSignals(True)
                    ovl_sp.setRange(1, total)
                    ovl_sp.setValue(current)
                    ovl_sp.setEnabled(True)
                    ovl_sp.blockSignals(False)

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
            if (getattr(self, "contour_draw_btn", None) is not None
                    and self.contour_draw_btn.isChecked()
                    and self._drag_renderer is not None
                    and self._drag_renderer is not self.ren_3d):
                if self._contour_begin_stroke(x, y, self._drag_renderer):
                    self._abort_event(event)
                    return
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
        if "Left" in event and self._contour_stroke is not None:
            self._contour_finish_stroke()
            self._drag_left = False
            self._drag_renderer = None
            self._abort_event(event)
            return
        if self._drag_renderer is self.ren_3d:
            self._abort_event(event)
        if "Left" in event:
            self._drag_left = False
        elif "Right" in event:
            self._drag_right = False
        if not self._drag_left and not self._drag_right:
            self._drag_renderer = None

    def _on_mouse_move(self, obj, event):
        x, y = self.iren.GetEventPosition()
        ren = self.iren.FindPokedRenderer(x, y)

        # Contour drawing takes precedence over pan / camera handling.
        if self._contour_stroke is not None:
            if self._drag_left:
                self._contour_extend_stroke(x, y)
                self._abort_event(event)
                return
            # Button released outside the window — commit what we have.
            self._contour_finish_stroke()

        # Update coordinate display for MPR views
        if self.image and self.views:
            mpr_map = {
                self.ren_axial: "Axial",
                self.ren_coronal: "Coronal",
                self.ren_sagittal: "Sagittal",
            }
            view_name = mpr_map.get(ren)
            if view_name and view_name in self.views:
                self._update_coord_display(view_name, x, y, ren)

        # 3D camera drag
        if ren is self.ren_3d:
            if not self._drag_left and not self._drag_right:
                return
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
            return
        self._last_xy = (x, y)

    def _update_coord_display(self, view_name, x_px, y_px, renderer):
        """Convert pixel coords to LPS world coords and update the view's coord actor."""
        d = self.views.get(view_name)
        if d is None:
            return
        coord_actor = d.get("coord_actor")
        if coord_actor is None:
            return

        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x_px, y_px, 0, renderer)
        out_pt = picker.GetPickPosition()

        # Transform from reslice output frame → world LPS
        axes = d["reslice"].GetResliceAxes()
        if axes is not None:
            in_h = [out_pt[0], out_pt[1], out_pt[2], 1.0]
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint(in_h, lps_h)
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            axis = d.get("axis", 2)
            lps = [lps_h[0], lps_h[1], lps_h[2]]
            lps[axis] = plane_origin[axis]
        else:
            lps = list(out_pt)

        # Also look up HU value at that position
        hu_str = ""
        if self.image:
            sp = self.image.GetSpacing()
            ori = self.image.GetOrigin()
            dims = self.image.GetDimensions()
            ix = int(round((lps[0] - ori[0]) / sp[0])) if sp[0] else 0
            iy = int(round((lps[1] - ori[1]) / sp[1])) if sp[1] else 0
            iz = int(round((lps[2] - ori[2]) / sp[2])) if sp[2] else 0
            if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
                hu = self.image.GetScalarComponentAsDouble(ix, iy, iz, 0)
                hu_str = f"  HU:{hu:.0f}"

        coord_actor.SetInput(
            f"L:{lps[0]:.1f}  P:{lps[1]:.1f}  S:{lps[2]:.1f} mm{hu_str}"
        )
        self.render_window.Render()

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
        shift_held = bool(self.iren.GetShiftKey())

        if ren is self.ren_3d:
            # 3D view: always zoom
            self.ren_3d.GetActiveCamera().Dolly(dolly_factor)
            self.ren_3d.ResetCameraClippingRange()
            self.render_window.Render()
        elif shift_held:
            # Shift + scroll / two-finger drag on Mac → zoom the MPR view
            ren.GetActiveCamera().Zoom(dolly_factor)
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
        self._sync_ovl_slice(view, idx)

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
        elif key == "Escape" and (
            self._contour_stroke is not None
            or (getattr(self, "contour_draw_btn", None) is not None
                and self.contour_draw_btn.isChecked())
        ):
            # Esc leaves drawing mode rather than quitting the app.
            self._contour_cancel_stroke()
            self.contour_draw_btn.setChecked(False)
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
        # Also initialize overlay slice bars
        if hasattr(self, "_ovl_sliders"):
            for view_name, ovl_sl in self._ovl_sliders.items():
                dim = {"Axial": dims[2], "Coronal": dims[1], "Sagittal": dims[0]}[view_name]
                ovl_sl.blockSignals(True)
                ovl_sl.setRange(0, dim - 1)
                ovl_sl.setValue(dim // 2)
                ovl_sl.setEnabled(True)
                ovl_sl.blockSignals(False)
            for view_name, ovl_sp in self._ovl_spinboxes.items():
                dim = {"Axial": dims[2], "Coronal": dims[1], "Sagittal": dims[0]}[view_name]
                ovl_sp.blockSignals(True)
                ovl_sp.setRange(1, dim)
                ovl_sp.setValue(dim // 2 + 1)
                ovl_sp.setEnabled(True)
                ovl_sp.blockSignals(False)

    def _sync_ovl_slice(self, view_name, index):
        """Keep overlay slider and spinbox in sync (0-indexed index)."""
        if not hasattr(self, "_ovl_sliders"):
            return
        sl = self._ovl_sliders.get(view_name)
        sp = self._ovl_spinboxes.get(view_name)
        if sl is not None:
            sl.blockSignals(True)
            sl.setValue(index)
            sl.blockSignals(False)
        if sp is not None:
            sp.blockSignals(True)
            sp.setValue(index + 1)
            sp.blockSignals(False)

    def _on_ovl_slice_slider(self, view_name, index):
        """Overlay slider changed → sync spinbox and call main handler."""
        sp = self._ovl_spinboxes.get(view_name)
        if sp is not None:
            sp.blockSignals(True)
            sp.setValue(index + 1)
            sp.blockSignals(False)
        self._on_slice_slider(view_name, index)

    def _on_ovl_slice_spinbox(self, view_name, value):
        """Overlay spinbox changed → sync slider and call main handler."""
        index = value - 1
        sl = self._ovl_sliders.get(view_name)
        if sl is not None:
            sl.blockSignals(True)
            sl.setValue(index)
            sl.blockSignals(False)
        self._on_slice_slider(view_name, index)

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
        # Hand-drawn contours belong to the CT that was loaded — drop them too.
        self._contour_cancel_stroke()
        self.contour_volumes.clear()
        self.contour_axis_hint.clear()
        self._contour_undo.clear()
        self._contour_active = None
        self._contour_last_slice = None
        self._refresh_contour_combo()
        self._refresh_contour_status()
        if hasattr(self, "_btn_contour_undo"):
            self._btn_contour_undo.setEnabled(False)
        if hasattr(self, "contour_draw_btn") and self.contour_draw_btn.isChecked():
            self.contour_draw_btn.setChecked(False)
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
        if self.dose_volume_actor is not None:
            self.ren_3d.RemoveVolume(self.dose_volume_actor)
            self.dose_volume_actor = None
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
        self.ptv_name = None
        self._refresh_ptv_combo()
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

    def _on_load_rtstruct_path(self, path, rt_utils=None):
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
        series_data = rtstruct.series_data
        skipped = []
        try:
            for i, name in enumerate(names):
                try:
                    mask = rtstruct.get_roi_mask_by_name(name)
                except Exception:
                    skipped.append(name)
                    continue
                if not mask.any():
                    continue
                color = roi_colors.get(name) or self._auto_color(i, len(names))
                mask_vtk = self._build_mask_vtk_image_from_rtutils(mask, series_data)
                if mask_vtk is None:
                    skipped.append(name)
                    continue
                actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
                self.ren_3d.AddActor(actor_3d)
                overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
                new_structures[name] = {
                    "color": color, "vtk_mask": mask_vtk,
                    "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                    "roi_number": name_to_roi.get(name),
                    "_orig_mask_origin": list(mask_vtk.GetOrigin()),
                }
        finally:
            for series_slice, rows, columns in series_dimensions:
                series_slice.Rows = rows
                series_slice.Columns = columns

        if not new_structures:
            QMessageBox.information(self, "RTStruct", "No non-empty structures found.")
            return

        self._add_structures_to_list(new_structures)
        self.rtstruct_path = path
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        note = f" (skipped {', '.join(skipped)})" if skipped else ""
        self.app.statusBar().showMessage(
            f"Loaded {len(new_structures)} structures{note} from {path}"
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
            item = QListWidgetItem("● " + name)
            item.setData(Qt.UserRole, name)  # store plain name
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            r, g, b = (int(c * 255) for c in s["color"])
            item.setForeground(QColor(r, g, b))
            item.setToolTip("Click to toggle visibility")
            self.struct_list.addItem(item)
        self.struct_list.blockSignals(False)
        # PTV combo must be refreshed before the CC tab syncs — the CC tab
        # keys its aperture extraction off the selected PTV.
        self._refresh_ptv_combo()
        # Push the new structures to the CC tab so the user doesn't have to
        # click "Use CT structures" / "Extract BEV" — they appear ready to go.
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        # Keep the isodose "Clip to body" dropdown in sync with the loaded
        # structure list.
        self._refresh_isodose_body_combo()
        self._refresh_ref_structure_combo()
        # Contours are the DVH's other input — refresh it (and tab readiness)
        # so contours-after-dose works the same as dose-after-contours.
        self._sync_dvh_panel()

    def _build_mask_vtk_image_from_rtutils(self, mask, series_data):
        """Canonicalize an rt-utils mask onto the CT grid, or None if it does
        not land on that grid -- a misplaced ROI still looks plausible."""
        vol = utils.rtutils_mask_to_canonical(mask, series_data)
        dims = self.image.GetDimensions()
        if vol.shape != (dims[2], dims[1], dims[0]):
            return None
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
        name = item.data(Qt.UserRole)
        if name is None:
            # Fallback for items added without UserRole (shouldn't happen)
            name = item.text().lstrip("● ◌ ").strip()
        if name not in self.structures:
            return
        s = self.structures[name]
        visible = not s.get("visible", True)
        s["visible"] = visible
        item.setText(("● " if visible else "◌ ") + name)
        if s.get("actor_3d"):
            s["actor_3d"].SetVisibility(visible)
        fill_on = visible and self.struct_fill_cb.isChecked()
        for ov in s.get("overlays", {}).values():
            ov["actor"].SetVisibility(fill_on)
            if ov.get("contour_actor"):
                ov["contour_actor"].SetVisibility(visible)
        self.render_window.Render()

    def _on_struct_item_changed(self, item):
        # No-op: visibility is handled entirely in _on_struct_item_clicked now.
        pass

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
                "_orig_mask_origin": list(mask_vtk.GetOrigin()),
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
            # Best-effort re-anchor: never let it abort the dose load (the
            # Monte-Carlo auto-load path goes through here too).
            try:
                self._update_ref_point_dose()
            except Exception as exc:
                print(f"Ref-point re-anchor skipped: {exc}", file=sys.stderr)
                self.ref_point_anchor_value = None
                self.ref_dose_scale_factor = 1.0
        self._setup_dose_overlays()
        # Default to colour wash on dose load — user can switch to isodose
        # via the "Dose display" combo.
        self.dose_display_combo.blockSignals(True)
        self._rtdose_path = path
        self.dose_display_combo.setCurrentIndex(1)
        self.dose_display_combo.blockSignals(False)
        self._on_dose_display_changed(1)
        # Dose cloud in the 3D viewport — built here so it appears as soon as
        # a dose distribution exists.
        self._update_dose_3d()
        self.render_window.Render()
        self.app.home_panel.refresh_status()

        # Push the new dose straight through to the DVH tab so plan review is
        # ready without a visit + manual Refresh, and so the DVH tab turns
        # green as soon as the dose lands.
        n_dvhs = self._sync_dvh_panel(force=True)
        if n_dvhs:
            dvh_msg = f"  •  {n_dvhs} DVH(s) ready"
        elif not self.structures:
            dvh_msg = "  •  load contours for DVHs"
        else:
            dvh_msg = ""

        self.app.statusBar().showMessage(
            f"RTDose loaded: max {self._max_dose:.3f} Gy{dvh_msg} — {path}"
        )

    def _sync_dvh_panel(self, force=False):
        """Recompute the DVH tab from the current dose + structures and
        re-run tab readiness. Returns the number of DVHs computed.

        Called whenever either DVH input changes (dose load — including the
        Monte-Carlo auto-load — and contour load), so the DVH tab never needs
        a visit or a manual Refresh to catch up. The recompute is skipped
        unless a dose grid exists, since it is the expensive half.
        """
        count = 0
        dvh = getattr(self.app, "dvh_panel", None)
        has_dose = getattr(self, "_dose_raw", None) is not None
        if dvh is not None and hasattr(dvh, "load_from_ct") and (has_dose or force):
            try:
                dvh.load_from_ct()
                count = len(getattr(dvh, "_dvhs", {}) or {})
            except Exception as exc:   # never let DVH math block dose display
                print(f"DVH auto-refresh failed: {exc}", file=sys.stderr)
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        return count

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
        self._update_dose_3d()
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

    # ── 3D dose cloud (bottom-right viewport) ─────────────────────────────

    def _dose_3d_reference_max(self):
        """Upper end of the 3D dose colour/opacity ramp.

        Mirrors ``_make_dose_lut``: once normalized, the ramp is pinned to the
        prescription so the 3D view means the same thing as the MPR wash.
        """
        if self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso"):
            return max(self._max_dose, 1e-6)
        if self._is_dose_normalized():
            return max(self.prescription_dose * 1.2, 1e-6)
        return max(self._max_dose, 1e-6)

    def _update_dose_3d(self):
        """Create / refresh the volume-rendered dose in the 3D viewport.

        Called on dose load, dose-scale change, display-mode change and after
        normalization, so the bottom-right view always shows the same dose the
        MPR views do. No-op (and hides any existing actor) without a dose.
        """
        if not hasattr(self, "ren_3d") or not hasattr(self, "dose_3d_cb"):
            return
        if self.dose_image is None:
            if self.dose_volume_actor is not None:
                self.dose_volume_actor.SetVisibility(False)
            return

        ref_max = self._dose_3d_reference_max()
        floor_frac = self.dose_3d_floor_slider.value() / 100.0
        peak_alpha = self.dose_3d_opacity_slider.value() / 100.0
        floor = ref_max * floor_frac

        # Opacity: fully transparent below the threshold, then a smooth ramp
        # up to peak_alpha at the reference maximum.
        opacity = self._dose_3d_opacity_tf or vtk.vtkPiecewiseFunction()
        opacity.RemoveAllPoints()
        opacity.AddPoint(0.0, 0.0)
        opacity.AddPoint(max(floor - 1e-6, 0.0), 0.0)
        opacity.AddPoint(floor, peak_alpha * 0.12)
        opacity.AddPoint(floor + (ref_max - floor) * 0.35, peak_alpha * 0.35)
        opacity.AddPoint(floor + (ref_max - floor) * 0.70, peak_alpha * 0.70)
        opacity.AddPoint(ref_max, peak_alpha)
        opacity.AddPoint(ref_max * 4.0, peak_alpha)   # clamp hot spots

        # Colour: the same blue → cyan → green → yellow → red dose ramp used
        # by the 2D wash LUT.
        color = self._dose_3d_color_tf or vtk.vtkColorTransferFunction()
        color.RemoveAllPoints()
        stops = [
            (0.00, (0.00, 0.00, 0.55)),
            (0.25, (0.00, 0.40, 1.00)),
            (0.45, (0.00, 0.90, 0.90)),
            (0.65, (0.30, 1.00, 0.30)),
            (0.85, (1.00, 1.00, 0.00)),
            (1.00, (1.00, 0.10, 0.00)),
        ]
        for frac, (r, g, b) in stops:
            color.AddRGBPoint(ref_max * frac, r, g, b)
        color.AddRGBPoint(ref_max * 4.0, 1.00, 0.10, 0.00)

        self._dose_3d_opacity_tf = opacity
        self._dose_3d_color_tf = color

        if self.dose_volume_actor is None:
            prop = vtk.vtkVolumeProperty()
            prop.SetScalarOpacity(opacity)
            prop.SetColor(color)
            # No shading / gradient opacity: dose is a smooth field, so an
            # emissive cloud reads better than a lit surface.
            prop.ShadeOff()
            prop.SetInterpolationTypeToLinear()

            mapper = vtk.vtkSmartVolumeMapper()
            mapper.SetInputData(self.dose_image)
            mapper.SetBlendModeToComposite()

            self.dose_volume_actor = vtk.vtkVolume()
            self.dose_volume_actor.SetMapper(mapper)
            self.dose_volume_actor.SetProperty(prop)
            self.dose_volume_actor.PickableOff()
            # Added after the CT volume so the dose composites on top of it.
            self.ren_3d.AddVolume(self.dose_volume_actor)
        else:
            mapper = self.dose_volume_actor.GetMapper()
            if mapper.GetInput() is not self.dose_image:
                mapper.SetInputData(self.dose_image)
            self.dose_volume_actor.GetProperty().SetScalarOpacity(opacity)
            self.dose_volume_actor.GetProperty().SetColor(color)

        self.dose_volume_actor.SetVisibility(self.dose_3d_cb.isChecked())
        self.dose_volume_actor.Modified()

    def _on_dose_3d_toggled(self, checked):
        if self.dose_volume_actor is None:
            self._update_dose_3d()
        elif self.dose_image is not None:
            self.dose_volume_actor.SetVisibility(checked)
        if hasattr(self, "render_window"):
            self.render_window.Render()

    def _on_dose_3d_opacity_changed(self, _value):
        self._update_dose_3d()
        if hasattr(self, "render_window"):
            self.render_window.Render()

    def _on_dose_3d_floor_changed(self, _value):
        self._update_dose_3d()
        if hasattr(self, "render_window"):
            self.render_window.Render()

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
        # Dose ↔ dose-rate changes the scalar units, so re-range the 3D cloud.
        self._update_dose_3d()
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

    # ------------------------------------------------------------------
    # Overlay slice-bar positioning + VTK viewport inset
    # ------------------------------------------------------------------

    def _reposition_overlay_bars(self):
        """Called every time _vtk_area resizes.

        1. Stretch vtk_widget to fill the entire _vtk_area.
        2. Compute inset VTK viewport normalized coords so the top _BAR_H
           pixels of each MPR quadrant are never drawn over by OpenGL.
        3. Position the floating slice-bar QWidgets into that reserved strip.
        """
        if not hasattr(self, "_vtk_area") or not hasattr(self, "vtk_widget"):
            return
        W = self._vtk_area.width()
        H = self._vtk_area.height()
        if W <= 0 or H <= 0:
            return

        # VTK widget fills the whole container
        self.vtk_widget.setGeometry(0, 0, W, H)

        # Fraction of the FULL height that _BAR_H pixels occupies
        # (VTK y=0 is bottom; Qt y=0 is top)
        frac_top    = _BAR_H / H   # height of bar relative to full widget
        frac_half_h = 0.5          # horizontal midpoint

        # Inset viewports: each quadrant loses _BAR_H px from its top.
        # VTK normalized: (xmin, ymin, xmax, ymax) with y=0 at BOTTOM.
        # Qt quadrant tops are at VTK y=1.0 (top-row) and y=0.5 (bottom-row).
        if hasattr(self, "ren_axial"):
            self.ren_axial   .SetViewport(0.0, frac_half_h, 0.5, 1.0 - frac_top)
            self.ren_coronal .SetViewport(0.5, frac_half_h, 1.0, 1.0 - frac_top)
            self.ren_sagittal.SetViewport(0.0, 0.0,         0.5, frac_half_h - frac_top)
            self.ren_3d      .SetViewport(0.5, 0.0,         1.0, frac_half_h - frac_top)

        # Pixel positions of bar widgets (Qt coords: y=0 at top)
        half_W = W // 2
        half_H = H // 2
        bar_positions = {
            "Axial":    (0,      0,      half_W,      _BAR_H),
            "Coronal":  (half_W, 0,      W - half_W,  _BAR_H),
            "Sagittal": (0,      half_H, half_W,      _BAR_H),
        }
        for name, (x, y, w, h) in bar_positions.items():
            bar = self._slice_bar_widgets.get(name)
            if bar is not None:
                bar.setGeometry(x, y, w, h)
                bar.raise_()   # keep above VTK widget in Qt stacking order

        if hasattr(self, "render_window"):
            self.render_window.Render()

    # ------------------------------------------------------------------
    # Toolbar actions (zoom, fit)
    # ------------------------------------------------------------------

    def _on_zoom_in(self):
        if not self.views:
            return
        for d in self.views.values():
            d["renderer"].GetActiveCamera().Zoom(1.2)
        self.render_window.Render()

    def _on_zoom_out(self):
        if not self.views:
            return
        for d in self.views.values():
            d["renderer"].GetActiveCamera().Zoom(1.0 / 1.2)
        self.render_window.Render()

    def _on_reset_camera_all(self):
        if not self.views:
            return
        for d in self.views.values():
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
        self.ren_3d.ResetCamera()
        self.ren_3d.ResetCameraClippingRange()
        self.render_window.Render()

    # ------------------------------------------------------------------
    # Contour trim
    # ------------------------------------------------------------------

    def _on_trim_contours(self):
        """Apply an ABSOLUTE row-offset to all structure masks.

        Each call resets the mask to its original loaded origin and then
        applies the specified number of rows.  Setting the spinbox to 0
        and clicking Apply is a full reset.

        When the CT's ImagePositionPatient has NOT been fixed after trimming
        the CT DICOM, use a negative offset equal to the number of rows that
        were removed from the front (e.g. –124 if rows 0–123 were removed).

        If fix_trimmed_ct_ipp.py was already run, set the offset to 0.
        """
        if not self.structures:
            QMessageBox.warning(self, "No structures", "Load contours first.")
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return

        n_slices = self._trim_offset_spin.value()
        spacing  = self.image.GetSpacing()
        shift_y  = n_slices * spacing[1]   # absolute mm shift from original origin

        opacity = self.struct_opacity_slider.value() / 100.0
        for name, s in self.structures.items():
            mask_vtk = s.get("vtk_mask")
            if mask_vtk is None:
                continue

            # Restore original origin then apply absolute offset
            orig = s.get("_orig_mask_origin")
            if orig is None:
                orig = list(mask_vtk.GetOrigin())
                s["_orig_mask_origin"] = orig
            new_origin = [orig[0], orig[1] + shift_y, orig[2]]
            mask_vtk.SetOrigin(*new_origin)
            mask_vtk.Modified()

            # Rebuild 3D actor
            if s.get("actor_3d"):
                for ren in (self.ren_axial, self.ren_coronal,
                            self.ren_sagittal, self.ren_3d):
                    ren.RemoveActor(s["actor_3d"])
            actor_3d = self._make_mask_3d_actor(mask_vtk, s["color"], opacity)
            actor_3d.SetVisibility(s.get("visible", True))
            self.ren_3d.AddActor(actor_3d)
            s["actor_3d"] = actor_3d

            # Rebuild 2D overlays
            for ov in s.get("overlays", {}).values():
                for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal):
                    ren.RemoveActor(ov["actor"])
                    if ov.get("contour_actor"):
                        ren.RemoveActor(ov["contour_actor"])
            s["overlays"] = self._make_mask_2d_overlays(mask_vtk, s["color"], opacity)
            visible = s.get("visible", True)
            fill_on = visible and self.struct_fill_cb.isChecked()
            for ov in s["overlays"].values():
                ov["actor"].SetVisibility(fill_on)
                if ov.get("contour_actor"):
                    ov["contour_actor"].SetVisibility(visible)

        self.render_window.Render()
        msg = (f"Trim reset (0 offset)" if n_slices == 0
               else f"Trim applied: {n_slices} rows ({shift_y:.2f} mm along Y)")
        if hasattr(self, "_trim_applied_lbl"):
            self._trim_applied_lbl.setText(msg)
        self.app.statusBar().showMessage(msg)

    def _on_export_rtstruct(self):
        """Write a new RTStruct DICOM with contour Y-coords shifted to match
        the trimmed (and possibly wrong-IPP) CT, based on the current trim offset.

        For each ROI's ContourData the Y component of every (x,y,z) triplet is
        shifted by  n_rows × CT_spacing_Y  (same shift that was applied to the
        VTK mask origins).  Set the trim spinbox to 0 before exporting if the
        CT IPP has already been corrected by fix_trimmed_ct_ipp.py.
        """
        if not self._rtstruct_ds:
            QMessageBox.warning(
                self, "No RTStruct",
                "Load a DICOM RTStruct (.dcm) file first.\n"
                "NIfTI segmentations cannot be exported as RTStruct."
            )
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Trimmed RTStruct", "RTStruct_trimmed.dcm",
            "DICOM (*.dcm)"
        )
        if not out_path:
            return

        import copy
        n_slices = self._trim_offset_spin.value()
        spacing  = self.image.GetSpacing()
        shift_y  = n_slices * spacing[1]   # mm shift in LPS Y direction

        ds = copy.deepcopy(self._rtstruct_ds)
        n_pts_moved = 0
        for roi_contour in getattr(ds, "ROIContourSequence", []):
            for item in getattr(roi_contour, "ContourSequence", []):
                raw = [float(v) for v in item.ContourData]
                # ContourData layout: [x0,y0,z0, x1,y1,z1, ...]
                # Shift Y (index 1, 4, 7, …) by shift_y
                for i in range(1, len(raw), 3):
                    raw[i] += shift_y
                item.ContourData = [f"{v:.4f}" for v in raw]
                n_pts_moved += len(raw) // 3

        try:
            ds.save_as(out_path)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        self.app.statusBar().showMessage(
            f"RTStruct exported: {n_pts_moved} points shifted by "
            f"{shift_y:.2f} mm → {out_path}"
        )
        QMessageBox.information(
            self, "Export complete",
            f"Saved to:\n{out_path}\n\n"
            f"{n_pts_moved} contour points shifted by {shift_y:.2f} mm (Y axis).\n\n"
            f"Offset applied: {n_slices} rows × {spacing[1]:.4f} mm/row."
        )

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
    # Interactive contouring (sidebar section 6)
    # ------------------------------------------------------------------
    #
    # Hand-drawn structures are ordinary entries in ``self.structures`` — the
    # same dict RTSTRUCT / NIfTI segmentations land in — so they flow straight
    # through to the PTV picker, the collimator, isodose clipping and the DVH
    # tab. What makes them *editable* is the parallel uint8 volume kept in
    # ``self.contour_volumes[name]``; strokes are painted there and pushed
    # into the structure's vtkImageData scalars in place, which makes every
    # MPR overlay and the 3D isosurface update together.

    def _contour_view_axes(self, view_name):
        """(slice voxel axis, column voxel axis, row voxel axis) for a view."""
        axis = self.views[view_name].get("axis", 2)
        col_axis, row_axis = contouring.PLANE_AXES[axis]
        return axis, col_axis, row_axis

    def _contour_pick_voxel(self, x_pixel, y_pixel, view_name, renderer):
        """Click pixel → continuous voxel coordinates (fx, fy, fz) on the CT grid.

        Same transform chain as `_capture_ref_point`: the pick lands in the
        reslicer's *output* frame, so it has to go back through the reslice
        axes matrix and be snapped onto the current slice plane.
        """
        d = self.views[view_name]
        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x_pixel, y_pixel, 0, renderer)
        out_pt = picker.GetPickPosition()

        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            world = list(out_pt)
        else:
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint([out_pt[0], out_pt[1], out_pt[2], 1.0], lps_h)
            world = [lps_h[0], lps_h[1], lps_h[2]]
        axis = d.get("axis", 2)
        world[axis] = d["reslice"].GetResliceAxesOrigin()[axis]

        origin = self.image.GetOrigin()
        spacing = self.image.GetSpacing()
        return tuple(
            (world[i] - origin[i]) / spacing[i] if spacing[i] else 0.0
            for i in range(3)
        )

    # ── Stroke lifecycle ────────────────────────────────────────────────

    def _contour_begin_stroke(self, x, y, renderer):
        if not self.image:
            return False
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.app.statusBar().showMessage(
                "Create a structure first (Contouring → New…)"
            )
            return False
        view_name = next(
            (n for n, d in self.views.items() if d.get("renderer") is renderer),
            None,
        )
        if view_name is None:
            return False

        voxel = self._contour_pick_voxel(x, y, view_name, renderer)
        axis, col_axis, row_axis = self._contour_view_axes(view_name)

        # Live preview polyline lives in the view's reslice-output frame,
        # which is the coordinate system its actors already use.
        points = vtk.vtkPoints()
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(vtk.vtkCellArray())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        color = self.structures[name]["color"]
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetLineWidth(2.5)
        actor.GetProperty().SetRenderLinesAsTubes(True)
        actor.PickableOff()
        # Nudge toward the camera so the trace isn't z-fighting the slice image
        # (MPR actors sit at z = 0 in the reslice output frame).
        actor.SetPosition(0.0, 0.0, 0.5)
        renderer.AddActor(actor)

        self._contour_stroke = {
            "name": name,
            "view": view_name,
            "renderer": renderer,
            "axis": axis,
            "col_axis": col_axis,
            "row_axis": row_axis,
            "slice": int(round(voxel[axis])),
            "points": [(voxel[col_axis], voxel[row_axis])],
            "screen": [self._contour_output_point(x, y, renderer)],
            "actor": actor,
            "poly": poly,
            "vtk_points": points,
        }
        self._contour_update_preview()
        return True

    def _contour_output_point(self, x_pixel, y_pixel, renderer):
        """Click pixel → reslice-output frame, flattened onto the slice plane."""
        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x_pixel, y_pixel, 0, renderer)
        p = picker.GetPickPosition()
        return (p[0], p[1], 0.0)

    def _contour_extend_stroke(self, x, y):
        st = self._contour_stroke
        if st is None:
            return
        voxel = self._contour_pick_voxel(x, y, st["view"], st["renderer"])
        pt = (voxel[st["col_axis"]], voxel[st["row_axis"]])
        last = st["points"][-1]
        if abs(pt[0] - last[0]) < 0.25 and abs(pt[1] - last[1]) < 0.25:
            return                      # ignore sub-voxel jitter
        st["points"].append(pt)
        st["screen"].append(self._contour_output_point(x, y, st["renderer"]))
        self._contour_update_preview()

    def _contour_update_preview(self):
        st = self._contour_stroke
        if st is None:
            return
        pts, poly = st["vtk_points"], st["poly"]
        pts.Reset()
        for p in st["screen"]:
            pts.InsertNextPoint(p[0], p[1], p[2])
        lines = vtk.vtkCellArray()
        if pts.GetNumberOfPoints() > 1:
            lines.InsertNextCell(pts.GetNumberOfPoints())
            for i in range(pts.GetNumberOfPoints()):
                lines.InsertCellPoint(i)
        poly.SetLines(lines)
        poly.Modified()
        self.render_window.Render()

    def _contour_cancel_stroke(self):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is not None:
            st["renderer"].RemoveActor(st["actor"])
            self.render_window.Render()

    def _contour_finish_stroke(self):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is None:
            return
        st["renderer"].RemoveActor(st["actor"])

        name = st["name"]
        vol = self.contour_volumes.get(name)
        if vol is None:
            self.render_window.Render()
            return

        axis, index = st["axis"], st["slice"]
        if not (0 <= index < contouring.n_slices(vol.shape, axis)):
            self.render_window.Render()
            return

        erase = self.contour_mode_combo.currentText() == "Erase"
        sel = contouring.slice_selector(axis, index)
        previous = vol[sel].copy()
        changed = contouring.paint_polygon(
            vol, axis, index, st["points"], erase=erase
        )
        if not changed:
            self.render_window.Render()
            self.app.statusBar().showMessage(
                "Stroke too small — nothing changed on this slice."
            )
            return

        self._contour_undo.append((name, axis, index, previous))
        del self._contour_undo[:-40]           # keep the last 40 strokes
        self._btn_contour_undo.setEnabled(True)
        self.contour_axis_hint[name] = axis
        self._contour_last_slice = (name, axis, index)

        self._contour_push_volume(name)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"{'Erased' if erase else 'Added'} {changed} voxels on "
            f"{contouring.AXIS_NAMES[axis]} slice {index} of '{name}'"
        )

    # ── Structure bookkeeping ───────────────────────────────────────────

    def _contour_push_volume(self, name):
        """Copy the editable numpy volume into the rendered VTK mask.

        Scalars are replaced in place so the per-view reslicers and the 3D
        contour filter — which already hold this vtkImageData — refresh
        without rebuilding any actors.
        """
        vol = self.contour_volumes.get(name)
        s = self.structures.get(name)
        if vol is None or s is None:
            return
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return
        arr = np.ascontiguousarray(vol.ravel())
        vtk_arr = numpy_to_vtk(arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        mask_vtk.GetPointData().SetScalars(vtk_arr)
        mask_vtk.Modified()
        for ov in s.get("overlays", {}).values():
            ov["reslice"].Modified()
        self.render_window.Render()

    def _on_contour_new_structure(self):
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        name, ok = QInputDialog.getText(
            self, "New Structure", "Structure name:", text="NewROI"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.structures:
            QMessageBox.warning(
                self, "Name In Use",
                f"'{name}' already exists — pick a different name."
            )
            return

        color = QColorDialog.getColor(
            QColor(255, 170, 0), self, "Structure colour"
        )
        rgb = ((color.redF(), color.greenF(), color.blueF())
               if color.isValid() else (1.0, 0.65, 0.0))

        dims = self.image.GetDimensions()                  # (nx, ny, nz)
        vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
        self._contour_register_structure(name, vol, rgb)

        idx = self.contour_struct_combo.findText(name)
        if idx >= 0:
            self.contour_struct_combo.setCurrentIndex(idx)
        self.contour_draw_btn.setChecked(True)
        self.app.statusBar().showMessage(
            f"'{name}' created — drag in any MPR view to trace it."
        )

    def _contour_register_structure(self, name, vol, color):
        """Add (or replace) a drawn structure and wire up its VTK actors."""
        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        opacity = self.struct_opacity_slider.value() / 100.0

        mask_vtk = self._build_mask_vtk_image(vol, dims, spacing, origin)
        actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
        self.ren_3d.AddActor(actor_3d)
        overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)

        self.contour_volumes[name] = vol
        self._add_structures_to_list({
            name: {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                "roi_number": None, "drawn": True,
                "_orig_mask_origin": list(mask_vtk.GetOrigin()),
            }
        })
        # Set the active name *before* refreshing, so the combo lands on it.
        self._contour_active = name
        self._refresh_contour_combo()
        self._refresh_contour_status()
        self.render_window.Render()

    def _refresh_contour_combo(self):
        if not hasattr(self, "contour_struct_combo"):
            return
        current = self._contour_active
        self.contour_struct_combo.blockSignals(True)
        self.contour_struct_combo.clear()
        self.contour_struct_combo.addItem("(none)")
        for name in self.contour_volumes:
            self.contour_struct_combo.addItem(name)
        idx = self.contour_struct_combo.findText(current) if current else -1
        self.contour_struct_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.contour_struct_combo.blockSignals(False)

    def _on_contour_struct_changed(self, _idx):
        text = self.contour_struct_combo.currentText()
        self._contour_active = (
            text if text and not text.startswith("(") else None
        )
        if self._contour_active is None and self.contour_draw_btn.isChecked():
            self.contour_draw_btn.setChecked(False)
        self._refresh_contour_status()

    def _on_contour_draw_toggled(self, checked):
        if checked and not self._contour_active:
            self.contour_draw_btn.setChecked(False)
            QMessageBox.information(
                self, "No Structure",
                "Create or pick a structure to contour first (New…)."
            )
            return
        if not checked:
            self._contour_cancel_stroke()
        self.contour_draw_btn.setText(
            "Drawing — click to stop" if checked else "Draw Contour"
        )
        # Placing a reference point and drawing are both left-drag gestures.
        if checked and getattr(self, "ref_point_btn", None) is not None:
            self.ref_point_btn.setChecked(False)
        self._refresh_contour_status()

    def _refresh_contour_status(self):
        if not hasattr(self, "contour_status_lbl"):
            return
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.contour_status_lbl.setText("No structure being contoured.")
            return
        vol = self.contour_volumes[name]
        axis = self.contour_axis_hint.get(name, 2)
        keys = contouring.contoured_slices(vol, axis)
        total = int(vol.sum())
        spacing = self.image.GetSpacing() if self.image else (1, 1, 1)
        cc = total * spacing[0] * spacing[1] * spacing[2] / 1000.0
        if keys:
            shown = ", ".join(str(k) for k in keys[:8])
            if len(keys) > 8:
                shown += f" +{len(keys) - 8} more"
            detail = (f"{contouring.AXIS_NAMES[axis]} slices: {shown}")
        else:
            detail = "nothing drawn yet"
        self.contour_status_lbl.setText(
            f"'{name}' — {total:,} voxels ({cc:.2f} cm³)\n{detail}"
        )

    # ── Editing helpers ─────────────────────────────────────────────────

    def _on_contour_undo(self):
        if not self._contour_undo:
            return
        name, axis, index, previous = self._contour_undo.pop()
        vol = self.contour_volumes.get(name)
        if vol is not None:
            vol[contouring.slice_selector(axis, index)] = previous
            self._contour_push_volume(name)
        self._btn_contour_undo.setEnabled(bool(self._contour_undo))
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Undid last stroke on {contouring.AXIS_NAMES[axis]} slice {index}"
        )

    def _on_contour_clear_slice(self):
        target = self._contour_last_slice
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            return
        if target is None or target[0] != name:
            QMessageBox.information(
                self, "Clear Slice",
                "Draw on a slice first — this clears the slice you last "
                "drew on."
            )
            return
        _, axis, index = target
        vol = self.contour_volumes[name]
        sel = contouring.slice_selector(axis, index)
        self._contour_undo.append((name, axis, index, vol[sel].copy()))
        self._btn_contour_undo.setEnabled(True)
        vol[sel] = 0
        self._contour_push_volume(name)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Cleared {contouring.AXIS_NAMES[axis]} slice {index} of '{name}'"
        )

    def _on_contour_interpolate(self):
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            QMessageBox.information(
                self, "Interpolate", "Pick a structure to interpolate."
            )
            return
        vol = self.contour_volumes[name]
        choice = self.contour_interp_axis_combo.currentIndex()
        axis = (self.contour_axis_hint.get(name, 2) if choice == 0
                else {1: 2, 2: 1, 3: 0}[choice])

        keys = contouring.contoured_slices(vol, axis)
        if len(keys) < 2:
            QMessageBox.information(
                self, "Interpolate",
                f"Draw the structure on at least two {contouring.AXIS_NAMES[axis]} "
                "slices — interpolation fills the slices between them.",
            )
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.app.statusBar().showMessage(
            f"Interpolating '{name}' across {keys[-1] - keys[0]} "
            f"{contouring.AXIS_NAMES[axis]} slices…"
        )
        try:
            filled, skipped = contouring.interpolate_missing(
                vol, axis, max_gap=self.contour_gap_spin.value()
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Interpolate Failed", f"Could not interpolate:\n{exc}"
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._contour_undo.clear()      # slice-level undo can't cover this
        self._btn_contour_undo.setEnabled(False)
        self._contour_push_volume(name)
        self._refresh_contour_status()
        self._sync_dvh_panel()

        msg = (f"Interpolated {filled} {contouring.AXIS_NAMES[axis]} slice(s) "
               f"of '{name}'.")
        if skipped:
            msg += (f"\n\n{skipped} gap(s) exceeded the "
                    f"{self.contour_gap_spin.value()}-slice limit and were "
                    "left empty.")
        self.app.statusBar().showMessage(msg.replace("\n\n", " "))
        QMessageBox.information(self, "Interpolation Complete", msg)

    # ── Export ──────────────────────────────────────────────────────────

    def _contour_export_targets(self):
        """Drawn structures with at least one voxel."""
        return {n: v for n, v in self.contour_volumes.items() if v.any()}

    def _on_contour_export_nifti(self):
        targets = self._contour_export_targets()
        if not targets:
            QMessageBox.information(
                self, "Nothing To Export", "Draw a structure first."
            )
            return
        name = self._contour_active if self._contour_active in targets else \
            next(iter(targets))

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export '{name}' as NIfTI mask", f"{name}.nii.gz",
            "NIfTI (*.nii.gz *.nii);;All files (*)",
        )
        if not path:
            return
        try:
            mask_vtk = self.structures[name]["vtk_mask"]
            utils.save_nifti(mask_vtk, self.F, self.G, self.N, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write:\n{exc}")
            return
        self.app.statusBar().showMessage(f"Exported '{name}' → {path}")
        QMessageBox.information(
            self, "Export Complete",
            f"'{name}' written as a binary mask:\n{path}\n\n"
            "It can be re-loaded here with 'Load NIfTI Seg'."
        )

    def _on_contour_export_rtstruct(self):
        targets = self._contour_export_targets()
        if not targets:
            QMessageBox.information(
                self, "Nothing To Export", "Draw a structure first."
            )
            return
        if not self.dicom_series_path or not os.path.isdir(self.dicom_series_path):
            QMessageBox.warning(
                self, "DICOM CT Required",
                "RTSTRUCT export needs the CT to have been loaded from a "
                "DICOM folder — the structure set references those slices.\n\n"
                "Use 'Export NIfTI…' instead for a NIfTI-loaded CT."
            )
            return
        try:
            from rt_utils import RTStructBuilder
        except ImportError:
            QMessageBox.critical(
                self, "rt-utils Missing",
                "RTSTRUCT export needs the 'rt-utils' package."
            )
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export drawn structures as RTSTRUCT", "contours.dcm",
            "DICOM (*.dcm);;All files (*)",
        )
        if not path:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rt = RTStructBuilder.create_new(dicom_series_path=self.dicom_series_path)
            for name, vol in targets.items():
                color = self.structures[name]["color"]
                # rt-utils wants (rows, cols, slices) = (ny, nx, nz); our
                # volumes are (nz, ny, nx) — the inverse of the transpose
                # used when loading an RTSTRUCT mask.
                rt.add_roi(
                    mask=np.ascontiguousarray(vol.transpose(1, 2, 0)).astype(bool),
                    color=[int(round(c * 255)) for c in color],
                    name=name,
                )
            rt.save(path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Export Failed", f"Could not write RTSTRUCT:\n{exc}"
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.app.statusBar().showMessage(
            f"Exported {len(targets)} structure(s) → {path}"
        )
        QMessageBox.information(
            self, "Export Complete",
            f"{len(targets)} structure(s) written to:\n{path}\n\n"
            + ", ".join(targets)
        )

    # ------------------------------------------------------------------
    # Reference Point / Dose Normalization
    # ------------------------------------------------------------------

    def _refresh_ptv_combo(self):
        """Rebuild the PTV dropdown from the loaded structures, keeping the
        current choice when it still exists."""
        if not hasattr(self, "ptv_combo"):
            return
        current = self.ptv_name
        self.ptv_combo.blockSignals(True)
        self.ptv_combo.clear()
        self.ptv_combo.addItem("(select PTV…)")
        for name in self.structures:
            self.ptv_combo.addItem(name)
        idx = self.ptv_combo.findText(current) if current else -1
        self.ptv_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ptv_combo.blockSignals(False)
        if idx < 0:
            self.ptv_name = None

    def _on_ptv_changed(self, _idx):
        text = self.ptv_combo.currentText()
        self.ptv_name = text if text and not text.startswith("(") else None

        # The Collimator tab keys its aperture off the PTV — resync it.
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()

        if self.ptv_name:
            self.app.statusBar().showMessage(
                f"PTV set to '{self.ptv_name}' — open the Collimator tab to "
                "design the aperture (margin, smoothing, BEV)."
            )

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
        """Show/hide ref-point widgets based on the current anchor mode.

        The "Set / Move Ref Point" toggle stays visible but is greyed out
        unless the anchor method is "Click point" — in centroid mode the
        point is derived from the structure, so placing it by hand would be
        overwritten on the next Normalize.
        """
        if not hasattr(self, "ref_anchor_combo"):
            return
        mode = self.ref_anchor_mode
        self._ref_structure_row.setVisible(mode in ("centroid", "dvh_stat"))
        self._ref_dvh_row.setVisible(mode == "dvh_stat")
        self._ref_click_row_widget.setVisible(mode in ("click", "centroid"))

        is_click = mode == "click"
        if self.ref_point_btn.isChecked() and not is_click:
            # Leaving click mode — drop the pending click capture.
            self.ref_point_btn.setChecked(False)
        self.ref_point_btn.setEnabled(is_click)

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
            # bool() is required: a centroid anchor gives numpy floats, so the
            # comparison yields numpy.bool_, which VTK's SetVisibility rejects.
            d["ref_point_actor_2d"].SetVisibility(bool(visible))

    # ── Mode-dispatch & param-change handlers ────────────────────────────

    def _on_normalize_clicked(self):
        """Normalize button — same work as `_update_ref_point_dose` but it
        reports what happened instead of failing silently."""
        self._update_ref_point_dose(interactive=True)

    def _normalize_failed(self, interactive, reason):
        """Explain why normalization can't run (button path only)."""
        self._refresh_ref_point_label()
        if interactive:
            QMessageBox.warning(self, "Cannot Normalize", reason)
        return None

    def _update_ref_point_dose(self, interactive=False):
        """Compute the anchor value for the active mode, set scale factor,
        rebuild dose pipeline.

        ``interactive=True`` (the Normalize button) reports the result in a
        dialog — a confirmation on success, an explanation on failure.
        Programmatic callers (dose load, parameter tweaks) stay quiet.
        """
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

        if getattr(self, "_dose_raw", None) is None:
            self.ref_dose_scale_factor = 1.0
            self.ref_point_anchor_value = None
            return self._normalize_failed(
                interactive, "Load a dose distribution (RTDose) first."
            )

        anchor_value, n_voxels, summary = None, None, ""
        mode = self.ref_anchor_mode

        # Centroid / DVH-stat modes need a structure — fall back to the PTV
        # chosen in the Contours section so the common case needs no picking.
        if mode in ("centroid", "dvh_stat") and not self.ref_structure_name:
            ptv = getattr(self, "ptv_name", None)
            if ptv and ptv in self.structures:
                self.ref_structure_name = ptv
                if hasattr(self, "ref_structure_combo"):
                    idx = self.ref_structure_combo.findText(ptv)
                    if idx >= 0:
                        self.ref_structure_combo.blockSignals(True)
                        self.ref_structure_combo.setCurrentIndex(idx)
                        self.ref_structure_combo.blockSignals(False)

        if mode == "click":
            if self.ref_point_world is None:
                return self._normalize_failed(
                    interactive,
                    "No reference point placed yet.\n\nToggle "
                    "'Set / Move Ref Point' on and click one of the MPR "
                    "views, then press Normalize.",
                )
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    "The reference point lies outside the dose grid — move "
                    "it inside the irradiated volume and try again.",
                )
            anchor_value, n_voxels = result
            summary = f"ROI mean (r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"

        elif mode == "centroid":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive,
                    "Pick a structure for the centroid anchor (or select a "
                    "PTV in the Contours section).",
                )
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute a centroid for "
                    f"'{self.ref_structure_name}' — the mask looks empty.",
                )
            self.ref_point_world = centroid
            self._compute_ref_point_voxel()
            self._place_ref_point_marker()
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    f"'{self.ref_structure_name}' centroid falls outside the "
                    "dose grid — try a larger ROI radius or another "
                    "structure.",
                )
            anchor_value, n_voxels = result
            summary = (
                f"Centroid of '{self.ref_structure_name}' "
                f"(r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"
            )

        elif mode == "dvh_stat":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive, "Pick a structure for the DVH-stat anchor."
                )
            anchor_value, n_voxels, coverage = self._compute_dvh_stat(
                self.ref_structure_name, self.ref_dvh_stat
            )
            if anchor_value is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute {self.ref_dvh_stat} for "
                    f"'{self.ref_structure_name}' — no overlap with the "
                    "dose grid.",
                )
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is not None:
                self.ref_point_world = centroid
                self._place_ref_point_marker()
            summary = (
                f"{self.ref_dvh_stat} of '{self.ref_structure_name}' (n={n_voxels})"
            )
            if coverage < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                summary += (
                    f"\n⚠ only {100.0 * coverage:.1f}% of "
                    f"'{self.ref_structure_name}' is inside the dose grid"
                )

        self.ref_point_anchor_value = anchor_value
        if anchor_value is None or anchor_value <= 0.0:
            self.ref_dose_scale_factor = 1.0
            self._refresh_ref_point_label(summary=summary, zero=True)
            if interactive:
                QMessageBox.warning(
                    self, "Cannot Normalize",
                    "The anchor dose is 0 Gy, so no scale factor exists.\n\n"
                    "Move the anchor into the irradiated volume "
                    f"({summary}).",
                )
            return

        if self.prescription_dose <= 0.0:
            return self._normalize_failed(
                interactive,
                "Prescription dose is 0 Gy — enter the prescription above "
                "before normalizing.",
            )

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
        # 3D dose volume shares _dose_raw but has its own transfer functions —
        # re-range them so the bottom-right view tracks the new scale live.
        self._update_dose_3d()
        self.render_window.Render()
        # Normalization applied — advance the workflow stepper, refresh the
        # DVH tab (it reads the scale we just wrote) and hint at the last step.
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        self._sync_dvh_panel()
        self.app.statusBar().showMessage(
            f"Dose normalized: {summary} — ×{new_scale:.3f} so anchor = "
            f"{target_dose:.2f} Gy. Open the DVH tab to evaluate the plan."
        )
        if interactive:
            QMessageBox.information(
                self, "Dose Normalized",
                f"{summary}\n\n"
                f"Anchor (raw):  {anchor_value:.3f} Gy\n"
                f"Target:        {target_dose:.3f} Gy "
                f"({self.ref_target_pct:.1f} % × {self.prescription_dose:.3f} Gy)\n"
                f"Scale factor:  ×{new_scale:.4f}\n\n"
                "The MPR wash, isodose contours, 3D dose view and the DVH "
                "tab now show the normalized dose.",
            )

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
        # Plain Python floats — numpy scalars leak into VTK setters downstream
        # (e.g. SetVisibility(numpy.bool_) raises a TypeError).
        return (
            float(origin[0] + cx * spacing[0]),
            float(origin[1] + cy * spacing[1]),
            float(origin[2] + cz * spacing[2]),
        )

    def _compute_dvh_stat(self, name, stat):
        """Resample the structure mask onto the dose grid, mask _dose_raw,
        return (value_gy, n_voxels, coverage). `stat` ∈ {D5..D99, Mean}.

        Anchoring on a truncated ROI rescales the whole plan off a statistic
        taken from part of it, so `coverage` comes back with the value."""
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None or not hasattr(self, "_dose_raw"):
            return None, None, None

        mask_arr, coverage = utils.resample_mask_to_dose(
            mask_vtk, self._dose_origin_lps, self._dose_spacing, self._dose_dims)
        if not mask_arr.any():
            return None, 0, 0.0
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

    # Redraw on the next event-loop pass, not immediately: the panel gets its
    # resize/show event *before* the VTK child widget is resized, so rendering
    # here would draw into the old (e.g. 200x60 hidden-tab) frame and Qt would
    # stretch that stale frame across the view.
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_soon()

    def showEvent(self, event):
        super().showEvent(event)
        self._render_soon()

    def _render_soon(self):
        if hasattr(self, "render_window"):
            QTimer.singleShot(0, self.render_window.Render)

    def cleanup(self):
        """Called by MainWindow.closeEvent — disable widgets, finalize VTK."""
        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        if hasattr(self, "vtk_widget"):
            self.vtk_widget.Finalize()
