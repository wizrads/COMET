"""CT panel: VTK 2x2 MPR + 3D viewer with a sidebar.

CTViewerPanel combines one mixin per job (see the other files in this
package). This file holds the state, assembles the sidebar and VTK area, and
redraws on resize/show.
"""

import vtk
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QApplication,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from panels.base import BasePanel
from panels.ct.contouring import ContouringMixin
from panels.ct.dose import DoseMixin
from panels.ct.film import FilmMixin
from panels.ct.interaction import InteractionMixin
from panels.ct.loading import LoadingMixin
from panels.ct.normalization import NormalizationMixin
from panels.ct.structures import StructuresMixin
from panels.ct.views import PRESET_KEYS, WINDOWING_PRESETS, ViewsMixin  # noqa: F401  (PRESET_KEYS re-exported)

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


class CTViewerPanel(
    LoadingMixin,
    ViewsMixin,
    InteractionMixin,
    StructuresMixin,
    ContouringMixin,
    DoseMixin,
    NormalizationMixin,
    FilmMixin,
    BasePanel,
):
    title = "CT"
    busy_changed = Signal(bool)

    def _build(self):
        # ---- State ----
        # Loading / views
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

        # Structures and dose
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

        # Interactive contouring (Structures section). ``contour_volumes`` holds the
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
        sb.setContentsMargins(6, 6, 6, 6)
        sb.setSpacing(4)
        # Five accordion sections; loaders open the one for what they loaded.
        self._restoring = False   # session restore opens one section at the end
        self.busy = False         # a load is running (see _set_busy)
        self.sections, lay, group = {}, {}, []
        for key in ("data", "view", "structures", "dose", "more"):
            self.sections[key], lay[key] = self._collapsible_section(
                key.title(), sb, expanded=key == "data", group=group)
        self._build_loading_section(lay["data"])
        self._build_views_section(lay["view"])
        self._build_structures_section(lay["structures"])
        self._build_contouring_section(lay["structures"])
        self._build_dose_section(lay["dose"])
        self._build_normalization_section(lay["dose"])
        for build in (self._build_film_section, self._build_trim_section,
                      self._build_flip_section, self._build_export_section):
            build(lay["more"])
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

        # Busy strip above the scroll area, so it never scrolls away.
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        self._busy_strip = QWidget()
        strip = QVBoxLayout(self._busy_strip)
        strip.setContentsMargins(6, 4, 6, 4)
        self._busy_label = QLabel()
        bar = QProgressBar()
        bar.setRange(0, 0)          # indeterminate
        bar.setMaximumHeight(6)
        bar.setTextVisible(False)
        strip.addWidget(self._busy_label)
        strip.addWidget(bar)
        self._busy_strip.hide()
        side.addWidget(self._busy_strip)
        side.addWidget(scroll, 1)

        # ── Splitter lets the user drag to give more space to the sidebar.
        # The width is shared with every other tab (see panels/base.py).
        self._main_splitter = self._make_sidebar_splitter(outer_vtk, sidebar)
        main_layout.addWidget(self._main_splitter)

        self.app.statusBar().showMessage(
            "Ready — click 'Open DICOM / NIfTI...' to load data"
        )

    def _set_busy(self, text):
        """Show the busy strip with ``text``, or hide it for None, and
        disable everything that could start a second load meanwhile."""
        if bool(text) != self.busy:
            self.busy = bool(text)
            if self.busy:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                QApplication.instance().installEventFilter(self)
            else:
                QApplication.restoreOverrideCursor()
                QApplication.instance().removeEventFilter(self)
                if self.app.statusBar().currentMessage() == self._busy_label.text():
                    self.app.statusBar().clearMessage()
            for b in self._load_buttons:
                b.setEnabled(not self.busy)
            self.busy_changed.emit(self.busy)
        self._busy_strip.setVisible(self.busy)
        if text:
            self._busy_label.setText(text)
            self.app.statusBar().showMessage(text)

    def eventFilter(self, obj, event):
        # A message box during a load ends the busy look. It is modal, so no
        # second load can start behind it.
        if event.type() == QEvent.Show and isinstance(obj, QMessageBox):
            self._set_busy(None)
        return super().eventFilter(obj, event)

    def open_section(self, key):
        if not self._restoring:
            self.sections[key]._section_btn.setChecked(True)

    def open_section_for_loaded(self):
        if self.dose_image is not None:
            self.open_section("dose")
        elif self.structures:
            self.open_section("structures")
        elif self.image is not None:
            self.open_section("view")

    def _subheading(self, layout, text, tip):
        layout.addWidget(self._separator())
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: 600;")
        lbl.setToolTip(tip)
        layout.addWidget(lbl)

    # ------------------------------------------------------------------
    # Renderer / text helpers
    # ------------------------------------------------------------------

    def _make_renderer(self, viewport, bg=(0.08, 0.08, 0.08)):
        ren = vtk.vtkRenderer()
        ren.SetViewport(*viewport)
        ren.SetBackground(*bg)
        self.render_window.AddRenderer(ren)
        return ren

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
