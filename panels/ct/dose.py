"""Dose: colour wash, isodose lines, 3D dose cloud and legend."""

import sys

import numpy as np
import vtk
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
)
from vtkmodules.util.numpy_support import numpy_to_vtk

from panels.base import NoScrollDoubleSpinBox
from panels.ct.normalization import defer_spinbox_typing
from panels.ct.structures import _render_panel
from panels.figures import format_dose_stat
from panels.uncertainty import refresh_ct_uncertainty_ui
import utils

_fmt_dose = utils.fmt_dose_legend
_overlay_text = utils.make_overlay_text_actor
_style_scalar_bar = utils.style_dose_scalar_bar


class DoseMixin:
    _ISODOSE_LEVELS = [
        (1.10, (1.0, 0.0, 0.5)),
        (1.00, (1.0, 0.0, 0.0)),
        (0.95, (1.0, 1.0, 0.0)),
        (0.80, (0.0, 1.0, 0.0)),
        (0.50, (0.0, 1.0, 1.0)),
        (0.20, (0.0, 0.0, 1.0)),
    ]
    _ISODOSE_DR_DEFAULTS = [
        (10,  (0.10, 0.10, 0.80)),
        (40,  (0.00, 0.80, 0.20)),
        (100, (1.00, 1.00, 0.00)),
        (200, (1.00, 0.40, 0.00)),
        (400, (1.00, 0.00, 0.50)),
    ]

    def _build_dose_section(self, dv):
        dv.addWidget(QLabel("Display Mode"))
        self.dose_display_combo = QComboBox()
        self.dose_display_combo.addItems([
            "Off",
            "Color Wash",
            "Isodose Lines",
            "Dose Rate (Wash)",
            "Dose Rate (Isodose)",
        ])
        self.dose_display_combo.currentIndexChanged.connect(self._on_dose_display_changed)
        dv.addWidget(self.dose_display_combo)
        self._dr_timing_lbl = QLabel("")
        self._dr_timing_lbl.setObjectName("mutedLabel")
        self._dr_timing_lbl.setWordWrap(True)
        self._dr_timing_lbl.setVisible(False)
        dv.addWidget(self._dr_timing_lbl)

        self.dose_opacity_slider = self._make_slider(0, 100, 40)
        self.dose_opacity_slider.setToolTip("2D dose wash overlay opacity (%).")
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
        defer_spinbox_typing(self.dose_scale_spin)
        self.dose_scale_spin.valueChanged.connect(self._on_dose_scale_changed)
        dv.addWidget(self.dose_scale_spin)

        self._dose_unc_lbl = QLabel("")
        self._dose_unc_lbl.setObjectName("mutedLabel")
        self._dose_unc_lbl.setWordWrap(True)
        self._dose_unc_lbl.setVisible(False)
        dv.addWidget(self._dose_unc_lbl)

        dv.addWidget(self._separator())
        self._isodose_label = QLabel("Isodose Levels (% of max)")
        dv.addWidget(self._isodose_label)
        self.isodose_levels_edit = QLineEdit("20, 50, 80, 95, 100, 110")
        self.isodose_levels_edit.setToolTip(
            "Comma-separated isodose levels as percentages, e.g. 20, 50, 80, 95, 100, 110."
        )
        self.isodose_levels_edit.editingFinished.connect(self._on_isodose_levels_changed)
        dv.addWidget(self.isodose_levels_edit)

        dv.addWidget(QLabel("Clip to Structure"))
        self.isodose_body_combo = QComboBox()
        self.isodose_body_combo.addItem("(None)")
        self.isodose_body_combo.setToolTip(
            "Restrict 2D wash, isodose lines, and 3D dose volume to the selected structure."
        )
        self.isodose_body_combo.currentIndexChanged.connect(self._on_isodose_body_changed)
        dv.addWidget(self.isodose_body_combo)

        self.isodose_width_slider = self._make_slider(1, 20, 4)
        self.isodose_width_slider.valueChanged.connect(self._on_isodose_width_changed)
        dv.addLayout(self._labeled_slider("Line width:", self.isodose_width_slider))

        self.isodose_smooth_slider = self._make_slider(0, 50, 10)
        self.isodose_smooth_slider.setToolTip(
            "Gaussian smoothing applied to the dose slice before isodose contouring."
        )
        self.isodose_smooth_slider.valueChanged.connect(self._on_isodose_smooth_changed)
        dv.addLayout(self._labeled_slider("Smoothing:", self.isodose_smooth_slider))

        dv.addWidget(self._separator())
        self.dose_3d_cb = QCheckBox("Show 3D dose volume")
        self.dose_3d_cb.setChecked(True)
        self.dose_3d_cb.setToolTip("Volume-render the dose distribution in the 3D viewport.")
        self.dose_3d_cb.toggled.connect(self._on_dose_3d_toggled)
        dv.addWidget(self.dose_3d_cb)

        self.dose_3d_opacity_slider = self._make_slider(0, 100, 45)
        self.dose_3d_opacity_slider.setToolTip("Overall opacity of the 3D dose volume (%).")
        self.dose_3d_opacity_slider.valueChanged.connect(self._on_dose_3d_opacity_changed)
        dv.addLayout(self._labeled_slider("3D opacity:", self.dose_3d_opacity_slider))

        self.dose_3d_floor_slider = self._make_slider(1, 90, 20)
        self.dose_3d_floor_slider.setToolTip(
            "Lower display threshold (% of reference maximum) for 3D dose rendering."
        )
        self.dose_3d_floor_slider.valueChanged.connect(self._on_dose_3d_floor_changed)
        dv.addLayout(self._labeled_slider("Threshold:", self.dose_3d_floor_slider))

    def _refresh_isodose_label(self):
        if not hasattr(self, "_isodose_label"):
            return
        if self._dose_display_mode() == "dose_rate_iso":
            self._isodose_label.setText("Dose Rate Levels (Gy/s)")
        elif self._is_dose_normalized():
            self._isodose_label.setText("Isodose Levels (% of Rx)")
        else:
            self._isodose_label.setText("Isodose Levels (% of max)")

    def _sync_dvh_panel(self, force=False):
        """Recompute the DVH tab from the current dose + structures."""
        count = 0
        dvh = getattr(self.app, "dvh_panel", None)
        has_dose = getattr(self, "_dose_raw", None) is not None
        if dvh is not None and hasattr(dvh, "load_from_ct") and (has_dose or force):
            try:
                dvh.load_from_ct()
                count = len(getattr(dvh, "_dvhs", {}) or {})
            except Exception as exc:
                print(f"DVH auto-refresh failed: {exc}", file=sys.stderr)
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        return count

    # ------------------------------------------------------------------
    # Dose VTK volume & LUT
    # ------------------------------------------------------------------

    def _effective_dose_scale(self):
        scale = float(self.dose_scale_spin.value()) if hasattr(self, "dose_scale_spin") else 1.0
        scale *= float(getattr(self, "ref_dose_scale_factor", 1.0))
        if (self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso")
                and self._dose_rate_Ttotal and self._dose_rate_Ttotal > 0):
            scale /= float(self._dose_rate_Ttotal)
        return scale

    def _rebuild_dose_vtk(self):
        """Build or update self.dose_image in place by scaling _dose_raw."""
        if getattr(self, "_dose_raw", None) is None:
            return
        scale = self._effective_dose_scale()
        scaled = self._dose_raw * scale
        max_val = float(scaled.max())
        self._max_dose = max_val if max_val > 0 else 1.0

        dims = tuple(int(d) for d in self._dose_dims)
        spacing = tuple(float(s) for s in self._dose_spacing)
        origin = tuple(float(o) for o in self._dose_origin_lps)

        same_grid = (
            self.dose_image is not None
            and self.dose_image.GetDimensions() == dims
            and self.dose_image.GetSpacing() == spacing
            and self.dose_image.GetOrigin() == origin
        )
        if same_grid:
            scalars = self.dose_image.GetPointData().GetScalars()
            if (
                scalars is not None
                and scalars.GetDataType() == vtk.VTK_FLOAT
                and scalars.GetNumberOfTuples() == scaled.size
            ):
                dst = np.asarray(memoryview(scalars)).reshape(scaled.shape)
                np.copyto(dst, scaled, casting="unsafe")
                scalars.Modified()
            else:
                arr = np.ascontiguousarray(scaled, dtype=np.float32)
                vtk_arr = numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
                self.dose_image.GetPointData().SetScalars(vtk_arr)
            self.dose_image.Modified()
        else:
            arr = np.ascontiguousarray(scaled, dtype=np.float32)
            vtk_arr = numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
            dose_vtk = vtk.vtkImageData()
            dose_vtk.SetDimensions(*dims)
            dose_vtk.SetSpacing(*spacing)
            dose_vtk.SetOrigin(*origin)
            dose_vtk.GetPointData().SetScalars(vtk_arr)
            self.dose_image = dose_vtk
            self._isodose_pipelines = {}

        self._applied_dose_raw_id = id(self._dose_raw)
        self._applied_dose_scale = scale
        self._clipped_dose_key = None
        refresh_ct_uncertainty_ui(self)

    def _active_clip_mask_vtk(self):
        name = getattr(self, "_isodose_body_name", None)
        return self.structures.get(name, {}).get("vtk_mask") if name else None

    def _display_dose_vtk(self):
        if self.dose_image is None:
            return None
        mask_vtk = self._active_clip_mask_vtk()
        if mask_vtk is None:
            return self.dose_image
        key = (
            id(self.dose_image),
            getattr(self, "_applied_dose_raw_id", None),
            getattr(self, "_applied_dose_scale", None),
            id(mask_vtk),
            int(mask_vtk.GetMTime()),
        )
        if getattr(self, "_clipped_dose_key", None) != key or getattr(self, "_clipped_dose_image", None) is None:
            clipped, cache = utils.clip_vtk_image_to_mask(
                self.dose_image,
                mask_vtk,
                getattr(self, "_clipped_dose_image", None),
                getattr(self, "_clipped_dose_mask_cache", None),
            )
            self._clipped_dose_image = clipped
            self._clipped_dose_mask_cache = cache
            self._clipped_dose_key = key
        return self._clipped_dose_image

    def _on_dose_scale_changed(self, _value):
        if getattr(self, "_dose_raw", None) is None:
            return
        self._rebuild_dose_vtk()
        self._setup_dose_overlays()
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        self._update_dose_3d()
        self._refresh_ref_point_label()
        _render_panel(self)
        self._sync_dvh_panel()
        if hasattr(self, "_refresh_rcf_gamma_window"):
            self._refresh_rcf_gamma_window()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        self.app.statusBar().showMessage(
            f"Dose scale ×{float(_value):.3f} — max {format_dose_stat(self._max_dose, 3)} Gy",
            4000,
        )

    def _make_dose_lut(self):
        def _lerp(stops, t):
            seg = t * (len(stops) - 1)
            lo = int(seg)
            hi_idx = min(lo + 1, len(stops) - 1)
            f = seg - lo
            return tuple(stops[lo][c] * (1.0 - f) + stops[hi_idx][c] * f for c in range(3))

        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        if self._dose_display_mode() == "dose_rate_wash":
            dvh = getattr(self.app, "dvh_panel", None)
            threshold = (
                float(dvh._uhdr_spin.value())
                if dvh and hasattr(dvh, "_uhdr_spin") else 40.0
            )
            max_val = float(max(self._max_dose, threshold * 1.001))
            lut.SetRange(0.0, max_val)
            lut.SetTableValue(0, 0.0, 0.0, 0.0, 0.0)
            sub_colors = [(0.05, 0.05, 0.50), (0.20, 0.00, 0.60), (0.40, 0.00, 0.70)]
            flash_colors = [
                (0.00, 0.80, 0.20), (1.00, 1.00, 0.00),
                (1.00, 0.40, 0.00), (1.00, 0.00, 0.00),
            ]
            n_sub = max(1, int((threshold / max_val) * 255))
            n_flash = 255 - n_sub
            for i in range(1, n_sub + 1):
                lut.SetTableValue(i, *_lerp(sub_colors, (i - 1) / max(n_sub - 1, 1)), 0.8)
            for i in range(n_sub + 1, 256):
                lut.SetTableValue(
                    i, *_lerp(flash_colors, (i - n_sub - 1) / max(n_flash - 1, 1)), 0.8
                )
        else:
            hi = float(self.prescription_dose * 1.2) if self._is_dose_normalized() else float(self._max_dose)
            lut.SetRange(0.0, max(hi, 1e-12))
            lut.SetTableValue(0, 0.0, 0.0, 0.0, 0.0)
            colors = [
                (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0), (0.5, 1.0, 0.5), (1.0, 1.0, 0.0),
                (1.0, 0.5, 0.0), (1.0, 0.0, 0.0),
            ]
            for i in range(1, 256):
                lut.SetTableValue(i, *_lerp(colors, (i - 1) / 254.0), 0.8)
        lut.Build()
        return lut

    # ------------------------------------------------------------------
    # 3D dose cloud (bottom-right viewport)
    # ------------------------------------------------------------------

    def _dose_3d_reference_max(self):
        if self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso"):
            return float(max(self._max_dose, 1e-6))
        if self._is_dose_normalized():
            return float(max(self.prescription_dose * 1.2, 1e-6))
        return float(max(self._max_dose, 1e-6))

    def _update_dose_3d_opacity_tf(self, ref_max=None):
        if ref_max is None:
            ref_max = self._dose_3d_reference_max()
        floor_frac = float(self.dose_3d_floor_slider.value()) / 100.0
        peak_alpha = float(self.dose_3d_opacity_slider.value()) / 100.0
        floor = ref_max * floor_frac

        opacity = self._dose_3d_opacity_tf or vtk.vtkPiecewiseFunction()
        opacity.RemoveAllPoints()
        opacity.AddPoint(0.0, 0.0)
        opacity.AddPoint(max(floor - 1e-6, 0.0), 0.0)
        opacity.AddPoint(floor, peak_alpha * 0.12)
        opacity.AddPoint(floor + (ref_max - floor) * 0.35, peak_alpha * 0.35)
        opacity.AddPoint(floor + (ref_max - floor) * 0.70, peak_alpha * 0.70)
        opacity.AddPoint(ref_max, peak_alpha)
        opacity.AddPoint(ref_max * 4.0, peak_alpha)
        self._dose_3d_opacity_tf = opacity
        return opacity, peak_alpha

    def _update_dose_3d(self):
        if not hasattr(self, "ren_3d") or not hasattr(self, "dose_3d_cb"):
            return
        if self.dose_image is None:
            if self.dose_volume_actor is not None:
                self.dose_volume_actor.SetVisibility(False)
            return

        ref_max = self._dose_3d_reference_max()
        opacity, peak_alpha = self._update_dose_3d_opacity_tf(ref_max)

        if getattr(self, "_dose_3d_last_ref_max", None) != ref_max or self._dose_3d_color_tf is None:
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
            self._dose_3d_color_tf = color
            self._dose_3d_last_ref_max = ref_max

        display_dose = self._display_dose_vtk()
        if self.dose_volume_actor is None:
            prop = vtk.vtkVolumeProperty()
            prop.SetScalarOpacity(opacity)
            prop.SetColor(self._dose_3d_color_tf)
            prop.ShadeOff()
            prop.SetInterpolationTypeToLinear()

            mapper = vtk.vtkSmartVolumeMapper()
            mapper.SetInputData(display_dose)
            mapper.SetBlendModeToComposite()

            self.dose_volume_actor = vtk.vtkVolume()
            self.dose_volume_actor.SetMapper(mapper)
            self.dose_volume_actor.SetProperty(prop)
            self.dose_volume_actor.PickableOff()
            self.ren_3d.AddVolume(self.dose_volume_actor)
            self.ren_3d.ResetCameraClippingRange()
        else:
            mapper = self.dose_volume_actor.GetMapper()
            if mapper.GetInput() is not display_dose:
                mapper.SetInputData(display_dose)
            self.dose_volume_actor.GetProperty().SetScalarOpacity(opacity)
            self.dose_volume_actor.GetProperty().SetColor(self._dose_3d_color_tf)

        vis = bool(self.dose_3d_cb.isChecked() and peak_alpha > 0.0)
        self.dose_volume_actor.SetVisibility(vis)
        self.dose_volume_actor.Modified()

    def _on_dose_3d_toggled(self, checked):
        if self.dose_volume_actor is None:
            self._update_dose_3d()
        elif self.dose_image is not None:
            peak_alpha = float(self.dose_3d_opacity_slider.value()) / 100.0
            self.dose_volume_actor.SetVisibility(bool(checked and peak_alpha > 0.0))
        _render_panel(self)

    def _on_dose_3d_opacity_changed(self, _value):
        if self.dose_volume_actor is None:
            self._update_dose_3d()
        elif self.dose_image is not None:
            _, peak_alpha = self._update_dose_3d_opacity_tf()
            self.dose_volume_actor.SetVisibility(
                bool(self.dose_3d_cb.isChecked() and peak_alpha > 0.0)
            )
            self.dose_volume_actor.Modified()
        _render_panel(self)

    def _on_dose_3d_floor_changed(self, _value):
        if self.dose_volume_actor is None:
            self._update_dose_3d()
        elif self.dose_image is not None:
            _, peak_alpha = self._update_dose_3d_opacity_tf()
            self.dose_volume_actor.SetVisibility(
                bool(self.dose_3d_cb.isChecked() and peak_alpha > 0.0)
            )
            self.dose_volume_actor.Modified()
        _render_panel(self)

    # ------------------------------------------------------------------
    # 2D dose wash, scalar bar, and persistent isodose contour pipeline
    # ------------------------------------------------------------------

    def _wire_wash_input(self, view_name):
        cm = getattr(self, "_dose_color_maps", {}).get(view_name)
        reslice = self.dose_reslices.get(view_name)
        if cm is None or reslice is None:
            return
        body_reslice = self._isodose_body_reslices.get(view_name)
        stencils = getattr(self, "_dose_wash_stencils", None)
        if stencils is None:
            stencils = {}
            self._dose_wash_stencils = stencils
        if body_reslice is not None:
            self._sync_body_reslice_to_dose(self.views[view_name]["reslice"], reslice, body_reslice)
            stencil_src, stencil = utils.make_2d_body_stencil(reslice.GetOutputPort(), body_reslice)
            stencils[view_name] = (stencil_src, stencil)
            cm.SetInputConnection(stencil.GetOutputPort())
        else:
            stencils.pop(view_name, None)
            cm.SetInputConnection(reslice.GetOutputPort())

    def _setup_dose_overlays(self):
        if not self.dose_image or not self.views:
            return
        lut = self._make_dose_lut()
        self._dose_lut = lut
        self._dose_color_maps = getattr(self, "_dose_color_maps", {})
        opacity = float(self.dose_opacity_slider.value()) / 100.0
        show = bool(self._dose_display_mode() in ("wash", "dose_rate_wash"))

        ren_map = self._ren_map
        for view_name, d in self.views.items():
            ren = ren_map[view_name]
            ct_reslice = d["reslice"]
            sp = tuple(float(v) for v in ct_reslice.GetOutputSpacing())
            existing_actor = self.dose_actors.get(view_name)
            existing_reslice = self.dose_reslices.get(view_name)
            existing_cm = self._dose_color_maps.get(view_name)
            if (
                existing_actor is not None
                and existing_reslice is not None
                and existing_cm is not None
                and existing_reslice.GetInput() is self.dose_image
                and ren.HasViewProp(existing_actor)
            ):
                existing_reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
                existing_reslice.SetOutputSpacing(*sp)
                existing_cm.SetLookupTable(lut)
                self._wire_wash_input(view_name)
                existing_actor.SetOpacity(opacity)
                existing_actor.SetVisibility(show)
                continue

            if existing_actor is not None:
                ren.RemoveViewProp(existing_actor)

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(self.dose_image)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToLinear()
            reslice.SetAutoCropOutput(True)
            reslice.SetBackgroundLevel(0.0)
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            reslice.SetOutputSpacing(*sp)

            color_map = vtk.vtkImageMapToColors()
            color_map.SetLookupTable(lut)
            color_map.SetOutputFormatToRGBA()

            actor = vtk.vtkImageActor()
            actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
            actor.SetOpacity(opacity)
            actor.SetPosition(0.0, 0.0, 0.04)
            actor.PickableOff()
            actor.SetVisibility(show)
            ren.AddActor(actor)
            ren.ResetCameraClippingRange()

            self.dose_reslices[view_name] = reslice
            self._dose_color_maps[view_name] = color_map
            self.dose_actors[view_name] = actor
            self._wire_wash_input(view_name)

        self._setup_isodose_actors()

    @staticmethod
    def _sync_body_reslice_to_dose(ct_reslice, dose_reslice, body_reslice):
        body_reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
        dose_reslice.Update()
        dr_out = dose_reslice.GetOutput()
        body_reslice.SetOutputOrigin(*(float(v) for v in dr_out.GetOrigin()))
        body_reslice.SetOutputSpacing(*(float(v) for v in dr_out.GetSpacing()))
        body_reslice.SetOutputExtent(*(int(v) for v in dr_out.GetExtent()))

    @staticmethod
    def _build_isodose_mapper(out_port, level_gy):
        contour = vtk.vtkContourFilter()
        contour.SetInputConnection(out_port)
        contour.SetValue(0, float(level_gy))
        contour.ComputeScalarsOff()
        contour.ComputeNormalsOff()
        contour.ComputeGradientsOff()
        spline = vtk.vtkSplineFilter()
        spline.SetInputConnection(contour.GetOutputPort())
        spline.SetSubdivideToLength()
        spline.SetLength(0.5)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(spline.GetOutputPort())
        mapper.ScalarVisibilityOff()
        mapper._isodose_contour = contour
        return mapper

    def _wire_isodose_input(self, view_name, pipe):
        """Smooth unmasked dose first, upsample, then clip by body mask before contouring."""
        dose_reslice = pipe["dose_reslice"]
        ct_reslice = self.views[view_name]["reslice"]
        pipe["smooth"].SetInputConnection(dose_reslice.GetOutputPort())
        mask_vtk = self._active_clip_mask_vtk()
        body_reslice = self._isodose_body_reslices.get(view_name)
        if mask_vtk is not None and body_reslice is not None:
            self._sync_body_reslice_to_dose(ct_reslice, dose_reslice, body_reslice)
            body_hi = vtk.vtkImageReslice()
            body_hi.SetInputData(mask_vtk)
            body_hi.SetOutputDimensionality(2)
            body_hi.SetInterpolationModeToNearestNeighbor()
            body_hi.SetBackgroundLevel(0)
            self._sync_body_reslice_to_dose(ct_reslice, pipe["resample"], body_hi)
            stencil_src, stencil = utils.make_2d_body_stencil(pipe["resample"].GetOutputPort(), body_hi)
            pipe["body_hi_reslice"] = body_hi
            pipe["stencil_src"] = stencil_src
            pipe["stencil"] = stencil
            pipe["out_port"] = stencil.GetOutputPort()
            pipe["mask_key"] = (id(mask_vtk), int(mask_vtk.GetMTime()))
        else:
            pipe["body_hi_reslice"] = None
            pipe["stencil_src"] = None
            pipe["stencil"] = None
            pipe["out_port"] = pipe["resample"].GetOutputPort()
            pipe["mask_key"] = None
        for actor in self.isodose_actors.get(view_name, []):
            m = actor.GetMapper()
            if m is not None and hasattr(m, "_isodose_contour"):
                m._isodose_contour.SetInputConnection(pipe["out_port"])

    def _ensure_isodose_pipeline(self, view_name):
        pipelines = getattr(self, "_isodose_pipelines", None)
        if pipelines is None:
            pipelines = {}
            self._isodose_pipelines = pipelines
        dose_reslice = self.dose_reslices.get(view_name)
        if dose_reslice is None:
            return None

        sigma = float(self.isodose_smooth_slider.value()) * 0.1
        rad = max(sigma * 2.0, 0.5)
        mask_vtk = self._active_clip_mask_vtk()
        mask_key = (id(mask_vtk), int(mask_vtk.GetMTime())) if mask_vtk is not None else None
        pipe = pipelines.get(view_name)
        if pipe is None or pipe.get("dose_reslice") is not dose_reslice:
            smooth = vtk.vtkImageGaussianSmooth()
            smooth.SetDimensionality(2)
            smooth.SetStandardDeviations(sigma, sigma, 0.0)
            smooth.SetRadiusFactors(rad, rad, 0.0)

            resample = vtk.vtkImageResample()
            resample.SetInputConnection(smooth.GetOutputPort())
            resample.SetAxisMagnificationFactor(0, 3.0)
            resample.SetAxisMagnificationFactor(1, 3.0)
            resample.SetInterpolationModeToCubic()

            pipe = {
                "dose_reslice": dose_reslice,
                "smooth": smooth,
                "resample": resample,
                "sigma": sigma,
                "body_hi_reslice": None,
                "stencil_src": None,
                "stencil": None,
                "out_port": resample.GetOutputPort(),
                "body_reslice": None,
                "mask_key": None,
            }
            pipelines[view_name] = pipe
            self._wire_isodose_input(view_name, pipe)
            pipe["body_reslice"] = self._isodose_body_reslices.get(view_name)
        else:
            if pipe.get("sigma") != sigma:
                pipe["smooth"].SetStandardDeviations(sigma, sigma, 0.0)
                pipe["smooth"].SetRadiusFactors(rad, rad, 0.0)
                pipe["sigma"] = sigma
            cur_body = self._isodose_body_reslices.get(view_name)
            if pipe.get("body_reslice") is not cur_body or pipe.get("mask_key") != mask_key:
                self._wire_isodose_input(view_name, pipe)
                pipe["body_reslice"] = cur_body
            elif cur_body is not None:
                ct_reslice = self.views[view_name]["reslice"]
                self._sync_body_reslice_to_dose(ct_reslice, dose_reslice, cur_body)
                if pipe.get("body_hi_reslice") is not None:
                    self._sync_body_reslice_to_dose(ct_reslice, pipe["resample"], pipe["body_hi_reslice"])
        return pipe

    def _setup_isodose_actors(self):
        if not self.dose_image or not self.views:
            return
        ren_map = self._ren_map
        mode = self._dose_display_mode()
        show_iso = bool(mode in ("iso", "dose_rate_iso"))
        show_wash = bool(mode in ("wash", "dose_rate_wash"))
        is_dr_iso = mode == "dose_rate_iso"
        is_dr_wash = mode == "dose_rate_wash"

        if is_dr_iso:
            level_list = self._isodose_dr_levels
            header_txt = "Dose Rate (Gy/s)"
            basis = 1.0
        else:
            level_list = self._isodose_levels
            if self._is_dose_normalized():
                basis = float(self.prescription_dose)
                basis_label = "Rx"
            else:
                basis = float(self._max_dose)
                basis_label = "max"
            header_txt = f"Isodose (% {basis_label})"
        self._refresh_isodose_label()

        for view_name, actors in list(self.isodose_actors.items()):
            ren = ren_map.get(view_name)
            if ren is not None:
                for a in actors:
                    ren.RemoveViewProp(a)
        self.isodose_actors = {}

        for view_name, actors in list(self.isodose_legend_actors.items()):
            ren = ren_map.get(view_name)
            if ren is not None:
                for a in actors:
                    ren.RemoveViewProp(a)
        self.isodose_legend_actors = {"Axial": [], "Coronal": [], "Sagittal": []}

        # Minimal wash scalar bar + minimal isodose legend in primary Axial viewport
        lut = getattr(self, "_dose_lut", None) or self._make_dose_lut()
        self._dose_lut = lut
        sb = _style_scalar_bar(vtk.vtkScalarBarActor(), lut, is_rate=is_dr_wash)
        sb._legend_kind = "wash"
        sb.SetVisibility(show_wash)
        ren_map["Axial"].AddViewProp(sb)
        self.isodose_legend_actors["Axial"].append(sb)
        self._dose_scalar_bar = sb

        header = _overlay_text(header_txt, 0.98, 0.96, size=10, color=(0.78, 0.82, 0.88))
        header._legend_kind = "iso"
        header.SetVisibility(show_iso)
        ren_map["Axial"].AddViewProp(header)
        self.isodose_legend_actors["Axial"].append(header)

        line_w = float(self.isodose_width_slider.value())
        for view_name in ("Axial", "Coronal", "Sagittal"):
            self.isodose_actors[view_name] = []
            pipe = self._ensure_isodose_pipeline(view_name)
            for i, (val, color) in enumerate(level_list):
                level_gy = float(val) if is_dr_iso else float(val) * basis
                rgb = tuple(float(c) for c in color)

                actor = vtk.vtkActor()
                prop = actor.GetProperty()
                prop.SetColor(*rgb)
                prop.SetLineWidth(line_w)
                prop.LightingOff()
                actor.SetPosition(0.0, 0.0, 0.06)
                actor.PickableOff()
                actor.SetVisibility(show_iso)
                actor._isodose_level = level_gy

                if pipe is not None:
                    actor.SetMapper(self._build_isodose_mapper(pipe["out_port"], level_gy))

                ren_map[view_name].AddActor(actor)
                self.isodose_actors[view_name].append(actor)

                if view_name == "Axial":
                    ny = 0.915 - i * 0.042
                    if ny < 0.56:
                        continue
                    if is_dr_iso:
                        legend_txt = f"{float(val):g} Gy/s"
                    else:
                        legend_txt = f"{float(val) * 100.0:g}%  {_fmt_dose(level_gy)} Gy"
                    legend = _overlay_text(legend_txt, 0.98, ny, size=10, color=rgb)
                    legend._legend_kind = "iso"
                    legend.SetVisibility(show_iso)
                    ren_map["Axial"].AddViewProp(legend)
                    self.isodose_legend_actors["Axial"].append(legend)

    def _update_dose_overlay(self, view_name):
        if view_name not in self.dose_reslices or view_name not in self.views:
            return
        ct_reslice = self.views[view_name]["reslice"]
        reslice = self.dose_reslices[view_name]
        axes = ct_reslice.GetResliceAxes()
        if reslice.GetResliceAxes() is not axes:
            reslice.SetResliceAxes(axes)
        reslice.SetOutputSpacing(*(float(v) for v in ct_reslice.GetOutputSpacing()))
        body_reslice = self._isodose_body_reslices.get(view_name)
        if body_reslice is not None:
            self._sync_body_reslice_to_dose(ct_reslice, reslice, body_reslice)

    def _update_isodose_overlay(self, view_name):
        """Sync the persistent isodose pipeline for ``view_name`` without recreating actors."""
        if self.dose_image is None or view_name not in self.dose_reslices:
            return
        if self._dose_display_mode() not in ("iso", "dose_rate_iso"):
            return
        pipe = self._ensure_isodose_pipeline(view_name)
        if pipe is None:
            return
        for actor in self.isodose_actors.get(view_name, []):
            if actor.GetMapper() is None:
                actor.SetMapper(self._build_isodose_mapper(pipe["out_port"], actor._isodose_level))

    def _update_rt_overlays(self, view_name):
        if view_name not in self.views:
            return
        d = self.views[view_name]
        ct_reslice = d["reslice"]
        axes = ct_reslice.GetResliceAxes()
        for s in self.structures.values():
            ov = s.get("overlays", {}).get(view_name)
            if ov and ov["reslice"].GetResliceAxes() is not axes:
                ov["reslice"].SetResliceAxes(axes)
        if self.dose_image is not None and self._dose_display_mode() != "off":
            self._update_dose_overlay(view_name)
            self._update_isodose_overlay(view_name)
        d["renderer"].ResetCameraClippingRange()

    # ------------------------------------------------------------------
    # Sidebar handlers
    # ------------------------------------------------------------------

    def _dose_display_mode(self):
        idx = self.dose_display_combo.currentIndex() if hasattr(self, "dose_display_combo") else 0
        modes = ("off", "wash", "iso", "dose_rate_wash", "dose_rate_iso")
        return modes[idx] if 0 <= idx < len(modes) else "off"

    def _refresh_dr_timing_label(self):
        lbl = getattr(self, "_dr_timing_lbl", None)
        if lbl is None:
            return
        is_dr = self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso")
        lbl.setVisible(is_dr)
        if not is_dr:
            return
        dvh = getattr(self.app, "dvh_panel", None)
        t_s = float(self._dose_rate_Ttotal or 0.001)
        t_txt = f"{t_s * 1e6:.2f} µs" if t_s < 1e-3 else (f"{t_s * 1e3:.2f} ms" if t_s < 1.0 else f"{t_s:.3f} s")
        if dvh and hasattr(dvh, "_prf_spin"):
            n_p = int(dvh._n_pulses_spin.value())
            if n_p == 1 and hasattr(dvh, "_pulse_us_spin"):
                lbl.setText(f"Single pulse · τ = {float(dvh._pulse_us_spin.value()):.2f} µs")
            else:
                lbl.setText(f"T = {t_txt} · {n_p} pulses @ {dvh._prf_spin.value():g} Hz")
        else:
            lbl.setText(f"T = {t_txt}")

    def sync_dose_rate_from_dvh(self):
        if self._dose_display_mode() in ("dose_rate_wash", "dose_rate_iso"):
            self._on_dose_display_changed(self.dose_display_combo.currentIndex())

    def _on_dose_display_changed(self, _idx):
        mode = self._dose_display_mode()
        is_dose_rate = mode in ("dose_rate_wash", "dose_rate_iso")
        has_raw = getattr(self, "_dose_raw", None) is not None
        prev_scale = getattr(self, "_applied_dose_scale", None)

        if is_dose_rate and has_raw:
            dvh = getattr(self.app, "dvh_panel", None)
            if dvh and hasattr(dvh, "_prf_spin"):
                prf = float(dvh._prf_spin.value())
                pulse_s = float(dvh._pulse_us_spin.value()) / 1_000_000.0
                n_p = int(dvh._n_pulses_spin.value())
                self._dose_rate_Ttotal = max((n_p - 1) / prf + pulse_s, 1e-12)
            elif not self._dose_rate_Ttotal:
                self._dose_rate_Ttotal = 0.001
        elif has_raw:
            self._dose_rate_Ttotal = None

        if has_raw:
            want_scale = self._effective_dose_scale()
            if (
                self.dose_image is None
                or getattr(self, "_applied_dose_raw_id", None) != id(self._dose_raw)
                or prev_scale != want_scale
            ):
                self._rebuild_dose_vtk()

        scale_changed = getattr(self, "_applied_dose_scale", None) != prev_scale

        if hasattr(self, "_dose_scale_lbl"):
            self._dose_scale_lbl.setText("Dose Scale (×, Gy/s)" if is_dose_rate else "Dose Scale (×)")
        self._refresh_dr_timing_label()
        if hasattr(self, "_isodose_label"):
            self._refresh_isodose_label()
            if mode == "dose_rate_iso":
                self.isodose_levels_edit.setText(
                    ", ".join(f"{v:g}" for v, _ in self._isodose_dr_levels)
                )
                self.isodose_levels_edit.setToolTip(
                    "Comma-separated dose rate levels in Gy/s."
                )
            else:
                self.isodose_levels_edit.setText(
                    ", ".join(f"{v * 100:g}" for v, _ in self._isodose_levels)
                )
                self.isodose_levels_edit.setToolTip(
                    "Comma-separated isodose levels as percentages, e.g. 20, 50, 80, 95, 100, 110."
                )

        wash = bool(mode in ("wash", "dose_rate_wash"))
        iso = bool(mode in ("iso", "dose_rate_iso"))

        if self.dose_image is not None and (wash or scale_changed):
            lut = self._make_dose_lut()
            self._dose_lut = lut
            for cm in getattr(self, "_dose_color_maps", {}).values():
                cm.SetLookupTable(lut)
            if getattr(self, "_dose_scalar_bar", None) is not None:
                _style_scalar_bar(
                    self._dose_scalar_bar, lut, is_rate=(mode == "dose_rate_wash")
                )

        for actor in self.dose_actors.values():
            actor.SetVisibility(wash)

        if iso and self.dose_image is not None:
            self._setup_isodose_actors()
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)

        for actors in self.isodose_actors.values():
            for a in actors:
                a.SetVisibility(iso)
        for actors in self.isodose_legend_actors.values():
            for a in actors:
                kind = getattr(a, "_legend_kind", "iso")
                a.SetVisibility(wash if kind == "wash" else iso)

        if scale_changed or self.dose_volume_actor is None:
            self._update_dose_3d()
        _render_panel(self)

    def _on_dose_opacity_changed(self, value):
        opacity = float(value) / 100.0
        for actor in self.dose_actors.values():
            actor.SetOpacity(opacity)
        _render_panel(self)

    def _on_isodose_width_changed(self, value):
        width = float(value)
        for actors in self.isodose_actors.values():
            for a in actors:
                a.GetProperty().SetLineWidth(width)
        _render_panel(self)

    def _on_isodose_smooth_changed(self, _value):
        sigma = float(_value) * 0.1
        rad = max(sigma * 2.0, 0.5)
        for pipe in getattr(self, "_isodose_pipelines", {}).values():
            pipe["smooth"].SetStandardDeviations(sigma, sigma, 0.0)
            pipe["smooth"].SetRadiusFactors(rad, rad, 0.0)
            pipe["sigma"] = sigma
        if self._dose_display_mode() not in ("iso", "dose_rate_iso"):
            return
        _render_panel(self)

    def _on_isodose_levels_changed(self):
        text = self.isodose_levels_edit.text().strip()
        is_dr = self._dose_display_mode() == "dose_rate_iso"
        try:
            values = [
                float(part.strip())
                for part in text.replace(";", ",").split(",")
                if part.strip()
            ]
        except ValueError:
            self.app.statusBar().showMessage(
                f"Invalid isodose levels: {text!r}. Use comma-separated numbers.",
                4000,
            )
            return
        if not values:
            return
        if is_dr:
            dr_palette = [
                (0.10, 0.10, 0.80),
                (0.00, 0.80, 0.20),
                (1.00, 1.00, 0.00),
                (1.00, 0.40, 0.00),
                (1.00, 0.00, 0.50),
            ]
            self._isodose_dr_levels = [
                (v, dr_palette[i % len(dr_palette)]) for i, v in enumerate(values)
            ]
        else:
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
        _render_panel(self)

    def _on_isodose_body_changed(self, _idx):
        name = self.isodose_body_combo.currentText()
        mask_vtk = None if not name or name.startswith("(") else self.structures.get(name, {}).get("vtk_mask")
        self._clipped_dose_key = None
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
                r.SetBackgroundLevel(0)
                self._isodose_body_reslices[view_name] = r

        for view_name in list(self.dose_reslices):
            self._wire_wash_input(view_name)
        for view_name in list(getattr(self, "_isodose_pipelines", {})):
            self._ensure_isodose_pipeline(view_name)
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        if self.dose_image is not None:
            self._update_dose_3d()
            _render_panel(self)

    def _refresh_isodose_body_combo(self):
        if not hasattr(self, "isodose_body_combo"):
            return
        current = self.isodose_body_combo.currentText()
        self.isodose_body_combo.blockSignals(True)
        self.isodose_body_combo.clear()
        self.isodose_body_combo.addItem("(None)")
        for name in self.structures:
            self.isodose_body_combo.addItem(name)
        idx = self.isodose_body_combo.findText(current)
        self.isodose_body_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.isodose_body_combo.blockSignals(False)
        if idx < 0 and getattr(self, "_isodose_body_name", None) is not None:
            self._isodose_body_name = None
            self._isodose_body_reslices = {}
