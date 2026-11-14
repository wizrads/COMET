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


class DoseMixin:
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

    def _build_dose_section(self, sb):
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
