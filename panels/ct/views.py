"""Views: MPR reslicers, orientation, slices, crosshairs, window/level,
flip/rotate, the 3D volume and surface, and their sidebar sections.
"""

import vtk
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton

import utils

WINDOWING_PRESETS = {
    "Soft Tissue": (40, 400),
    "Lung": (-600, 1500),
    "Bone": (400, 1800),
    "Brain": (40, 80),
}

PRESET_KEYS = {"1": "Soft Tissue", "2": "Lung", "3": "Bone", "4": "Brain"}

VIEW_COLORS = {
    "Axial": (0.0, 0.0, 1.0),
    "Sagittal": (1.0, 0.0, 0.0),
    "Coronal": (0.0, 1.0, 0.0),
}

RULER_COLOR = (0.5, 1.0, 0.5)


class ViewsMixin:
    def _build_views_section(self, sb):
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

    def _build_flip_section(self, sb):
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
    # RT Overlays — RTStruct + RTDose
    # ------------------------------------------------------------------

    @property
    def _ren_map(self):
        return {"Axial": self.ren_axial, "Coronal": self.ren_coronal,
                "Sagittal": self.ren_sagittal}

    def _all_renderers(self):
        """The 3 MPR renderers + the 3D renderer."""
        return [self.views[v]["renderer"] for v in ("Axial", "Coronal", "Sagittal")] + [self.ren_3d]
