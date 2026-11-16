"""Views: MPR reslicers, orientation, slices, crosshairs, window/level,
flip/rotate, 3D volume/isosurface, and their sidebar controls.
"""

import numpy as np
import vtk
from PySide6.QtCore import QTimer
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
    "Axial":    (0.38, 0.62, 0.95),
    "Coronal":  (0.24, 0.76, 0.56),
    "Sagittal": (0.92, 0.45, 0.45),
}

RULER_COLOR = (0.68, 0.73, 0.80)
_TEXT_PRIMARY = (0.82, 0.85, 0.90)
_TEXT_MUTED = (0.58, 0.63, 0.70)
_EDGE_LABEL_COLOR = (0.66, 0.71, 0.78)
_CROSSHAIR_Z = 0.02
_DEFAULT_3D_VIEW_DIR = (-0.70, -0.30, 0.65)
_DEFAULT_3D_VIEW_UP = (0.0, -1.0, 0.0)
_PRONE_MOUSE_3D_VIEW_DIR = (-0.74, 0.36, 0.56)
_PRONE_MOUSE_3D_VIEW_UP = (0.0, 1.0, 0.0)


def _style_ruler_axis(axis):
    """Apply clean, non-italic clinical typography to a vtkAxisActor2D."""
    axis.PickableOff()
    axis.TitleVisibilityOff()
    axis.GetProperty().SetColor(*RULER_COLOR)
    axis.GetProperty().SetLineWidth(1.0)
    axis.GetProperty().SetOpacity(0.65)
    for prop in (axis.GetLabelTextProperty(), axis.GetTitleTextProperty()):
        prop.SetFontFamilyToArial()
        prop.SetColor(*RULER_COLOR)
        prop.BoldOff()
        prop.ItalicOff()
        prop.ShadowOff()


class ViewsMixin:
    def _build_views_section(self, vc):
        vc.addWidget(QLabel("Window / Level (HU)"))
        self.wl_window_slider = self._make_slider(1, 6000, 400)
        self.wl_window_slider.setToolTip("Window Width in Hounsfield Units (HU).")
        self.wl_level_slider = self._make_slider(-1024, 4000, 40)
        self.wl_level_slider.setToolTip("Window Level in Hounsfield Units (HU).")
        for slider in (self.wl_window_slider, self.wl_level_slider):
            slider.valueChanged.connect(self._on_wl_sliders_changed)
        vc.addLayout(self._labeled_slider("WL (HU):", self.wl_level_slider))
        vc.addLayout(self._labeled_slider("WW (HU):", self.wl_window_slider))
        btn_reset = QPushButton("Reset Window/Level")
        btn_reset.setToolTip("Reset WL and WW to the full CT HU range (key R).")
        btn_reset.clicked.connect(self._on_reset_windowing)
        vc.addWidget(btn_reset)
        vc.addWidget(self._separator())

        # Canonical 0-indexed slice sliders (mirrored by the per-viewport bars).
        self.slice_axial = self._make_slider(0, 0, 0)
        self.slice_coronal = self._make_slider(0, 0, 0)
        self.slice_sagittal = self._make_slider(0, 0, 0)
        for slider in (self.slice_axial, self.slice_coronal, self.slice_sagittal):
            slider.setParent(self)
            slider.setEnabled(False)
            slider.setVisible(False)
        self.slice_axial.valueChanged.connect(lambda v: self._on_slice_slider("Axial", v))
        self.slice_coronal.valueChanged.connect(lambda v: self._on_slice_slider("Coronal", v))
        self.slice_sagittal.valueChanged.connect(lambda v: self._on_slice_slider("Sagittal", v))

        vc.addWidget(QLabel("3D Surface"))
        self._iso_timer = QTimer(self)
        self._iso_timer.setSingleShot(True)
        self._iso_timer.setInterval(35)
        self._iso_timer.timeout.connect(self._flush_iso_surface)

        self.iso_slider = self._make_slider(-1000, 2000, 800)
        self.iso_slider.setToolTip("3D isosurface threshold in Hounsfield Units (HU).")
        self.opacity_3d_slider = self._make_slider(0, 100, 20)
        self.opacity_3d_slider.setToolTip("3D isosurface opacity (%).")
        self.iso_slider.valueChanged.connect(self._on_iso_changed)
        self.iso_slider.sliderReleased.connect(self._flush_iso_surface)
        self.opacity_3d_slider.valueChanged.connect(self._on_3d_opacity_changed)
        vc.addLayout(self._labeled_slider("ISO (HU):", self.iso_slider))
        vc.addLayout(self._labeled_slider("Opacity %:", self.opacity_3d_slider))
        vc.addWidget(self._separator())

        btn_rulers = QPushButton("Toggle Rulers (mm)")
        btn_rulers.setToolTip("Show or hide millimeter scale rulers on MPR views (key T).")
        btn_rulers.clicked.connect(self._on_toggle_rulers)
        vc.addWidget(btn_rulers)

    def _build_flip_section(self, sb):
        _, flip_layout = self._collapsible_section("Orientation", sb)
        flip_row = QHBoxLayout()
        for axis in ("X", "Y", "Z"):
            btn = QPushButton(f"Flip {axis}")
            btn.clicked.connect(lambda _checked=False, a=axis: self._on_flip(a))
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
        size=12,
        color=_TEXT_PRIMARY,
        h_align="left",
        v_align="bottom",
        bold=False,
    ):
        actor = vtk.vtkTextActor()
        actor.SetInput(str(text))
        p = actor.GetTextProperty()
        p.SetFontFamilyToArial()
        p.SetFontSize(int(size))
        p.SetColor(*(float(c) for c in color))
        p.ShadowOff()
        p.ItalicOff()
        p.SetBold(bool(bold))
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
        actor.SetPosition(float(nx), float(ny))
        return actor

    @staticmethod
    def _reset_mpr_clipping(renderer):
        """Update clipping range with generous Z margin so coplanar 2D overlays
        (crosshairs, contours, RCF film, brush strokes) are never clipped."""
        renderer.ResetCameraClippingRange()
        cam = renderer.GetActiveCamera()
        dist = float(cam.GetDistance())
        if dist < 5.0:
            fp = cam.GetFocalPoint()
            vpn = cam.GetViewPlaneNormal()
            dist = 100.0
            cam.SetPosition(
                float(fp[0] + vpn[0] * dist),
                float(fp[1] + vpn[1] * dist),
                float(fp[2] + vpn[2] * dist),
            )
        near, far = cam.GetClippingRange()
        cam.SetClippingRange(
            float(max(0.01, min(near, dist - 50.0))),
            float(max(far, dist + 50.0)),
        )

    # ------------------------------------------------------------------
    # MPR pipeline
    # ------------------------------------------------------------------

    def _setup_mpr(self, renderer, label, init_origin, init_wl, init_ww):
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(self.image)
        reslice.SetOutputDimensionality(2)
        reslice.SetInterpolationModeToLinear()
        reslice.SetAutoCropOutput(True)
        reslice.SetResliceAxesOrigin(*(float(v) for v in init_origin))

        lut = utils.make_lut(float(init_wl - init_ww / 2.0), float(init_wl + init_ww / 2.0))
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
        outline_actor.GetProperty().SetLineWidth(1.0)
        outline_actor.GetProperty().SetOpacity(0.35)
        outline_actor.PickableOff()
        renderer.AddActor(outline_actor)

        renderer.AddViewProp(
            self._text(label, 0.02, 0.065, size=12, color=_TEXT_PRIMARY, v_align="bottom", bold=True)
        )
        slice_actor = self._text("Slice ? / ?", 0.02, 0.02, size=11, color=_TEXT_MUTED)
        renderer.AddViewProp(slice_actor)

        coord_actor = self._text(
            "", 0.02, 0.97, size=11, color=_TEXT_PRIMARY, v_align="top"
        )
        renderer.AddViewProp(coord_actor)

        bottom_axis = utils.make_ruler_axis(RULER_COLOR)
        left_axis = utils.make_ruler_axis(RULER_COLOR)
        _style_ruler_axis(bottom_axis)
        _style_ruler_axis(left_axis)
        bottom_axis.SetVisibility(bool(self.show_rulers))
        left_axis.SetVisibility(bool(self.show_rulers))
        renderer.AddViewProp(bottom_axis)
        renderer.AddViewProp(left_axis)

        edge_specs = {
            "L": (0.02, 0.50, "left", "center"),
            "R": (0.98, 0.50, "right", "center"),
            "T": (0.50, 0.97, "center", "top"),
            "B": (0.50, 0.02, "center", "bottom"),
        }
        edge_actors = {}
        for side, (nx, ny, h, v) in edge_specs.items():
            edge_actors[side] = self._text(
                "?", nx, ny, size=12, color=_EDGE_LABEL_COLOR,
                h_align=h, v_align=v, bold=True,
            )
            renderer.AddViewProp(edge_actors[side])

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
        if not self.image or not self.views:
            return
        with self._batch_render():
            for view_name, d in self.views.items():
                params = utils.get_mpr_params(view_name, self.F, self.G, self.N, self.image)
                d["dc"] = params["dc"]
                d["axis"] = int(params["axis"])
                d["bounds_min"] = float(params["bounds_min"])
                d["bounds_max"] = float(params["bounds_max"])
                d["spacing"] = float(params["spacing_n"])
                d["n_img"] = [float(v) for v in params["n_img"]]

                d["reslice"].SetResliceAxesDirectionCosines(*(float(v) for v in params["dc"]))

                sp = self.image.GetSpacing()
                r_img = params["dc"][0:3]
                u_img = params["dc"][3:6]
                sp_r = max(abs(sp[0] * r_img[0]) + abs(sp[1] * r_img[1]) + abs(sp[2] * r_img[2]), 1e-6)
                sp_u = max(abs(sp[0] * u_img[0]) + abs(sp[1] * u_img[1]) + abs(sp[2] * u_img[2]), 1e-6)
                d["reslice"].SetOutputSpacing(float(sp_r), float(sp_u), 1.0)
                self._sync_mask_overlay_spacing(view_name)

                origin = [float(v) for v in d["reslice"].GetResliceAxesOrigin()]
                proj = utils.dot(origin, d["n_img"])
                span = d["bounds_max"] - d["bounds_min"]
                spacing_n = max(d["spacing"], 1e-6)
                total = max(1, round(span / spacing_n)) + 1

                if proj < d["bounds_min"] or proj > d["bounds_max"]:
                    center = [float(v) for v in self.image.GetCenter()]
                    proj = max(d["bounds_min"], min(d["bounds_max"], utils.dot(center, d["n_img"])))
                    d["reslice"].SetResliceAxesOrigin(*center)
                    origin = center

                current = min(
                    total,
                    max(1, round((proj - d["bounds_min"]) / spacing_n) + 1),
                )
                d["total"] = int(total)
                d["slice_actor"].SetInput(f"Slice {current} / {total}")

                idx = max(0, current - 1)
                slider = self._slider_for_view(view_name)
                if slider is not None:
                    slider.blockSignals(True)
                    slider.setRange(0, total - 1)
                    slider.setValue(idx)
                    slider.setEnabled(True)
                    slider.blockSignals(False)
                self._sync_ovl_slice(view_name, idx, total=total)

                el = utils.edge_labels(params["dc"], self.F, self.G, self.N)
                for side, actor in d["edge_actors"].items():
                    actor.SetInput(el[side])

                d["reslice"].Update()
                d["outline_source"].SetBounds(d["image_actor"].GetBounds())
                bounds = d["reslice"].GetOutput().GetBounds()
                utils.update_rulers(d["bottom_axis"], d["left_axis"], bounds)
                self._update_rt_overlays(view_name)

                for which in ("h", "v"):
                    key = f"crosshair_{which}"
                    if key in d:
                        d[key][1].SetVisibility(False)

                cam = d["renderer"].GetActiveCamera()
                cam.SetViewUp(0.0, 1.0, 0.0)
                d["renderer"].ResetCamera()
                cam.Zoom(0.85)

                for which in ("h", "v"):
                    key = f"crosshair_{which}"
                    if key in d:
                        d[key][1].SetVisibility(True)

                self._reset_mpr_clipping(d["renderer"])

            self._sync_slice_planes()
            self._update_crosshairs()
            self._update_ref_point_marker_visibility()
            self._update_rcf_visibility()
            if hasattr(self, "ren_3d"):
                self.ren_3d.ResetCameraClippingRange()
            self._render()

    # ------------------------------------------------------------------
    # 3D volume / slice planes
    # ------------------------------------------------------------------

    def _setup_3d(self, renderer, lo, hi):
        lo, hi = float(lo), float(hi)
        opacity = vtk.vtkPiecewiseFunction()
        opacity.AddPoint(lo, 0.00)
        opacity.AddPoint(max(lo, -1000.0), 0.00)
        opacity.AddPoint(max(lo, -800.0), 0.00)
        opacity.AddPoint(max(lo, -50.0), 0.05)
        opacity.AddPoint(min(hi, 40.0), 0.15)
        opacity.AddPoint(min(hi, 400.0), 0.40)
        opacity.AddPoint(min(hi, 600.0), 0.80)
        opacity.AddPoint(hi, 1.00)

        color = vtk.vtkColorTransferFunction()
        color.AddRGBPoint(lo, 0.00, 0.00, 0.00)
        color.AddRGBPoint(max(lo, -1000.0), 0.00, 0.00, 0.00)
        color.AddRGBPoint(max(lo, -50.0), 0.90, 0.80, 0.70)
        color.AddRGBPoint(min(hi, 40.0), 0.90, 0.50, 0.50)
        color.AddRGBPoint(min(hi, 400.0), 1.00, 0.90, 0.70)
        color.AddRGBPoint(hi, 1.00, 1.00, 1.00)

        gradient = vtk.vtkPiecewiseFunction()
        gradient.AddPoint(0.0, 0.0)
        gradient.AddPoint(50.0, 0.9)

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
        mapper.SetInteractiveUpdateRate(15.0)

        self.volume_actor = vtk.vtkVolume()
        self.volume_actor.SetMapper(mapper)
        self.volume_actor.SetProperty(prop)
        self.volume_actor.PickableOff()
        renderer.AddVolume(self.volume_actor)
        renderer.SetBackground(*self._viewport_bg())

    def _slice_index_for_view(self, view_name):
        if not self.image or view_name not in self.views:
            return 0
        d = self.views[view_name]
        axis = int(d.get("axis", 0))
        spacing = self.image.GetSpacing()
        if spacing[axis] == 0:
            return 0
        image_origin = self.image.GetOrigin()
        plane_origin = d["reslice"].GetResliceAxesOrigin()
        dims = self.image.GetDimensions()
        idx = int(round((plane_origin[axis] - image_origin[axis]) / spacing[axis]))
        return max(0, min(int(dims[axis]) - 1, idx))

    def _detach_slice_planes(self):
        seen = set()
        planes = list(getattr(self, "_active_slice_planes", ())) + list(
            self.slice_planes.values()
        )
        for plane in planes:
            if id(plane) in seen:
                continue
            seen.add(id(plane))
            if plane.GetInteractor() is not None:
                plane.SetEnabled(False)
                plane.SetInteractor(None)
            plane.SetInputData(None)
        self._active_slice_planes = []
        self.slice_planes.clear()

    def _setup_slice_planes(self, level, window):
        if not self.image or not self.views:
            return

        self._detach_slice_planes()

        for view_name in ("Sagittal", "Coronal", "Axial"):
            d = self.views.get(view_name)
            if d is None:
                continue

            plane = vtk.vtkImagePlaneWidget()
            plane.SetInteractor(self.iren)
            plane.SetDefaultRenderer(self.ren_3d)
            plane.SetInputData(self.image)
            plane.SetPlaneOrientation(int(d["axis"]))
            plane.SetSliceIndex(int(self._slice_index_for_view(view_name)))
            plane.SetWindowLevel(float(window), float(level))
            plane.SetResliceInterpolateToLinear()
            plane.DisplayTextOff()
            plane.RestrictPlaneToVolumeOn()
            plane.TextureInterpolateOn()
            plane.GetPlaneProperty().SetColor(*VIEW_COLORS[view_name])
            plane.GetPlaneProperty().SetOpacity(0.28)
            plane.GetPlaneProperty().SetLineWidth(1.0)
            try:
                plane.GetTexturePlaneProperty().SetOpacity(0.28)
            except Exception:
                pass
            plane.SetPriority(-1.0)
            plane.SetEnabled(True)
            plane.InteractionOff()

            self.slice_planes[view_name] = plane
            self._active_slice_planes.append(plane)

        self._reset_3d_camera()

    def _default_3d_camera_vectors(self):
        """Choose default 3D camera direction and up vector for the loaded CT.

        Preclinical small-animal scans are typically acquired prone (belly down
        on -Y, dorsal spine on +Y in canonical LPS), so checking the Y offset
        between high-HU bone (>300 HU) and soft tissue (-300..250 HU) puts the
        dorsal spine on top with the right flank facing the camera. Tiny
        synthetic volumes and clinical human-scale scans keep the standard
        anterior-up oblique view.
        """
        img = getattr(self, "image", None)
        if img is None:
            return _DEFAULT_3D_VIEW_DIR, _DEFAULT_3D_VIEW_UP
        dims = tuple(int(d) for d in img.GetDimensions())
        sp = tuple(abs(float(s)) for s in img.GetSpacing())
        span_x = max(dims[0] - 1, 0) * sp[0]
        span_y = max(dims[1] - 1, 0) * sp[1]
        span_z = max(dims[2] - 1, 0) * sp[2]
        if min(dims) < 32 or span_z < 35.0 or max(span_x, span_y) > 160.0:
            return _DEFAULT_3D_VIEW_DIR, _DEFAULT_3D_VIEW_UP

        scalars = img.GetPointData().GetScalars() if img.GetPointData() else None
        if scalars is None:
            return _PRONE_MOUSE_3D_VIEW_DIR, _PRONE_MOUSE_3D_VIEW_UP

        from vtkmodules.util.numpy_support import vtk_to_numpy

        arr = vtk_to_numpy(scalars).reshape(dims[2], dims[1], dims[0])
        step = max(1, int(max(dims) // 160))
        sub = arr[::step, ::step, ::step]
        soft_y = np.where((sub >= -300.0) & (sub <= 250.0))[1]
        bone_y = np.where(sub > 300.0)[1]
        if bone_y.size > 0 and soft_y.size > 0 and float(np.mean(bone_y)) < float(np.mean(soft_y)):
            return (-0.74, -0.36, 0.56), (0.0, -1.0, 0.0)
        return _PRONE_MOUSE_3D_VIEW_DIR, _PRONE_MOUSE_3D_VIEW_UP

    def _reset_3d_camera(self):
        """Frame the 3D viewport from an oblique right-side angle, dorsal-up
        for preclinical prone scans and anterior-up for clinical/synthetic scans."""
        if not hasattr(self, "ren_3d") or self.ren_3d is None:
            return
        cam = self.ren_3d.GetActiveCamera()
        focal = (
            self.image.GetCenter()
            if getattr(self, "image", None) is not None
            else cam.GetFocalPoint()
        )
        fx, fy, fz = (float(c) for c in focal)
        view_dir, view_up = self._default_3d_camera_vectors()
        vec = np.asarray(view_dir, dtype=float)
        vec /= max(float(np.linalg.norm(vec)), 1e-9)
        cam.SetFocalPoint(fx, fy, fz)
        cam.SetPosition(
            float(fx + vec[0] * 100.0),
            float(fy + vec[1] * 100.0),
            float(fz + vec[2] * 100.0),
        )
        cam.SetViewUp(*(float(c) for c in view_up))
        self.ren_3d.ResetCamera()
        cam.OrthogonalizeViewUp()
        self.ren_3d.ResetCameraClippingRange()

    def _sync_slice_plane(self, view_name):
        plane = self.slice_planes.get(view_name)
        d = self.views.get(view_name)
        if plane is None or d is None:
            return
        plane.SetPlaneOrientation(int(d["axis"]))
        plane.SetSliceIndex(int(self._slice_index_for_view(view_name)))

    def _sync_slice_planes(self):
        for view_name in self.slice_planes:
            self._sync_slice_plane(view_name)

    def _set_slice_plane_window_level(self, level, window):
        """Update 3D slice-plane LUT ranges directly without triggering
        vtkImagePlaneWidget::SetWindowLevel's internal Interactor->Render()."""
        lo = float(level) - float(window) / 2.0
        hi = float(level) + float(window) / 2.0
        for plane in self.slice_planes.values():
            lut = plane.GetLookupTable()
            if lut is not None:
                lut.SetTableRange(lo, hi)
                lut.Build()
            else:
                plane.SetWindowLevel(float(window), float(level))

    def _after_slice_change(self, view_name, idx):
        """Sync UI controls, rulers, 3D plane, crosshairs, overlays, and clipping."""
        d = self.views[view_name]
        d["reslice"].Update()
        d["outline_source"].SetBounds(d["image_actor"].GetBounds())
        d["slice_actor"].SetInput(f'Slice {idx + 1} / {d["total"]}')

        slider = self._slider_for_view(view_name)
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(int(idx))
            slider.blockSignals(False)
        self._sync_ovl_slice(view_name, int(idx))

        bounds = d["reslice"].GetOutput().GetBounds()
        utils.update_rulers(d["bottom_axis"], d["left_axis"], bounds)
        self._sync_slice_plane(view_name)
        self._update_crosshairs()
        self._update_rt_overlays(view_name)
        self._update_ref_point_marker_visibility()
        self._update_rcf_visibility()
        self._reset_mpr_clipping(d["renderer"])
        if hasattr(self, "ren_3d"):
            self.ren_3d.ResetCameraClippingRange()

    def _step_slice(self, renderer, delta):
        view = {
            self.ren_axial: "Axial",
            self.ren_coronal: "Coronal",
            self.ren_sagittal: "Sagittal",
        }.get(renderer)
        if view is None or view not in self.views or not self.image:
            return
        d = self.views[view]
        origin = [float(v) for v in d["reslice"].GetResliceAxesOrigin()]
        normal = d["n_img"]
        spacing = d["spacing"]
        if spacing <= 0:
            return

        proj = utils.dot(origin, normal)
        new_proj = proj + spacing * delta
        if new_proj < d["bounds_min"]:
            new_proj = d["bounds_min"]
            delta = (new_proj - proj) / spacing
        elif new_proj > d["bounds_max"]:
            new_proj = d["bounds_max"]
            delta = (new_proj - proj) / spacing

        if abs(delta) < 1e-9:
            return

        for i in range(3):
            origin[i] = float(origin[i] + normal[i] * spacing * delta)

        axis = int(d["axis"])
        img_origin = self.image.GetOrigin()
        img_spacing = self.image.GetSpacing()
        idx = int(round((origin[axis] - img_origin[axis]) / img_spacing[axis]))
        idx = max(0, min(d["total"] - 1, idx))

        with self._batch_render():
            d["reslice"].SetResliceAxesOrigin(*origin)
            self._after_slice_change(view, idx)
            self._render()

    # ------------------------------------------------------------------
    # Sidebar handlers
    # ------------------------------------------------------------------

    def _apply_preset(self, level, window):
        if not self.views:
            return
        level, window = float(level), max(1.0, float(window))
        lo, hi = level - window / 2.0, level + window / 2.0
        with self._batch_render():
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
            self._render()
        self.app.statusBar().showMessage(
            f"Window/Level: WL {level:g} HU, WW {window:g} HU",
            4000,
        )

    def _on_reset_windowing(self):
        if not self.image:
            return
        lo, hi = self.image.GetScalarRange()
        self._apply_preset((lo + hi) / 2.0, max(1.0, hi - lo))

    def _on_flip(self, axis):
        if not self.image:
            return
        if axis == "X":
            self.F = [-v for v in self.F]
        elif axis == "Y":
            self.G = [-v for v in self.G]
        elif axis == "Z":
            self.N = [-v for v in self.N]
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
        self._update_mpr_orientations()
        self._update_orient_label()

    def _on_toggle_rulers(self):
        if not self.views:
            return
        self.show_rulers = bool(not self.show_rulers)
        with self._batch_render():
            for view in self.views.values():
                view["bottom_axis"].SetVisibility(bool(self.show_rulers))
                view["left_axis"].SetVisibility(bool(self.show_rulers))
            self._render()
        self.app.statusBar().showMessage(
            f"Rulers (mm): {'On' if self.show_rulers else 'Off'}",
            4000,
        )

    def _update_orient_label(self):
        def fmt(v):
            r = round(float(v), 1)
            return 0.0 if r == 0.0 else r

        f = [fmt(v) for v in self.F]
        g = [fmt(v) for v in self.G]
        n = [fmt(v) for v in self.N]
        self.orient_label.setText(f"F={f}\nG={g}\nN={n}")

    # ------------------------------------------------------------------
    # W/L + slice sliders
    # ------------------------------------------------------------------

    def _on_wl_sliders_changed(self):
        self._apply_preset(
            self.wl_level_slider.value(),
            self.wl_window_slider.value(),
        )

    def _init_slice_sliders(self):
        dims = self.image.GetDimensions()
        default_axes = {"Axial": 2, "Coronal": 1, "Sagittal": 0}
        for view_name, default_axis in default_axes.items():
            d = self.views.get(view_name)
            axis = int(d["axis"]) if d and "axis" in d else default_axis
            dim = max(1, int(dims[axis]))
            mid = (
                self._slice_index_for_view(view_name)
                if d is not None
                else max(0, dim // 2)
            )
            slider = self._slider_for_view(view_name)
            if slider is not None:
                slider.blockSignals(True)
                slider.setRange(0, max(0, dim - 1))
                slider.setValue(mid)
                slider.setEnabled(True)
                slider.blockSignals(False)
            self._sync_ovl_slice(view_name, mid, total=dim)

    def _sync_ovl_slice(self, view_name, index, total=None):
        """Keep overlay slider (0-indexed) and spinbox (1-indexed) in sync."""
        if not hasattr(self, "_ovl_sliders"):
            return
        idx = int(index)
        sl = self._ovl_sliders.get(view_name)
        sp = self._ovl_spinboxes.get(view_name)
        if sl is not None:
            sl.blockSignals(True)
            if total is not None:
                sl.setRange(0, max(0, int(total) - 1))
                sl.setEnabled(True)
            sl.setValue(idx)
            sl.blockSignals(False)
        if sp is not None:
            sp.blockSignals(True)
            if total is not None:
                sp.setRange(1, max(1, int(total)))
                sp.setEnabled(True)
            sp.setValue(idx + 1)
            sp.blockSignals(False)

    def _on_ovl_slice_slider(self, view_name, index):
        self._on_slice_slider(view_name, int(index))

    def _on_ovl_slice_spinbox(self, view_name, value):
        self._on_slice_slider(view_name, int(value) - 1)

    def _on_slice_slider(self, view_name, index):
        if not self.image or view_name not in self.views:
            return
        d = self.views[view_name]
        idx = max(0, min(int(d["total"]) - 1, int(index)))
        axis = int(d["axis"])
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        new_origin = [float(v) for v in d["reslice"].GetResliceAxesOrigin()]
        new_origin[axis] = float(origin[axis] + idx * spacing[axis])

        with self._batch_render():
            d["reslice"].SetResliceAxesOrigin(*new_origin)
            self._after_slice_change(view_name, idx)
            self._render()

    def _slider_for_view(self, view_name):
        return {
            "Axial": self.slice_axial,
            "Coronal": self.slice_coronal,
            "Sagittal": self.slice_sagittal,
        }.get(view_name)

    # ------------------------------------------------------------------
    # Crosshairs
    # ------------------------------------------------------------------

    def _init_crosshairs(self):
        crosshair_colors = {
            "Axial":    {"h": VIEW_COLORS["Coronal"], "v": VIEW_COLORS["Sagittal"]},
            "Coronal":  {"h": VIEW_COLORS["Axial"],   "v": VIEW_COLORS["Sagittal"]},
            "Sagittal": {"h": VIEW_COLORS["Axial"],   "v": VIEW_COLORS["Coronal"]},
        }
        for name, d in self.views.items():
            for which in ("h", "v"):
                key = f"crosshair_{which}"
                if key in d:
                    d["renderer"].RemoveActor(d[key][1])
                src = vtk.vtkLineSource()
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(src.GetOutputPort())
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetColor(*crosshair_colors[name][which])
                actor.GetProperty().SetLineWidth(1.0)
                actor.GetProperty().SetOpacity(0.50)
                actor.PickableOff()
                d["renderer"].AddActor(actor)
                d[key] = (src, actor)

    def _update_crosshairs(self):
        if not self.image or len(self.views) < 3:
            return
        if any("dc" not in self.views.get(v, {}) for v in ("Axial", "Coronal", "Sagittal")):
            return

        # Solve for the 3D world intersection of the 3 MPR planes so crosshairs
        # remain exact across arbitrary flips and 90-degree rotations.
        normals = []
        rhs = []
        for v in ("Axial", "Coronal", "Sagittal"):
            dv = self.views[v]
            n = dv["n_img"]
            orig = dv["reslice"].GetResliceAxesOrigin()
            normals.append(n)
            rhs.append(utils.dot(orig, n))
        try:
            pt_world = np.linalg.solve(
                np.asarray(normals, dtype=float),
                np.asarray(rhs, dtype=float),
            )
        except np.linalg.LinAlgError:
            pt_world = np.asarray(self.image.GetCenter(), dtype=float)

        for d in self.views.values():
            if "crosshair_h" not in d:
                continue
            bounds = d["image_actor"].GetBounds()
            bx0, bx1, by0, by1 = (float(bounds[i]) for i in range(4))
            orig = np.asarray(d["reslice"].GetResliceAxesOrigin(), dtype=float)
            delta = pt_world - orig
            r_img = np.asarray(d["dc"][0:3], dtype=float)
            u_img = np.asarray(d["dc"][3:6], dtype=float)
            cx = float(np.dot(delta, r_img))
            cy = float(np.dot(delta, u_img))

            d["crosshair_h"][0].SetPoint1(bx0, cy, _CROSSHAIR_Z)
            d["crosshair_h"][0].SetPoint2(bx1, cy, _CROSSHAIR_Z)
            d["crosshair_v"][0].SetPoint1(cx, by0, _CROSSHAIR_Z)
            d["crosshair_v"][0].SetPoint2(cx, by1, _CROSSHAIR_Z)
            self._reset_mpr_clipping(d["renderer"])

    # ------------------------------------------------------------------
    # 3D surface (threaded FlyingEdges3D, lazy when opacity == 0)
    # ------------------------------------------------------------------

    def _setup_3d_surface(self):
        if hasattr(self, "_iso_timer"):
            self._iso_timer.stop()
        try:
            self.surface_filter = vtk.vtkFlyingEdges3D()
        except AttributeError:
            self.surface_filter = vtk.vtkMarchingCubes()
        self.surface_filter.SetInputData(self.image)
        self.surface_filter.ComputeNormalsOn()
        if hasattr(self.surface_filter, "ComputeScalarsOff"):
            self.surface_filter.ComputeScalarsOff()
        if hasattr(self.surface_filter, "ComputeGradientsOff"):
            self.surface_filter.ComputeGradientsOff()
        if hasattr(self.surface_filter, "InterpolateAttributesOff"):
            self.surface_filter.InterpolateAttributesOff()

        opacity = float(self.opacity_3d_slider.value()) / 100.0
        iso_val = float(self.iso_slider.value())
        if opacity > 0.0:
            self.surface_filter.SetValue(0, iso_val)
            self._surface_iso_dirty = False
        else:
            self._surface_iso_dirty = True

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self.surface_filter.GetOutputPort())
        mapper.ScalarVisibilityOff()

        self.surface_actor = vtk.vtkActor()
        self.surface_actor.SetMapper(mapper)
        self.surface_actor.GetProperty().SetColor(0.88, 0.87, 0.83)
        self.surface_actor.GetProperty().SetOpacity(opacity)
        self.surface_actor.SetVisibility(bool(opacity > 0.0))
        self.surface_actor.PickableOff()
        self.ren_3d.AddActor(self.surface_actor)

    def _flush_iso_surface(self):
        if getattr(self, "_cleaned_up", False) or not hasattr(self, "surface_filter"):
            return
        if self.opacity_3d_slider.value() <= 0 or not self.surface_actor.GetVisibility():
            self._surface_iso_dirty = True
            return
        self._surface_iso_dirty = False
        self.surface_filter.SetValue(0, float(self.iso_slider.value()))
        self.ren_3d.ResetCameraClippingRange()
        self._render()

    def _on_iso_changed(self, _value):
        if not hasattr(self, "surface_filter"):
            return
        if self.opacity_3d_slider.value() <= 0 or not self.surface_actor.GetVisibility():
            self._surface_iso_dirty = True
            return
        if self.iso_slider.isSliderDown():
            if not self._iso_timer.isActive():
                self._iso_timer.start()
        else:
            self._flush_iso_surface()

    def _on_3d_opacity_changed(self, value):
        if not hasattr(self, "surface_actor"):
            return
        opacity = float(value) / 100.0
        if opacity <= 0.0:
            self.surface_actor.GetProperty().SetOpacity(0.0)
            self.surface_actor.SetVisibility(False)
        else:
            if getattr(self, "_surface_iso_dirty", False):
                self.surface_filter.SetValue(0, float(self.iso_slider.value()))
                self._surface_iso_dirty = False
            self.surface_actor.GetProperty().SetOpacity(opacity)
            self.surface_actor.SetVisibility(True)
            self.ren_3d.ResetCameraClippingRange()
        self._render()

    # ------------------------------------------------------------------
    # Renderer lookup helpers
    # ------------------------------------------------------------------

    @property
    def _ren_map(self):
        return {
            "Axial": self.ren_axial,
            "Coronal": self.ren_coronal,
            "Sagittal": self.ren_sagittal,
        }

    def _all_renderers(self):
        """The 3 MPR renderers + the 3D renderer."""
        return [
            self.views[v]["renderer"] for v in ("Axial", "Coronal", "Sagittal")
            if v in self.views
        ] + [self.ren_3d]
