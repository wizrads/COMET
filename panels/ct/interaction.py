"""Interaction: mouse and keyboard handlers, coordinate readout, pan/zoom."""

import math

import numpy as np
import vtk

import utils
from panels.ct.views import PRESET_KEYS, WINDOWING_PRESETS
from panels.profile_window import ProfileWindow
from panels.uncertainty import sample_ct_line_profile

_MIN_PARALLEL_SCALE = 0.5
_MAX_PARALLEL_SCALE = 5000.0
_MIN_3D_DISTANCE = 1.0
_MAX_3D_DISTANCE = 20000.0


class InteractionMixin:
    # ------------------------------------------------------------------
    # Viewport & camera helpers
    # ------------------------------------------------------------------

    def _abort_event(self, event):
        tag = self._obs_tags.get(event)
        if tag is None:
            return
        cmd = self.iren.GetCommand(tag)
        if cmd is not None:
            cmd.AbortFlagOn()

    def _renderer_at(self, x_px, y_px):
        """Return the renderer whose viewport contains physical pixel (x_px, y_px),
        or None when the event lands in a slice-bar strip or outside the window."""
        rw_w, rw_h = self.render_window.GetSize()
        if rw_w > 0 and rw_h > 0:
            if x_px < 0 or x_px >= rw_w or y_px < 0 or y_px >= rw_h:
                return None
            nx = x_px / rw_w
            ny = y_px / rw_h
            for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal, self.ren_3d):
                xmin, ymin, xmax, ymax = ren.GetViewport()
                if xmin <= nx <= xmax and ymin <= ny <= ymax:
                    return ren
            return None
        return self.iren.FindPokedRenderer(int(x_px), int(y_px))

    def _view_name_for_renderer(self, renderer):
        return {
            self.ren_axial: "Axial",
            self.ren_coronal: "Coronal",
            self.ren_sagittal: "Sagittal",
        }.get(renderer)

    def _pan_mpr_camera(self, renderer, dx_px, dy_px):
        rw_w, rw_h = self.render_window.GetSize()
        _xmin, ymin, _xmax, ymax = renderer.GetViewport()
        vp_h_px = max(1.0, (ymax - ymin) * max(1, rw_h))

        cam = renderer.GetActiveCamera()
        mm_per_px = (2.0 * float(cam.GetParallelScale())) / vp_h_px

        u = np.asarray(cam.GetViewUp(), dtype=float)
        d_vec = np.asarray(cam.GetDirectionOfProjection(), dtype=float)
        r = np.cross(d_vec, u)
        r_norm = float(np.linalg.norm(r))
        u_norm = float(np.linalg.norm(u))
        if r_norm > 1e-9:
            r /= r_norm
        if u_norm > 1e-9:
            u /= u_norm

        shift = (-dx_px * mm_per_px) * r + (-dy_px * mm_per_px) * u
        pos = np.asarray(cam.GetPosition(), dtype=float) + shift
        fp = np.asarray(cam.GetFocalPoint(), dtype=float) + shift
        cam.SetPosition(*(float(v) for v in pos))
        cam.SetFocalPoint(*(float(v) for v in fp))
        self._reset_mpr_clipping(renderer)

    def _zoom_mpr_camera(self, renderer, factor):
        if factor <= 0.0 or not math.isfinite(factor):
            return
        cam = renderer.GetActiveCamera()
        scale = float(cam.GetParallelScale()) / float(factor)
        scale = max(_MIN_PARALLEL_SCALE, min(_MAX_PARALLEL_SCALE, scale))
        cam.SetParallelScale(float(scale))
        self._reset_mpr_clipping(renderer)

    def _dolly_3d_camera(self, factor):
        if factor <= 0.0 or not math.isfinite(factor):
            return
        cam = self.ren_3d.GetActiveCamera()
        fp = np.asarray(cam.GetFocalPoint(), dtype=float)
        pos = np.asarray(cam.GetPosition(), dtype=float)
        vec = pos - fp
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            return
        new_dist = max(_MIN_3D_DISTANCE, min(_MAX_3D_DISTANCE, dist / float(factor)))
        new_pos = fp + vec * (new_dist / dist)
        cam.SetPosition(*(float(v) for v in new_pos))
        self.ren_3d.ResetCameraClippingRange()

    def _pan_3d_camera(self, dx_px, dy_px):
        _rw_w, rw_h = self.render_window.GetSize()
        _xmin, ymin, _xmax, ymax = self.ren_3d.GetViewport()
        vp_h_px = max(1.0, (ymax - ymin) * max(1, rw_h))

        cam = self.ren_3d.GetActiveCamera()
        dist = float(cam.GetDistance())
        angle_rad = math.radians(max(1.0, float(cam.GetViewAngle())))
        mm_per_px = (2.0 * dist * math.tan(0.5 * angle_rad)) / vp_h_px

        u = np.asarray(cam.GetViewUp(), dtype=float)
        d_vec = np.asarray(cam.GetDirectionOfProjection(), dtype=float)
        r = np.cross(d_vec, u)
        r_norm = float(np.linalg.norm(r))
        u_norm = float(np.linalg.norm(u))
        if r_norm > 1e-9:
            r /= r_norm
        if u_norm > 1e-9:
            u /= u_norm

        shift = (-dx_px * mm_per_px) * r + (-dy_px * mm_per_px) * u
        pos = np.asarray(cam.GetPosition(), dtype=float) + shift
        fp = np.asarray(cam.GetFocalPoint(), dtype=float) + shift
        cam.SetPosition(*(float(v) for v in pos))
        cam.SetFocalPoint(*(float(v) for v in fp))
        self.ren_3d.ResetCameraClippingRange()

    # ------------------------------------------------------------------
    # VTK interaction callbacks
    # ------------------------------------------------------------------

    def _on_button_press(self, _obj, event):
        x, y = (int(v) for v in self.iren.GetEventPosition())
        ren = self._renderer_at(x, y)
        self._drag_renderer = ren
        self._last_xy = (x, y)
        self._drag_left = False
        self._drag_right = False
        self._drag_middle = False

        if ren is None:
            self._abort_event(event)
            return

        if "Left" in event:
            if ren is not self.ren_3d:
                if (
                    getattr(self, "contour_draw_btn", None) is not None
                    and self.contour_draw_btn.isChecked()
                    and self._contour_begin_stroke(x, y, ren)
                ):
                    self._drag_left = True
                    self._abort_event(event)
                    return
                if (
                    getattr(self, "ref_point_btn", None) is not None
                    and self.ref_point_btn.isChecked()
                ):
                    self._capture_ref_point(x, y, ren)
                    self._abort_event(event)
                    return
                if (
                    bool(self.iren.GetShiftKey())
                    and (self.image is not None or getattr(self, "_dose_raw", None) is not None)
                    and self._profile_begin_drag(x, y, ren)
                ):
                    self._drag_left = True
                    self._abort_event(event)
                    return
            self._drag_left = True
        elif "Right" in event:
            self._drag_right = True
        elif "Middle" in event:
            self._drag_middle = True

        if ren is self.ren_3d and (self._drag_left or self._drag_right or self._drag_middle):
            self.render_window.SetDesiredUpdateRate(float(self.iren.GetDesiredUpdateRate()))

        self._abort_event(event)

    def _on_button_release(self, _obj, event):
        was_3d = (
            self._drag_renderer is self.ren_3d
            and (self._drag_left or self._drag_right or self._drag_middle)
        )

        if "Left" in event and self._contour_stroke is not None:
            self._contour_finish_stroke()
            self._drag_left = False
            self._drag_renderer = None
            self._abort_event(event)
            return

        if "Left" in event and getattr(self, "_profile_drag", None) is not None:
            self._profile_finish_drag(int(self.iren.GetEventPosition()[0]), int(self.iren.GetEventPosition()[1]))
            self._drag_left = False
            self._drag_renderer = None
            self._abort_event(event)
            return

        if "Left" in event:
            self._drag_left = False
        elif "Right" in event:
            self._drag_right = False
        elif "Middle" in event:
            self._drag_middle = False

        if not (self._drag_left or self._drag_right or self._drag_middle):
            self._drag_renderer = None
            if was_3d:
                self.render_window.SetDesiredUpdateRate(
                    float(self.iren.GetStillUpdateRate())
                )
                self._render()

        self._abort_event(event)

    def _on_mouse_move(self, _obj, event):
        x, y = (int(v) for v in self.iren.GetEventPosition())

        if self._contour_stroke is not None:
            if self._drag_left:
                self._contour_extend_stroke(x, y)
                self._abort_event(event)
                return
            self._contour_finish_stroke()

        if getattr(self, "_profile_drag", None) is not None:
            if self._drag_left:
                self._profile_extend_drag(x, y)
                self._abort_event(event)
                return
            self._profile_cancel_drag()

        with self._batch_render():
            if self._drag_renderer is not None and (
                self._drag_left or self._drag_right or self._drag_middle
            ):
                lx, ly = self._last_xy
                dx, dy = x - lx, y - ly
                self._last_xy = (x, y)
                if dx != 0 or dy != 0:
                    if self._drag_renderer is self.ren_3d:
                        cam = self.ren_3d.GetActiveCamera()
                        if self._drag_left:
                            cam.Azimuth(float(-dx * 0.3))
                            cam.Elevation(float(-dy * 0.3))
                            cam.OrthogonalizeViewUp()
                            self.ren_3d.ResetCameraClippingRange()
                        elif self._drag_middle:
                            self._pan_3d_camera(dx, dy)
                        elif self._drag_right:
                            self._dolly_3d_camera(math.exp(dy * 0.005))
                        self._render()
                    elif self.image and self.views:
                        if self._drag_left or self._drag_middle:
                            self._pan_mpr_camera(self._drag_renderer, dx, dy)
                            self._render()
                        elif self._drag_right:
                            self._zoom_mpr_camera(
                                self._drag_renderer, math.exp(dy * 0.005)
                            )
                            self._render()
                self._abort_event(event)
                return

            self._last_xy = (x, y)
            if self.image and self.views:
                ren = self._renderer_at(x, y)
                active_view = self._view_name_for_renderer(ren)
                for v_name, d in self.views.items():
                    if v_name == active_view:
                        continue
                    ca = d.get("coord_actor")
                    if ca is not None and ca.GetInput():
                        ca.SetInput("")
                        self._render()
                if active_view and active_view in self.views:
                    self._update_coord_display(active_view, x, y, ren)

    def _update_coord_display(self, view_name, x_px, y_px, renderer):
        """Project physical pixel coords onto the MPR slice plane without GPU
        Z-buffer stalls, bounds-check against the CT volume, and show LPS + HU."""
        d = self.views.get(view_name)
        if d is None or not self.image:
            return
        coord_actor = d.get("coord_actor")
        if coord_actor is None:
            return

        renderer.SetDisplayPoint(float(x_px), float(y_px), 0.0)
        renderer.DisplayToWorld()
        wp = renderer.GetWorldPoint()
        w = wp[3] if wp[3] != 0.0 else 1.0
        out_x, out_y = wp[0] / w, wp[1] / w

        axes = d["reslice"].GetResliceAxes()
        if axes is not None:
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint([out_x, out_y, 0.0, 1.0], lps_h)
            lps = (lps_h[0], lps_h[1], lps_h[2])
        else:
            lps = (out_x, out_y, 0.0)

        sp = self.image.GetSpacing()
        ori = self.image.GetOrigin()
        dims = self.image.GetDimensions()
        ix = int(round((lps[0] - ori[0]) / sp[0])) if sp[0] else -1
        iy = int(round((lps[1] - ori[1]) / sp[1])) if sp[1] else -1
        iz = int(round((lps[2] - ori[2]) / sp[2])) if sp[2] else -1

        if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
            hu = self.image.GetScalarComponentAsDouble(ix, iy, iz, 0)
            text = f"L:{lps[0]:.1f}  P:{lps[1]:.1f}  S:{lps[2]:.1f} mm  HU:{hu:.0f}"
        else:
            text = ""

        if coord_actor.GetInput() != text:
            coord_actor.SetInput(text)
            self._render()

    def _on_interaction_end(self, _obj, _event):
        pass

    def _on_scroll_forward(self, _obj, event):
        self._handle_scroll(event, +1, 1.15)

    def _on_scroll_backward(self, _obj, event):
        self._handle_scroll(event, -1, 1.0 / 1.15)

    def _handle_scroll(self, event, slice_delta, dolly_factor):
        if not self.image:
            return
        x, y = (int(v) for v in self.iren.GetEventPosition())
        ren = self._renderer_at(x, y)
        if ren is None:
            self._abort_event(event)
            return
        shift_held = bool(self.iren.GetShiftKey())

        if ren is self.ren_3d:
            self._dolly_3d_camera(dolly_factor)
            self._render()
        elif shift_held:
            self._zoom_mpr_camera(ren, dolly_factor)
            self._render()
        else:
            self._step_slice(ren, slice_delta)
        self._abort_event(event)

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
            if self.image:
                utils.save_nifti(
                    self.image, self.F, self.G, self.N, "reoriented_scan.nii.gz"
                )
                self.app.statusBar().showMessage(
                    "Exported CT (NIfTI): reoriented_scan.nii.gz",
                    4000,
                )
        elif key == "d":
            if self.image:
                utils.save_dicom(
                    self.image, self.F, self.G, self.N, "dicom_export", self.reader,
                    dicom_series_path=self.dicom_series_path,
                )
                self.app.statusBar().showMessage("Exported CT (DICOM): dicom_export/", 4000)
        elif key == "Escape" and (
            self._contour_stroke is not None
            or (
                getattr(self, "contour_draw_btn", None) is not None
                and self.contour_draw_btn.isChecked()
            )
        ):
            self._contour_cancel_stroke()
            self.contour_draw_btn.setChecked(False)
        elif (
            key == "Escape"
            and getattr(self, "ref_point_btn", None) is not None
            and self.ref_point_btn.isChecked()
        ):
            self.ref_point_btn.setChecked(False)
        elif key == "Escape" and self.app.isFullScreen():
            self.app.toggle_fullscreen()
        elif key in ("q", "Q", "Escape"):
            self.app.close()

    # ------------------------------------------------------------------
    # Toolbar actions (zoom, fit)
    # ------------------------------------------------------------------

    def _on_zoom_in(self):
        if not self.views:
            return
        with self._batch_render():
            for d in self.views.values():
                self._zoom_mpr_camera(d["renderer"], 1.2)
            self._render()

    def _on_zoom_out(self):
        if not self.views:
            return
        with self._batch_render():
            for d in self.views.values():
                self._zoom_mpr_camera(d["renderer"], 1.0 / 1.2)
            self._render()

    def _on_reset_camera_all(self):
        if not self.views:
            return
        with self._batch_render():
            for d in self.views.values():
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
            self._reset_3d_camera()
            self._render()

    # ------------------------------------------------------------------
    # 1D Line Profile sampling & interactive MPR Shift-drag tool
    # ------------------------------------------------------------------

    def _display_to_mpr_plane(self, view_name, x_px, y_px, renderer):
        d = self.views.get(view_name)
        if d is None:
            return None, None
        renderer.SetDisplayPoint(float(x_px), float(y_px), 0.0)
        renderer.DisplayToWorld()
        wp = renderer.GetWorldPoint()
        w = wp[3] if wp[3] != 0.0 else 1.0
        out_x, out_y = float(wp[0] / w), float(wp[1] / w)
        axes = d["reslice"].GetResliceAxes()
        if axes is not None:
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint([out_x, out_y, 0.0, 1.0], lps_h)
            lps = (float(lps_h[0]), float(lps_h[1]), float(lps_h[2]))
        else:
            lps = (out_x, out_y, 0.0)
        return (out_x, out_y), lps

    def _profile_begin_drag(self, x_px, y_px, renderer):
        view_name = self._view_name_for_renderer(renderer)
        if not view_name or view_name not in self.views:
            return False
        xy0, lps0 = self._display_to_mpr_plane(view_name, x_px, y_px, renderer)
        if xy0 is None or lps0 is None:
            return False

        line_src = vtk.vtkLineSource()
        line_src.SetPoint1(xy0[0], xy0[1], 0.12)
        line_src.SetPoint2(xy0[0], xy0[1], 0.12)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(line_src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.20, 0.78, 1.00)
        actor.GetProperty().SetLineWidth(2.0)
        actor.PickableOff()
        actor.UseBoundsOff()
        renderer.AddActor(actor)

        self._profile_drag = {
            "view": view_name,
            "renderer": renderer,
            "p0": lps0,
            "p1": lps0,
            "line_src": line_src,
            "actor": actor,
        }
        return True

    def _profile_extend_drag(self, x_px, y_px):
        drag = getattr(self, "_profile_drag", None)
        if drag is None:
            return
        xy1, lps1 = self._display_to_mpr_plane(drag["view"], x_px, y_px, drag["renderer"])
        if xy1 is None or lps1 is None:
            return
        drag["p1"] = lps1
        drag["line_src"].SetPoint2(xy1[0], xy1[1], 0.12)
        self._render()

    def _profile_cancel_drag(self):
        drag = getattr(self, "_profile_drag", None)
        if drag is None:
            return
        drag["renderer"].RemoveActor(drag["actor"])
        self._profile_drag = None
        self._render()

    def _profile_finish_drag(self, x_px, y_px):
        drag = getattr(self, "_profile_drag", None)
        if drag is None:
            return
        self._profile_extend_drag(x_px, y_px)
        view_name = drag["view"]
        p0, p1 = drag["p0"], drag["p1"]
        self._profile_cancel_drag()
        if float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) >= 0.5:
            self._open_profile_window(view_name, p0, p1)

    def _sample_profile(self, view_name, p0, p1=None, n_samples=None):
        """Sample CT HU, scaled Dose (or Dose Rate), and scaled ``dose_sigma`` along a 3D line."""
        if p1 is None and not isinstance(view_name, str):
            p0, p1 = view_name, p0
            view_name = "Axial"
        return sample_ct_line_profile(self, str(view_name), p0, p1, n_samples=n_samples)

    def _open_profile_window(self, view_name, p0, p1=None, n_samples=None):
        """Sample a 3D line profile on ``view_name`` and display it in ``ProfileWindow``."""
        profile = self._sample_profile(view_name, p0, p1, n_samples=n_samples)
        win = ProfileWindow(self, profile)
        wins = [w for w in getattr(self, "_profile_windows", []) if w.isVisible()]
        wins.append(win)
        self._profile_windows = wins
        win.show()
        win.raise_()
        return win
