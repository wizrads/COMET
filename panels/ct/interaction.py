"""Interaction: mouse and keyboard handlers, coordinate readout, zoom."""

import vtk

import utils
from panels.ct.views import WINDOWING_PRESETS, PRESET_KEYS


class InteractionMixin:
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
