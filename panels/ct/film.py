"""Film: RCF film image overlay on the Coronal view, registered by hand."""

import os

import numpy as np
import vtk
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
)
from vtkmodules.util.numpy_support import numpy_to_vtk

from panels.base import NoScrollDoubleSpinBox


class FilmMixin:
    # Sub-voxel +Z nudge (cameras look down -Z) so the film composites above
    # the other 2D props, which are all coplanar at z=0.
    RCF_DEPTH_OFFSET_MM = 0.05

    def _build_film_section(self, sb):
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

    @staticmethod
    def _spin_row(label, spinbox):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        row.addWidget(spinbox)
        return row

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
