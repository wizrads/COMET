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
from panels.ct.background import busy


class FilmMixin:
    # Sub-voxel +Z nudge (cameras look down -Z) so the film composites above
    # coplanar 2D MPR props at z=0.
    RCF_DEPTH_OFFSET_MM = 0.05

    def _build_film_section(self, sb):
        self.rcf_rgba = getattr(self, "rcf_rgba", None)
        self._gamma_window = getattr(self, "_gamma_window", None)

        body, rcf = self._collapsible_section("RCF Film Overlay", sb)
        body._section_btn.setToolTip(
            "Register a scanned radiochromic film to the Coronal CT/dose plane "
            "for relative spatial comparison (film colors are not converted to Gy)."
        )

        self.rcf_load_btn = QPushButton("Load Film Image…")
        self.rcf_load_btn.setToolTip("Load a scanned film image (.png, .tif, .jpg, .bmp).")
        self.rcf_load_btn.clicked.connect(self._on_load_rcf_image)
        rcf.addWidget(self.rcf_load_btn)
        self._load_buttons.append(self.rcf_load_btn)

        self.rcf_file_lbl = QLabel("No film loaded")
        self.rcf_file_lbl.setWordWrap(True)
        self.rcf_file_lbl.setObjectName("mutedLabel")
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
        self.rcf_pixel_size_spin.setSingleStep(0.005)
        self.rcf_pixel_size_spin.setSuffix(" mm/px")
        self.rcf_pixel_size_spin.setValue(0.1)
        self.rcf_pixel_size_spin.setToolTip(
            "Scanner pixel pitch (25.4 / DPI): 300 DPI = 0.0847, "
            "600 DPI = 0.0423, 1200 DPI = 0.0212 mm/px."
        )
        self.rcf_pixel_size_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Pixel size:", self.rcf_pixel_size_spin))

        self.rcf_offset_x_spin = NoScrollDoubleSpinBox()
        self.rcf_offset_x_spin.setRange(-1000.0, 1000.0)
        self.rcf_offset_x_spin.setDecimals(2)
        self.rcf_offset_x_spin.setSingleStep(0.1)
        self.rcf_offset_x_spin.setSuffix(" mm")
        self.rcf_offset_x_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Offset X:", self.rcf_offset_x_spin))

        self.rcf_offset_y_spin = NoScrollDoubleSpinBox()
        self.rcf_offset_y_spin.setRange(-1000.0, 1000.0)
        self.rcf_offset_y_spin.setDecimals(2)
        self.rcf_offset_y_spin.setSingleStep(0.1)
        self.rcf_offset_y_spin.setSuffix(" mm")
        self.rcf_offset_y_spin.valueChanged.connect(self._on_rcf_transform_changed)
        rcf.addLayout(self._spin_row("Offset Y:", self.rcf_offset_y_spin))

        self.rcf_rotation_spin = NoScrollDoubleSpinBox()
        self.rcf_rotation_spin.setRange(-180.0, 180.0)
        self.rcf_rotation_spin.setDecimals(2)
        self.rcf_rotation_spin.setSingleStep(0.1)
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

        self.rcf_set_depth_btn = QPushButton("Pin to Current Slice")
        self.rcf_set_depth_btn.setToolTip(
            "Pin the film overlay to the active Coronal slice and CT orientation."
        )
        self.rcf_set_depth_btn.clicked.connect(self._set_rcf_film_depth)
        rcf.addWidget(self.rcf_set_depth_btn)

        self.rcf_go_depth_btn = QPushButton("Go to Film Slice")
        self.rcf_go_depth_btn.setToolTip(
            "Jump the Coronal view to the pinned film slice."
        )
        self.rcf_go_depth_btn.clicked.connect(self._go_to_rcf_film_depth)
        rcf.addWidget(self.rcf_go_depth_btn)

        self.rcf_depth_lbl = QLabel("Film slice: not set")
        self.rcf_depth_lbl.setObjectName("mutedLabel")
        self.rcf_depth_lbl.setWordWrap(True)
        rcf.addWidget(self.rcf_depth_lbl)

        reset_row = QHBoxLayout()
        self.rcf_reset_btn = QPushButton("Reset")
        self.rcf_reset_btn.setToolTip("Reset in-plane film registration parameters.")
        self.rcf_reset_btn.clicked.connect(self._reset_rcf_registration)
        reset_row.addWidget(self.rcf_reset_btn)
        self.rcf_clear_btn = QPushButton("Clear")
        self.rcf_clear_btn.setToolTip("Remove the loaded film overlay.")
        self.rcf_clear_btn.clicked.connect(self._clear_rcf_overlay)
        reset_row.addWidget(self.rcf_clear_btn)
        rcf.addLayout(reset_row)

        self.rcf_gamma_btn = QPushButton("Gamma Analysis…")
        self.rcf_gamma_btn.setToolTip(
            "Compare registered film against the Coronal RT Dose slice using 2D gamma analysis."
        )
        self.rcf_gamma_btn.clicked.connect(self._on_open_rcf_gamma)
        rcf.addWidget(self.rcf_gamma_btn)

        for attr, sig_name in (
            ("dose_scale_spin", "valueChanged"),
            ("_btn_normalize", "clicked"),
            ("slice_coronal", "valueChanged"),
        ):
            w = getattr(self, attr, None)
            sig = getattr(w, sig_name, None) if w is not None else None
            if sig is not None:
                sig.connect(self._refresh_rcf_gamma_window)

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
        if getattr(self, "busy", False):
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image or "Coronal" not in self.views:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Film Image",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)",
        )
        if path:
            self._on_load_rcf_image_path(path)

    @busy("Loading film…")
    def _on_load_rcf_image_path(self, path):
        """Path-based loader — used by the dialog above and by study restore."""
        if not self.image or "Coronal" not in self.views:
            return
        image = QImage(path)
        if image.isNull():
            QMessageBox.critical(self, "Film Load Failed", f"Could not read image:\n{path}")
            return
        image = image.convertToFormat(QImage.Format_RGBA8888)
        width, height = int(image.width()), int(image.height())
        bytes_per_line = int(image.bytesPerLine())
        rgba = np.frombuffer(
            image.constBits(), dtype=np.uint8, count=image.sizeInBytes()
        ).reshape(height, bytes_per_line)[:, : width * 4]
        # QImage rows run top-to-bottom; VTK image Y runs bottom-to-top.
        rgba = np.flipud(rgba.reshape(height, width, 4)).copy()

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

        with self._batch_render():
            self._remove_rcf_actor()
            self.rcf_image_path = str(path)
            self.rcf_rgba = rgba
            self.rcf_image = film
            self.rcf_image_dims = (width, height)
            self.rcf_actor = actor
            self.ren_coronal.AddActor(actor)
            self.rcf_file_lbl.setText(os.path.basename(path))

            self._reset_rcf_registration(auto_fit=True)
            self._update_rcf_visibility()
            self.open_section("more")
            self._render()

        self._refresh_rcf_gamma_window()
        self.app.statusBar().showMessage(
            f"RCF film loaded: {width} × {height} px — register it in Coronal view."
        )

    def _remove_rcf_actor(self):
        if self.rcf_actor is not None:
            self.ren_coronal.RemoveActor(self.rcf_actor)
            self.rcf_actor = None

    def _clear_rcf_overlay(self, _checked=False):
        with self._batch_render():
            self._remove_rcf_actor()
            self.rcf_image_path = None
            self.rcf_rgba = None
            self.rcf_image = None
            self.rcf_image_dims = (0, 0)
            self.rcf_film_coronal_index = None
            self.rcf_direction_cosines = None
            if hasattr(self, "rcf_file_lbl"):
                self.rcf_file_lbl.setText("No film loaded")
                self.rcf_depth_lbl.setText("Film slice: not set")
            if "Coronal" in getattr(self, "views", {}):
                self._reset_mpr_clipping(self.ren_coronal)
            self._render()
        self._refresh_rcf_gamma_window()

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

        if auto_fit and self.rcf_actor is not None and "Coronal" in self.views:
            width, height = self.rcf_image_dims
            bounds = self.views["Coronal"]["image_actor"].GetBounds()
            view_width = max(float(bounds[1] - bounds[0]), 1.0e-6)
            view_height = max(float(bounds[3] - bounds[2]), 1.0e-6)
            fit = 0.9 * min(view_width / max(width, 1), view_height / max(height, 1))
            self.rcf_pixel_size_spin.setValue(float(max(fit, 0.0001)))
        for widget in widgets:
            widget.blockSignals(False)

        with self._batch_render():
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
            float(-0.5 * (width - 1) * pixel_size),
            float(-0.5 * (height - 1) * pixel_size),
            0.0,
        )
        self.rcf_image.Modified()

        bounds = d["image_actor"].GetBounds()
        center_x = 0.5 * float(bounds[0] + bounds[1])
        center_y = 0.5 * float(bounds[2] + bounds[3])
        self.rcf_actor.SetOrigin(0.0, 0.0, 0.0)
        self.rcf_actor.SetScale(
            -1.0 if self.rcf_flip_h_cb.isChecked() else 1.0,
            -1.0 if self.rcf_flip_v_cb.isChecked() else 1.0,
            1.0,
        )
        self.rcf_actor.SetOrientation(0.0, 0.0, float(self.rcf_rotation_spin.value()))
        self.rcf_actor.SetPosition(
            float(center_x + self.rcf_offset_x_spin.value()),
            float(center_y + self.rcf_offset_y_spin.value()),
            float(self.RCF_DEPTH_OFFSET_MM),
        )
        self.rcf_actor.SetOpacity(float(self.rcf_opacity_slider.value()) / 100.0)
        self.rcf_actor.Modified()

        with self._batch_render():
            self._update_rcf_visibility()
            self._reset_mpr_clipping(self.ren_coronal)
            self._render()
        self._refresh_rcf_gamma_window()

    def _set_rcf_film_depth(self, _checked=False):
        if self.rcf_actor is None or not self.image or "Coronal" not in self.views:
            return
        self.rcf_film_coronal_index = int(self._slice_index_for_view("Coronal"))
        self.rcf_direction_cosines = tuple(
            float(v)
            for v in self.views["Coronal"]["reslice"].GetResliceAxesDirectionCosines()
        )
        with self._batch_render():
            self._refresh_rcf_depth_label()
            self._update_rcf_visibility()
            self._reset_mpr_clipping(self.ren_coronal)
            self._render()
        self._refresh_rcf_gamma_window()

    def _go_to_rcf_film_depth(self, _checked=False):
        if self.rcf_film_coronal_index is None:
            return
        if not self._rcf_orientation_matches():
            self._refresh_rcf_depth_label()
            return
        self._on_slice_slider("Coronal", int(self.rcf_film_coronal_index))

    def _rcf_orientation_matches(self):
        view = self.views.get("Coronal")
        return bool(
            view is not None
            and self.rcf_direction_cosines is not None
            and np.allclose(
                view["reslice"].GetResliceAxesDirectionCosines(),
                self.rcf_direction_cosines,
                rtol=0.0,
                atol=1e-6,
            )
        )

    def _refresh_rcf_depth_label(self):
        if self.rcf_film_coronal_index is None or "Coronal" not in self.views:
            self.rcf_depth_lbl.setText("Film slice: not set")
            return
        if not self._rcf_orientation_matches():
            self.rcf_depth_lbl.setText(
                "Film hidden: CT orientation changed. Restore orientation or reset registration."
            )
            return
        d = self.views["Coronal"]
        axis = int(d.get("axis", 1))
        image_origin = self.image.GetOrigin()
        image_spacing = self.image.GetSpacing()
        coord = float(image_origin[axis] + self.rcf_film_coronal_index * image_spacing[axis])
        axis_name = "XYZ"[axis]
        self.rcf_depth_lbl.setText(
            f"Pinned: Coronal slice {self.rcf_film_coronal_index + 1} "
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
        if "Coronal" in getattr(self, "views", {}):
            self._reset_mpr_clipping(self.ren_coronal)
        self._render()

    def _refresh_rcf_gamma_window(self, *_args):
        win = getattr(self, "_gamma_window", None)
        if win is not None and win.isVisible():
            win.refresh_from_ct()

    def _on_open_rcf_gamma(self, _checked=False):
        if getattr(self, "busy", False):
            return None
        if hasattr(self, "vtk_widget"):
            self.vtk_widget.clearFocus()
        if hasattr(self, "app") and self.app is not None:
            self.app.activateWindow()
        if not self.image or "Coronal" not in self.views:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return None
        if getattr(self, "rcf_rgba", None) is None or self.rcf_actor is None:
            QMessageBox.warning(
                self, "No Film Loaded", "Load and register a film image first."
            )
            return None
        if getattr(self, "_dose_raw", None) is None:
            QMessageBox.warning(
                self, "No RT Dose Loaded", "Load an RT Dose volume first."
            )
            return None

        from panels.gamma_window import GammaWindow

        win = getattr(self, "_gamma_window", None)
        if win is None:
            win = GammaWindow(self)
            self._gamma_window = win
        else:
            win.refresh_from_ct(force=True)
        win.show()
        win.raise_()
        win.activateWindow()
        return win
