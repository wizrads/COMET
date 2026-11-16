"""Tests for VTK clinical overlays: structures, contouring, dose, normalization."""

import os
import SimpleITK as sitk
import numpy as np
import pytest

from test_ui_smooth import REPO, _app, _settle  # noqa: E402  (sets QT_API + VTK base)

from main_window import MainWindow  # noqa: E402
from panels import contouring  # noqa: E402


def _write_tiny_ct(path, shape_zyx=(16, 24, 24), spacing=(0.15, 0.15, 0.5), origin=(-1.8, -1.8, -4.0)):
    arr = np.full(shape_zyx, -900, dtype=np.int16)
    arr[3:13, 5:19, 5:19] = 60
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    sitk.WriteImage(img, str(path))


@pytest.fixture
def tiny_ct_window(tmp_path):
    app = _app()
    ct_path = tmp_path / "tiny_mouse.nii.gz"
    _write_tiny_ct(ct_path)
    w = MainWindow()
    w.show()
    _settle(app)
    w.ct_panel._load_path(str(ct_path))
    _settle(app)
    yield w, w.ct_panel, app
    w.ct_panel.cleanup()
    w.close()


def test_paint_polygon_bbox_and_interpolate_parity():
    vol_a = np.zeros((10, 32, 36), dtype=np.uint8)
    vol_b = np.zeros_like(vol_a)

    polys = [
        [(6.2, 7.1), (18.8, 7.4), (16.5, 20.3), (5.9, 18.0)],
        [(-4.0, 5.0), (8.0, -3.0), (10.0, 9.0), (-2.0, 11.0)],
        [(12.0, 14.0)],
        [(50.0, 50.0), (60.0, 52.0), (55.0, 60.0)],
    ]
    for axis in (0, 1, 2):
        rows, cols = contouring.slice_shape(vol_a.shape, axis)
        for idx, poly in enumerate(polys):
            sl = idx % contouring.n_slices(vol_a.shape, axis)
            changed = contouring.paint_polygon(vol_a, axis, sl, poly, erase=False)
            stamp = contouring.rasterize_polygon((rows, cols), poly, closed=True)
            target = vol_b[contouring.slice_selector(axis, sl)]
            want_changed = int(np.count_nonzero(target[stamp] != 1))
            target[stamp] = 1
            assert changed == want_changed
            assert np.array_equal(vol_a, vol_b)

    # Erase parity
    erase_poly = [(8.0, 9.0), (15.0, 9.0), (15.0, 16.0), (8.0, 16.0)]
    erased = contouring.paint_polygon(vol_a, 2, 0, erase_poly, erase=True)
    stamp = contouring.rasterize_polygon((32, 36), erase_poly, closed=True)
    want_erased = int(np.count_nonzero(vol_b[0][stamp]))
    vol_b[0][stamp] = 0
    assert erased == want_erased
    assert np.array_equal(vol_a, vol_b)

    # Cropped SDF interpolation fills interior slices and respects max_gap
    interp_vol = np.zeros((12, 24, 24), dtype=np.uint8)
    contouring.paint_polygon(interp_vol, 2, 2, [(6, 6), (16, 6), (16, 16), (6, 16)])
    contouring.paint_polygon(interp_vol, 2, 5, [(8, 8), (18, 8), (18, 18), (8, 18)])
    contouring.paint_polygon(interp_vol, 2, 11, [(8, 8), (18, 8), (18, 18), (8, 18)])
    filled, skipped = contouring.interpolate_missing(interp_vol, 2, max_gap=4)
    assert filled == 2
    assert skipped == 1
    assert interp_vol[3].any() and interp_vol[4].any()
    assert not interp_vol[7].any()


def test_structures_fast_sliders_trim_rename_delete_no_actor_leaks(tiny_ct_window):
    _, ct, _ = tiny_ct_window
    renders = []
    ct._render = lambda: renders.append(1)

    dims = ct.image.GetDimensions()
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    vol[5:11, 8:16, 8:16] = 1
    ct._contour_register_structure("Tumor", vol, (np.float64(0.9), np.float64(0.2), np.float64(0.2)))

    s = ct.structures["Tumor"]
    orig_reslices = {k: ov["reslice"] for k, ov in s["overlays"].items()}
    orig_mappers = {k: ov["contour_actor"].GetMapper() for k, ov in s["overlays"].items()}
    orig_3d = s["actor_3d"]

    renders.clear()
    ct.struct_opacity_slider.setValue(75)
    assert len(renders) == 1
    assert s["actor_3d"] is orig_3d
    assert s["actor_3d"].GetProperty().GetOpacity() == pytest.approx(0.75)
    for k, ov in s["overlays"].items():
        assert ov["reslice"] is orig_reslices[k]
        assert ov["contour_actor"].GetMapper() is orig_mappers[k]
        assert ov["actor"].GetOpacity() == pytest.approx(0.75 * 0.3)

    # Toggle fill & item click (including numpy bool robustness)
    ct._on_struct_fill_toggled(np.bool_(False))
    assert all(not ov["actor"].GetVisibility() for ov in s["overlays"].values())
    ct._on_struct_fill_toggled(np.bool_(True))
    ct._on_struct_item_clicked(ct.struct_list.item(0))
    assert s["visible"] is False
    assert not s["actor_3d"].GetVisibility()
    ct._on_struct_item_clicked(ct.struct_list.item(0))
    assert s["visible"] is True

    # Trim contours updates origin in place without recreating actors/reslicers
    orig_origin = s["vtk_mask"].GetOrigin()
    ct._trim_offset_spin.setValue(3)
    ct._on_trim_contours()
    assert s["vtk_mask"].GetOrigin()[1] == pytest.approx(
        orig_origin[1] + 3 * ct.image.GetSpacing()[1]
    )
    assert {k: ov["reslice"] for k, ov in s["overlays"].items()} == orig_reslices
    ct._trim_offset_spin.setValue(0)
    ct._on_trim_contours()
    assert s["vtk_mask"].GetOrigin() == pytest.approx(orig_origin)

    # Replacing same-named structure removes old actors and avoids duplicate list rows
    old_actors = [orig_3d] + [
        ov[key] for ov in s["overlays"].values() for key in ("actor", "contour_actor")
    ]
    ct._contour_register_structure("Tumor", vol, (0.2, 0.8, 0.3))
    assert ct.struct_list.count() == 1
    for ren in ct._all_renderers():
        for prop in old_actors:
            assert not ren.HasViewProp(prop)

    # Rename + delete clean up all actors and dependent state
    ct.ptv_combo.setCurrentText("Tumor")
    assert ct.ptv_name == "Tumor"
    assert ct._rename_structure("Tumor", "PTV_Mouse")
    assert ct.ptv_name == "PTV_Mouse"
    assert "PTV_Mouse" in ct.structures and "Tumor" not in ct.structures

    active_actors = [ct.structures["PTV_Mouse"]["actor_3d"]] + [
        ov[key]
        for ov in ct.structures["PTV_Mouse"]["overlays"].values()
        for key in ("actor", "contour_actor")
    ]
    ct._remove_structure("PTV_Mouse")
    assert ct.struct_list.count() == 0
    assert ct.ptv_name is None
    for ren in ct._all_renderers():
        for prop in active_actors:
            assert not ren.HasViewProp(prop)


def test_contouring_in_place_slice_sync_and_preview_cleanup(tiny_ct_window):
    _, ct, _ = tiny_ct_window
    dims = ct.image.GetDimensions()
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    ct._contour_register_structure("Cord", vol, (0.2, 0.7, 1.0))

    mask_vtk = ct.structures["Cord"]["vtk_mask"]
    scalars_before = mask_vtk.GetPointData().GetScalars()

    # Begin + extend stroke creates one preview actor on Axial, cancelled cleanly on mode exit
    ct.contour_draw_btn.setChecked(True)
    assert ct._contour_begin_stroke(120, 120, ct.ren_axial)
    preview_actor = ct._contour_stroke["actor"]
    assert ct.ren_axial.HasViewProp(preview_actor)
    ct._contour_extend_stroke(145, 125)
    ct._contour_extend_stroke(140, 150)

    ct.contour_draw_btn.setChecked(False)
    assert ct._contour_stroke is None
    assert not ct.ren_axial.HasViewProp(preview_actor)

    # Paint a tiny preclinical mouse ROI via stroke finish -> 2D undo slice, in-place VTK scalars
    ct.contour_draw_btn.setChecked(True)
    assert ct._contour_begin_stroke(120, 120, ct.ren_axial)
    stroke_actor = ct._contour_stroke["actor"]
    ct._contour_stroke["points"] = [(8.0, 8.0), (11.0, 8.0), (11.0, 11.0), (8.0, 11.0)]
    ct._contour_finish_stroke()

    assert not ct.ren_axial.HasViewProp(stroke_actor)
    assert ct.structures["Cord"]["vtk_mask"] is mask_vtk
    assert mask_vtk.GetPointData().GetScalars() is scalars_before
    assert len(ct._contour_undo) == 1
    assert ct._contour_undo[-1][3].ndim == 2  # 2D slice snapshot, never 3D volume copy!
    # Tiny preclinical ROI (< 0.01 cm³) must not round to 0.00 cm³
    assert "0.00 cm³" not in ct.contour_status_lbl.text()

    ct._on_contour_undo()
    assert int(np.count_nonzero(ct.contour_volumes["Cord"])) == 0
    assert mask_vtk.GetPointData().GetScalars() is scalars_before


def test_dose_fast_sliders_lut_restore_isodose_and_body_clip(tiny_ct_window):
    _, ct, _ = tiny_ct_window
    dims = ct.image.GetDimensions()

    # Register a body structure for cropped-dose body-clip test
    body = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    body[2:14, 4:20, 4:20] = 1
    ct._contour_register_structure("Body", body, (0.4, 0.9, 0.4))

    # Synthetic cropped RTDose (smaller extent & shifted origin vs CT, like TOPAS scorer)
    dose_raw = np.zeros((10, 14, 14), dtype=np.float32)
    dose_raw[2:8, 3:11, 3:11] = 5.0
    dose_raw[4:6, 5:9, 5:9] = 10.0
    ct._dose_raw = dose_raw
    ct._dose_dims = (14, 14, 10)
    ct._dose_spacing = (0.2, 0.2, 0.5)
    ct._dose_origin_lps = np.array([-1.2, -1.2, -2.5], dtype=float)

    ct._rebuild_dose_vtk()
    dose_img_first = ct.dose_image
    scalars_first = dose_img_first.GetPointData().GetScalars()
    ct._setup_dose_overlays()
    ct.dose_display_combo.setCurrentIndex(1)  # Color wash
    ct._update_dose_3d()

    assert ct._dose_scalar_bar.GetVisibility()
    assert ct._dose_scalar_bar.GetTitle() == "Gy"

    # Sliders update properties/TFs in place without rebuilding dose_image
    ct.dose_opacity_slider.setValue(65)
    assert ct.dose_actors["Axial"].GetOpacity() == pytest.approx(0.65)
    ct.dose_3d_opacity_slider.setValue(0)
    assert not ct.dose_volume_actor.GetVisibility()
    ct.dose_3d_opacity_slider.setValue(50)
    assert ct.dose_volume_actor.GetVisibility()
    assert ct.dose_image is dose_img_first
    assert ct.dose_image.GetPointData().GetScalars() is scalars_first

    # Switching Color wash -> Dose Rate – Wash -> Color wash restores Gy LUT & scalar bar
    ct.dose_display_combo.setCurrentIndex(3)  # Dose Rate – Wash
    assert ct._dose_scalar_bar.GetTitle() == "Gy/s"
    assert ct.dose_image is dose_img_first  # updated in place!
    ct.dose_display_combo.setCurrentIndex(1)  # Back to Color wash
    assert ct._dose_scalar_bar.GetTitle() == "Gy"
    assert ct._dose_lut.GetRange()[1] == pytest.approx(10.0)

    # Isodose mode: persistent actors/mappers across slice updates + cropped body clip
    ct.dose_display_combo.setCurrentIndex(2)  # Isodose contours
    assert not ct._dose_scalar_bar.GetVisibility()
    iso_actors_before = list(ct.isodose_actors["Axial"])
    iso_mappers_before = [a.GetMapper() for a in iso_actors_before]

    ct._step_slice("Axial", 1)
    assert list(ct.isodose_actors["Axial"]) == iso_actors_before
    assert [a.GetMapper() for a in ct.isodose_actors["Axial"]] == iso_mappers_before

    ct.isodose_width_slider.setValue(7)
    assert all(a.GetProperty().GetLineWidth() == pytest.approx(7.0) for a in iso_actors_before)
    ct.isodose_smooth_slider.setValue(20)

    ct.isodose_body_combo.setCurrentText("Body")
    dr_out = ct.dose_reslices["Axial"].GetOutput()
    body_reslice = ct._isodose_body_reslices["Axial"]
    assert body_reslice.GetOutputOrigin() == pytest.approx(dr_out.GetOrigin())
    assert body_reslice.GetOutputSpacing() == pytest.approx(dr_out.GetSpacing())
    assert body_reslice.GetOutputExtent() == dr_out.GetExtent()

    # Loading a new RTDose with different grid dimensions replaces dose_image cleanly
    ct._dose_raw = np.ones((8, 10, 12), dtype=np.float32) * 3.0
    ct._dose_dims = (12, 10, 8)
    ct._rebuild_dose_vtk()
    assert ct.dose_image is not dose_img_first
    assert ct.dose_image.GetDimensions() == (12, 10, 8)


def test_normalization_numpy_scalars_radius_and_cleanup(tiny_ct_window):
    _, ct, _ = tiny_ct_window
    ct._dose_raw = np.full((16, 24, 24), 2.5e-7, dtype=np.float32)
    ct._dose_dims = ct.image.GetDimensions()
    ct._dose_spacing = ct.image.GetSpacing()
    ct._dose_origin_lps = np.array(ct.image.GetOrigin(), dtype=float)
    ct._rebuild_dose_vtk()
    ct._setup_dose_overlays()

    # Mutual exclusion with contour draw button
    dims = ct.image.GetDimensions()
    ct._contour_register_structure("ROI", np.ones((dims[2], dims[1], dims[0]), np.uint8), (1, 0, 0))
    ct.contour_draw_btn.setChecked(True)
    ct.ref_anchor_combo.setCurrentIndex(0)  # Click point
    ct.ref_point_btn.setChecked(True)
    assert not ct.contour_draw_btn.isChecked()

    center = ct.image.GetCenter()
    ct.ref_point_world = (np.float64(center[0]), np.float64(center[1]), np.float64(center[2]))
    ct.ref_point_radius_spin.setValue(0.25)
    ct._compute_ref_point_voxel()
    ct._place_ref_point_marker()

    assert ct.ref_point_actor is not None
    assert ct.ren_3d.HasViewProp(ct.ref_point_actor)
    ring_actors = [ct.views[v]["ref_point_actor_2d"] for v in ("Axial", "Coronal", "Sagittal")]
    assert all(a is not None for a in ring_actors)

    ct.prescription_dose_spin.setValue(10.0)
    ct.ref_target_spin.setValue(100.0)
    ct._update_ref_point_dose(interactive=False)
    assert "Raw 2.5e-07 Gy" in ct.ref_point_lbl.text()
    assert ct._max_dose == pytest.approx(10.0, rel=1e-5)

    # _clear_rt_overlays removes both 3D sphere and all 2D MPR rings + dose legends
    sphere_actor = ct.ref_point_actor
    legend_actors = list(ct.isodose_legend_actors.get("Axial", []))
    ct._clear_rt_overlays()
    assert not ct.ren_3d.HasViewProp(sphere_actor)
    for v, ring in zip(("Axial", "Coronal", "Sagittal"), ring_actors):
        assert not ct.views[v]["renderer"].HasViewProp(ring)
    for leg in legend_actors:
        assert not ct.ren_axial.HasViewProp(leg)
