"""Regression tests for VTK MPR views, render batching, 3D surface speed,
viewport interaction, RCF film registration, theme hooks, and cleanup."""

import numpy as np
import pytest
import vtk

from _qt import _app, _settle  # noqa: E402  (sets QT_API + QVTKRWIBase)

from PySide6.QtGui import QColor, QImage  # noqa: E402

import theme  # noqa: E402
import utils  # noqa: E402
from main_window import MainWindow  # noqa: E402


def _write_synthetic_nifti(path, dims=(24, 20, 16)):
    """Create a small synthetic HU volume so VTK tests run in milliseconds."""
    nx, ny, nz = dims
    z, y, x = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    arr = -800.0 + 40.0 * x + 25.0 * y + 30.0 * z
    image = utils.arrays_to_vtk(arr, spacing=(1.0, 1.0, 1.5), origin=(0.0, 0.0, 0.0))
    utils.save_nifti(image, [1, 0, 0], [0, 1, 0], [0, 0, 1], str(path))
    return str(path)


@pytest.fixture
def ct_window(tmp_path):
    app = _app()
    nifti_path = _write_synthetic_nifti(tmp_path / "synthetic_ct.nii.gz")
    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    win.tabs.setCurrentIndex(win.tabs.indexOf(win.ct_panel))
    win.ct_panel.vtk_widget.Initialize()
    _settle(app)
    win.ct_panel._load_path(nifti_path)
    _settle(app, 6)
    yield app, win, win.ct_panel, tmp_path
    win.ct_panel.cleanup()
    win.close()
    theme.apply_theme(app)
    _settle(app, 2)


def _count_renders(ct, fn):
    count = [0]
    tag = ct.render_window.AddObserver(
        "EndEvent", lambda *_: count.__setitem__(0, count[0] + 1)
    )
    try:
        fn()
    finally:
        ct.render_window.RemoveObserver(tag)
    return count[0]


def test_render_batching_single_pass_per_interaction(ct_window):
    _app_inst, _win, ct, _tmp = ct_window

    # Empty nested batch does not render.
    assert _count_renders(ct, lambda: _nested_noop(ct)) == 0

    # Multiple _render() calls inside nested _batch_render() coalesce into 1 Render().
    def _nested_many():
        with ct._batch_render():
            ct._render()
            with ct._batch_render():
                ct._render()
                ct._render()
            ct._render()

    assert _count_renders(ct, _nested_many) == 1

    # Individual user interactions each perform at most 1 OpenGL Render().
    assert _count_renders(ct, lambda: ct._step_slice(ct.ren_axial, 1)) == 1
    assert _count_renders(ct, lambda: ct._on_slice_slider("Coronal", 5)) == 1
    assert _count_renders(ct, lambda: ct._apply_preset(40, 400)) == 1
    assert _count_renders(ct, lambda: ct._on_flip("X")) == 1
    assert _count_renders(ct, lambda: ct._on_toggle_rulers()) == 1
    assert _count_renders(ct, lambda: ct._on_zoom_in()) == 1
    assert _count_renders(ct, lambda: ct._on_reset_camera_all()) == 1


def _nested_noop(ct):
    with ct._batch_render():
        with ct._batch_render():
            pass


def test_overlay_bars_sync_sliders_and_crosshairs_across_flips(ct_window):
    _app_inst, _win, ct, _tmp = ct_window

    ct._ovl_sliders["Axial"].setValue(3)
    ct._ovl_spinboxes["Coronal"].setValue(7)  # 1-indexed -> slice index 6
    ct._ovl_sliders["Sagittal"].setValue(10)

    assert ct.slice_axial.value() == 3
    assert ct.slice_coronal.value() == 6
    assert ct.slice_sagittal.value() == 10
    assert ct._ovl_spinboxes["Axial"].value() == 4
    assert ct._ovl_sliders["Coronal"].value() == 6

    # Crosshair vertical/horizontal lines on Axial must pass through Sagittal X and Coronal Y
    # (radiological Axial has u_lps = [0, -1, 0], so Anterior -Y maps to +y on screen).
    sag_x = ct.views["Sagittal"]["reslice"].GetResliceAxesOrigin()[0]
    cor_y = ct.views["Coronal"]["reslice"].GetResliceAxesOrigin()[1]
    ax_orig = ct.views["Axial"]["reslice"].GetResliceAxesOrigin()
    ax_v_pt = ct.views["Axial"]["crosshair_v"][0].GetPoint1()
    ax_h_pt = ct.views["Axial"]["crosshair_h"][0].GetPoint1()
    assert ax_v_pt[0] == pytest.approx(sag_x - ax_orig[0], abs=1e-4)
    assert ax_h_pt[1] == pytest.approx(-(cor_y - ax_orig[1]), abs=1e-4)

    # After flipping X, right-axis reverses in Axial, so crosshair X negates cleanly.
    ct._on_flip("X")
    ax_orig_flipped = ct.views["Axial"]["reslice"].GetResliceAxesOrigin()
    ax_v_flipped = ct.views["Axial"]["crosshair_v"][0].GetPoint1()
    assert ax_v_flipped[0] == pytest.approx(-(sag_x - ax_orig_flipped[0]), abs=1e-4)


def test_mpr_clipping_pan_and_zoom_clamping(ct_window):
    _app_inst, _win, ct, _tmp = ct_window
    ren = ct.ren_axial
    cam = ren.GetActiveCamera()

    # Extreme zoom-in and zoom-out never produce negative, zero, or runaway ParallelScale.
    ct._zoom_mpr_camera(ren, 1.0e9)
    assert cam.GetParallelScale() == pytest.approx(0.5)
    ct._zoom_mpr_camera(ren, 1.0e-9)
    assert cam.GetParallelScale() == pytest.approx(5000.0)
    ct._on_reset_camera_all()

    # MPR pan shifts camera position and focal point identically along the view plane.
    fp_before = np.array(cam.GetFocalPoint())
    pos_before = np.array(cam.GetPosition())
    ct._pan_mpr_camera(ren, 20, -15)
    fp_delta = np.array(cam.GetFocalPoint()) - fp_before
    pos_delta = np.array(cam.GetPosition()) - pos_before
    assert np.allclose(fp_delta, pos_delta)
    assert np.linalg.norm(fp_delta) > 0.0

    # Clipping range brackets camera distance with safe margin for coplanar overlays.
    for view_name in ("Axial", "Coronal", "Sagittal"):
        v_cam = ct.views[view_name]["renderer"].GetActiveCamera()
        dist = v_cam.GetDistance()
        near, far = v_cam.GetClippingRange()
        assert near <= dist - 49.0
        assert far >= dist + 49.0

    # 3D camera dolly distance is clamped safely in both directions.
    ct._dolly_3d_camera(1.0e9)
    assert ct.ren_3d.GetActiveCamera().GetDistance() == pytest.approx(1.0, rel=1e-4)
    ct._dolly_3d_camera(1.0e-9)
    assert ct.ren_3d.GetActiveCamera().GetDistance() == pytest.approx(20000.0, rel=1e-4)


def _assert_default_3d_camera(cam):
    vx, vy, vz = cam.GetViewUp()
    assert vy < -0.85, f"Expected Anterior (-Y) ViewUp, got {(vx, vy, vz)}"
    offset = np.asarray(cam.GetPosition(), dtype=float) - np.asarray(
        cam.GetFocalPoint(), dtype=float
    )
    norm = float(np.linalg.norm(offset))
    assert norm > 1.0
    dx, dy, dz = offset / norm
    assert dx < -0.4 and dy < -0.1 and dz > 0.4, (
        f"Expected (-X, -Y, +Z) oblique 3D camera offset, got {(dx, dy, dz)}"
    )


def test_default_3d_camera_orientation_and_fit_reset(ct_window):
    _app_inst, _win, ct, _tmp = ct_window
    cam = ct.ren_3d.GetActiveCamera()

    _assert_default_3d_camera(cam)

    # Scrolling slices or flipping MPR preserves manual 3D camera rotation.
    fp = cam.GetFocalPoint()
    cam.SetPosition(fp[0], fp[1], fp[2] + 150.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    ct._step_slice(ct.ren_axial, 1)
    ct._on_flip("X")
    assert cam.GetViewUp()[1] == pytest.approx(1.0)

    # Toolbar Fit restores the default oblique 3D camera orientation.
    ct._on_reset_camera_all()
    _assert_default_3d_camera(cam)


def test_3d_surface_skips_when_opacity_zero_and_recovers(ct_window):
    _app_inst, _win, ct, _tmp = ct_window

    assert ct.iren.GetDesiredUpdateRate() >= 15.0
    if isinstance(ct.surface_filter, vtk.vtkFlyingEdges3D):
        assert ct.surface_filter.GetComputeScalars() == 0
        assert ct.surface_filter.GetComputeGradients() == 0
        assert ct.surface_filter.GetInterpolateAttributes() == 0

    initial_iso = ct.surface_filter.GetValue(0)
    ct.opacity_3d_slider.setValue(0)
    assert not ct.surface_actor.GetVisibility()

    # Changing ISO while 3D surface opacity is 0 marks dirty without recomputing mesh.
    ct.iso_slider.setValue(150)
    assert ct._surface_iso_dirty is True
    assert ct.surface_filter.GetValue(0) == pytest.approx(initial_iso)

    # Restoring opacity flushes the deferred ISO value and shows the actor.
    ct.opacity_3d_slider.setValue(40)
    assert ct._surface_iso_dirty is False
    assert ct.surface_filter.GetValue(0) == pytest.approx(150.0)
    assert ct.surface_actor.GetVisibility()


def test_viewport_hit_coord_readout_rcf_theme_and_cleanup(ct_window):
    app, _win, ct, tmp_path = ct_window
    rw_w, rw_h = ct.render_window.GetSize()
    assert rw_w > 100 and rw_h > 100

    # Top pixel row lies inside the Axial slice bar strip -> _renderer_at returns None.
    assert ct._renderer_at(rw_w // 4, rw_h - 1) is None
    # Outside window bounds -> None.
    assert ct._renderer_at(-5, 10) is None
    # Upper-right of bottom-right quadrant (just below midline) belongs to ren_3d (no dead gap).
    assert ct._renderer_at((3 * rw_w) // 4, rw_h // 2 - 2) is ct.ren_3d

    # Coordinate display shows LPS + HU at Axial viewport center and clears outside bounds.
    ax_vp = ct.ren_axial.GetViewport()
    cx_px = int(round(0.5 * (ax_vp[0] + ax_vp[2]) * rw_w))
    cy_px = int(round(0.5 * (ax_vp[1] + ax_vp[3]) * rw_h))
    ct._update_coord_display("Axial", cx_px, cy_px, ct.ren_axial)
    assert "HU:" in ct.views["Axial"]["coord_actor"].GetInput()

    # Zoom way out and probe corner far outside volume bounds -> coordinate text clears.
    ct._zoom_mpr_camera(ct.ren_axial, 0.01)
    ct._update_coord_display("Axial", int(ax_vp[0] * rw_w) + 2, int(ax_vp[1] * rw_h) + 2, ct.ren_axial)
    assert ct.views["Axial"]["coord_actor"].GetInput() == ""
    ct._on_reset_camera_all()

    # RCF film load, depth visibility, jump-to-depth, and clear.
    film_path = tmp_path / "rcf_test.png"
    qimg = QImage(16, 12, QImage.Format_RGBA8888)
    qimg.fill(QColor(200, 80, 60, 255))
    assert qimg.save(str(film_path))

    assert _count_renders(ct, lambda: ct._on_load_rcf_image_path(str(film_path))) == 1
    assert ct.rcf_actor is not None
    assert ct.rcf_actor.GetUseBounds() == 0
    assert ct.rcf_actor.GetVisibility() == 1
    film_idx = ct.rcf_film_coronal_index

    ct._on_slice_slider("Coronal", max(0, film_idx - 1))
    assert ct.rcf_actor.GetVisibility() == 0
    ct._go_to_rcf_film_depth()
    assert ct.rcf_actor.GetVisibility() == 1
    ct._clear_rcf_overlay()
    assert ct.rcf_actor is None

    # Radiology viewports stay dark.
    assert max(ct.ren_axial.GetBackground()) < 0.10

    # Reloading CT detaches old slice plane interactors, and cleanup() removes all observers.
    old_planes = list(ct.slice_planes.values())
    second_nifti = _write_synthetic_nifti(tmp_path / "synthetic_ct2.nii.gz", dims=(16, 16, 12))
    ct._load_path(second_nifti)
    _settle(app, 4)
    assert all(p.GetInteractor() is None for p in old_planes)

    ct.cleanup()
    assert ct._obs_tags == {}
    assert ct.slice_planes == {}


def test_ct_views_redraw_when_tab_shown(tmp_path):
    """Loading a CT while the CT tab is hidden redraws at full viewport DPR size on show."""
    app = _app()
    w = MainWindow()
    w.show()
    w.ct_panel.vtk_widget.Initialize()
    _settle(app)
    w.tabs.setCurrentIndex(0)  # load while CT tab is hidden
    _settle(app)

    synth_ct = _write_synthetic_nifti(tmp_path / "hidden_tab_ct.nii.gz", dims=(16, 16, 8))
    w.ct_panel._load_path(synth_ct)
    _settle(app)

    rw = w.ct_panel.render_window
    vw = w.ct_panel.vtk_widget
    sizes = []
    tag = rw.AddObserver("EndEvent", lambda *_: sizes.append(tuple(rw.GetSize())))
    try:
        w.tabs.setCurrentIndex(w.tabs.indexOf(w.ct_panel))
        _settle(app, 10)
        dpr = vw.devicePixelRatioF()
        expected = (round(vw.width() * dpr), round(vw.height() * dpr))
    finally:
        rw.RemoveObserver(tag)
        w.ct_panel.cleanup()
        w.close()

    assert sizes, "CT views were not redrawn when the CT tab became visible"
    assert sizes[-1] == expected, (
        f"last redraw at {sizes[-1]}, but the visible view is {expected}: all renders {sizes}"
    )
