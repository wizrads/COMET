"""CT sidebar: five accordion sections; the one for what you loaded opens."""

import os

import pytest
from test_ui_smooth import CT_PATH, REPO, _app, _settle  # sets QT_API first

from PySide6.QtWidgets import QMessageBox, QToolButton

import session
from main_window import MainWindow

SEG = os.path.join(REPO, "data", "testContours.nii.gz")
DOSE = os.path.join(REPO, "data", "dose_20260504_155516.dcm")
CONTROLS = """_btn_contour_export_nifti _btn_contour_export_rt _btn_contour_interp
_btn_contour_undo _btn_normalize _dose_scale_lbl _isodose_label _trim_applied_lbl
_trim_offset_spin contour_draw_btn contour_gap_spin contour_interp_axis_combo
contour_mode_combo contour_status_lbl contour_struct_combo dose_3d_cb
dose_3d_floor_slider dose_3d_opacity_slider dose_display_combo dose_opacity_slider
dose_scale_spin info_label iso_slider isodose_body_combo isodose_levels_edit
isodose_smooth_slider isodose_width_slider opacity_3d_slider orient_label
prescription_dose_spin ptv_combo rcf_clear_btn rcf_depth_lbl rcf_file_lbl
rcf_flip_h_cb rcf_flip_v_cb rcf_go_depth_btn rcf_load_btn rcf_offset_x_spin
rcf_offset_y_spin rcf_opacity_slider rcf_pixel_size_spin rcf_reset_btn
rcf_rotation_spin rcf_set_depth_btn rcf_show_cb ref_anchor_combo
ref_dvh_stat_combo ref_point_btn ref_point_lbl ref_point_radius_spin
ref_structure_combo ref_target_spin struct_fill_cb struct_list
struct_opacity_slider wl_level_slider wl_window_slider""".split()


@pytest.fixture
def ct():
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    yield w.ct_panel
    w.ct_panel.cleanup()
    w.close()


def _open(ct):
    return [k for k, b in ct.sections.items() if b._section_btn.isChecked()]


def test_five_sections_in_order(ct):
    titles = [b._section_btn.text()[1:].strip() for b in ct.sections.values()]
    assert titles == ["Data", "View", "Structures", "Dose", "More"]
    assert _open(ct) == ["data"]
    assert all(b.isHidden() for k, b in ct.sections.items() if k != "data")


@pytest.mark.skipif(
    not (os.path.isdir(CT_PATH) and os.path.isfile(SEG) and os.path.isfile(DOSE)),
    reason="Local MousePhantomCT/testContours/RTDOSE fixtures not present in data/",
)
def test_auto_open_on_load(ct):
    for load, path, key in ((ct._load_path, CT_PATH, "view"),
                            (ct._on_load_nifti_seg_path, SEG, "structures"),
                            (ct._on_load_rtdose_path, DOSE, "dose")):
        load(path)
        _settle(_app())
        assert _open(ct) == [key]


def test_controls_still_reachable(ct):
    for name in CONTROLS:
        w = getattr(ct, name)
        while w is not None and w not in ct.sections.values():
            w = w.parentWidget()
        assert w is not None, name


def test_more_subsections_collapsible(ct):
    btns = ct.sections["more"].findChildren(QToolButton, "sectionHeader")
    assert len(btns) == 4
    for b in btns:
        b.setChecked(True)
    assert all(b.isChecked() for b in btns)


@pytest.mark.skipif(
    not (os.path.isdir(CT_PATH) and os.path.isfile(DOSE)),
    reason="Local MousePhantomCT/RTDOSE fixtures not present in data/",
)
def test_mc_opens_dose_section(ct, tmp_path, monkeypatch):
    assert not hasattr(ct, "_dn_section_body")
    mc = ct.app.mc_panel
    (tmp_path / "dose_1.dcm").write_bytes(open(DOSE, "rb").read())
    mc._run_dir, mc._last_output_ts = str(tmp_path), None
    ct._load_path(CT_PATH)
    ct.open_section("data")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    mc._offer_dose_feedback()
    assert _open(ct) == ["dose"]


def test_restore_flag_reset_on_error(ct, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not a study\n")
    with pytest.raises(ValueError):
        session.load_study(bad, ct.app)
    assert ct._restoring is False
