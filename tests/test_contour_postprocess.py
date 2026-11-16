"""Unit and quantitative calibration tests for ``panels.contour_postprocess``."""

from __future__ import annotations

import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label

from panels.contour_postprocess import (
    MOUSESEG_DEFAULT_CLASS_NAMES,
    POSTPROCESS_MODES,
    ContourPostprocessConfig,
    _compute_sigma_vox,
    postprocess_label_volume,
    smooth_binary_mask_calibrated,
    sync_postprocessed_case_files,
)


def _make_sphere_mask(
    spacing_zyx: tuple[float, float, float],
    radius_mm: float = 1.5,
    pad_mm: float = 1.6,
    *,
    noisy_staircase: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    shape = tuple(int(np.ceil(2.0 * (radius_mm + pad_mm) / s)) | 1 for s in spacing_zyx)
    center_vox = np.array([(d - 1) / 2.0 for d in shape], dtype=np.float64)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    dz = (zz - center_vox[0]) * spacing_zyx[0]
    dy = (yy - center_vox[1]) * spacing_zyx[1]
    dx = (xx - center_vox[2]) * spacing_zyx[2]
    r2 = dz * dz + dy * dy + dx * dx
    mask = r2 <= (radius_mm * radius_mm)
    if noisy_staircase:
        rng = np.random.default_rng(42)
        dist = np.sqrt(r2)
        shell = (np.abs(dist - radius_mm) <= min(spacing_zyx) * 1.15)
        flip = rng.random(shape) < 0.35
        mask = mask ^ (shell & flip)
    center_mm = center_vox * np.asarray(spacing_zyx, dtype=np.float64)
    return mask, center_mm


def _surface_roughness_index(mask: np.ndarray, spacing_zyx: tuple[float, float, float]) -> float:
    """Measure discrete surface jaggedness via physical exposed-face area divided by (36*pi*V^2)^(1/3)."""
    dz = np.abs(np.diff(mask.astype(np.int8), axis=0, prepend=0, append=0)).sum() * (spacing_zyx[1] * spacing_zyx[2])
    dy = np.abs(np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)).sum() * (spacing_zyx[0] * spacing_zyx[2])
    dx = np.abs(np.diff(mask.astype(np.int8), axis=2, prepend=0, append=0)).sum() * (spacing_zyx[0] * spacing_zyx[1])
    area = float(dz + dy + dx)
    vol = float(np.count_nonzero(mask)) * float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])
    if vol <= 0.0:
        return 0.0
    return area / ((36.0 * np.pi * vol * vol) ** (1.0 / 3.0))


def _centroid_mm(mask: np.ndarray, spacing_zyx: tuple[float, float, float]) -> np.ndarray:
    coords = np.argwhere(mask)
    return np.mean(coords, axis=0) * np.asarray(spacing_zyx, dtype=np.float64)


@pytest.mark.parametrize(
    "spacing_zyx,naive_sigma_vox",
    [
        ((0.20, 0.20, 0.20), (1.8, 1.8, 1.8)),          # ~0.36 mm isotropic blur
        ((0.600, 0.129, 0.129), (1.94, 1.94, 1.94)),     # naive voxel-space blur ignoring 0.600 mm Z!
    ],
)
def test_calibrated_sdf_beats_naive_gaussian_volume_and_roughness(
    spacing_zyx: tuple[float, float, float],
    naive_sigma_vox: tuple[float, float, float],
) -> None:
    raw_mask, _ = _make_sphere_mask(spacing_zyx, radius_mm=1.5, pad_mm=2.0, noisy_staircase=True)
    raw_vox = int(np.count_nonzero(raw_mask))
    assert raw_vox > 200

    naive = gaussian_filter(raw_mask.astype(np.float32), sigma=naive_sigma_vox, mode="nearest") >= 0.5
    naive_drift_pct = 100.0 * (int(np.count_nonzero(naive)) - raw_vox) / raw_vox
    assert naive_drift_pct < -10.0, f"Expected naive Gaussian to shrink r=1.5 mm sphere >10%, got {naive_drift_pct:.2f}%"

    cal_mask, info = smooth_binary_mask_calibrated(
        raw_mask,
        spacing_zyx,
        sigma_mm=0.25,
        calibrate_volume=True,
        fill_holes=True,
        min_island_mm3=0.5,
    )
    assert abs(info["volume_drift_pct"]) < 1.5
    assert -0.65 * info["eff_sigma_mm"] - 1e-6 <= info["tau_mm"] <= 0.65 * info["eff_sigma_mm"] + 1e-6

    raw_rough = _surface_roughness_index(raw_mask, spacing_zyx)
    cal_rough = _surface_roughness_index(cal_mask, spacing_zyx)
    assert cal_rough < raw_rough, f"Expected smoother surface: cal={cal_rough:.4f} vs raw={raw_rough:.4f}"

    centroid_shift_mm = float(np.linalg.norm(_centroid_mm(cal_mask, spacing_zyx) - _centroid_mm(raw_mask, spacing_zyx)))
    assert centroid_shift_mm < 0.05


def test_anisotropy_guard_tapers_thick_slice_sigma() -> None:
    sp = (0.600, 0.129, 0.129)
    sig_25 = _compute_sigma_vox(0.25, sp)
    assert sig_25[0] == pytest.approx(0.25 / 0.600, rel=1e-5)
    assert sig_25[0] <= 0.45
    assert sig_25[1] == pytest.approx(0.25 / 0.129, rel=1e-5)

    # When eff_sigma_mm=0.28 and spacing_z=0.600 > 2*0.28=0.56, raw ratio is 0.467 -> tapered to 0.45
    sig_28 = _compute_sigma_vox(0.28, sp)
    assert sig_28[0] == pytest.approx(0.45, abs=1e-6)


def test_all_postprocess_modes_and_validation() -> None:
    assert POSTPROCESS_MODES == ("off", "calibrated", "gaussian", "morphological")
    with pytest.raises(ValueError):
        ContourPostprocessConfig(mode="unknown")
    with pytest.raises(ValueError):
        ContourPostprocessConfig(conflict_policy="invalid")

    sp = (0.20, 0.20, 0.20)
    mask, _ = _make_sphere_mask(sp, radius_mm=1.6)
    vol = np.where(mask, np.uint8(4), np.uint8(0))  # liver

    for mode in POSTPROCESS_MODES:
        out, rep = postprocess_label_volume(vol, sp, config=ContourPostprocessConfig(mode=mode))
        assert out.dtype == np.uint8
        assert out.shape == vol.shape
        assert rep["mode"] == mode
        if mode == "off":
            assert np.array_equal(out, vol)
            assert rep["max_abs_volume_drift_pct"] == 0.0
        elif mode in ("calibrated", "gaussian"):
            assert rep["max_abs_volume_drift_pct"] < 1.5
        else:
            assert int(np.count_nonzero(out == 4)) >= int(np.count_nonzero(vol == 4))


def test_organ_specific_calibration_trachea_bone_lung_and_bilateral_islands() -> None:
    sp = (0.20, 0.20, 0.20)
    vol = np.zeros((48, 64, 64), dtype=np.uint8)
    zz, yy, xx = np.ogrid[:48, :64, :64]

    # 1. Trachea (ID 9): hollow thick-walled tube along Z — airway lumen must stay open (0)
    r_trach = np.sqrt((yy - 20) ** 2 + (xx - 32) ** 2)
    trach_wall = (zz >= 6) & (zz <= 40) & (r_trach >= 3.0) & (r_trach <= 5.0)
    vol[trach_wall] = 9

    # 2. Bone (ID 10): thin 1-voxel rib ring — must preserve without vanishing or bridging lumen
    r_rib = np.sqrt((yy - 44) ** 2 + (xx - 32) ** 2)
    rib_ring = (zz >= 18) & (zz <= 28) & (r_rib >= 8.2) & (r_rib <= 9.2)
    vol[rib_ring] = 10

    # 3. Bilateral Lung (ID 2): two lobes + 1 tiny <0.5 mm^3 speck + 1 small 1-voxel pinhole + 1 large >=2 mm^3 bronchus hole
    lung_l = (((zz - 24) / 10.0) ** 2 + ((yy - 24) / 8.0) ** 2 + ((xx - 14) / 7.0) ** 2) <= 1.0
    lung_r = (((zz - 24) / 10.0) ** 2 + ((yy - 24) / 8.0) ** 2 + ((xx - 50) / 7.0) ** 2) <= 1.0
    vol[lung_l | lung_r] = 2
    vol[24, 24, 14] = 0  # 1-voxel pinhole (0.008 mm^3 < 2.0 mm^3) -> should fill
    bronchus = (((zz - 24) / 4.0) ** 2 + ((yy - 24) / 4.0) ** 2 + ((xx - 50) / 4.0) ** 2) <= 1.0  # >2.0 mm^3 -> keep open
    vol[bronchus] = 0
    vol[4, 4, 4] = 2  # tiny 1-voxel island (0.008 mm^3 < 0.5 mm^3) -> should be removed

    # 4. Tiny valid bladder target (ID 1) smaller than min_island_mm3 -> largest component must still survive
    vol[40:42, 40:42, 10:12] = 1  # 8 voxels = 0.064 mm^3 < 0.5 mm^3

    out, rep = postprocess_label_volume(
        vol,
        sp,
        config=ContourPostprocessConfig(mode="calibrated", sigma_mm=0.25, min_island_mm3=0.5),
        body_label_id=None,
    )

    # Trachea lumen preserved open & 0.5x sigma
    assert rep["per_structure"]["trachea"]["eff_sigma_mm"] == pytest.approx(0.125)
    assert int(np.count_nonzero(out[10:36, 19:22, 31:34] == 9)) == 0

    # Thin cortical rib preserved & 0.35x sigma
    assert rep["per_structure"]["bone"]["eff_sigma_mm"] == pytest.approx(0.0875)
    rib_overlap = np.count_nonzero((out == 10) & rib_ring) / float(np.count_nonzero(rib_ring))
    assert rib_overlap >= 0.90

    # Bilateral lung: both lobes kept, pinhole filled, large bronchus preserved, speck removed
    assert int(out[24, 24, 14]) == 2
    assert int(out[24, 24, 50]) == 0
    assert int(out[4, 4, 4]) == 0
    lung_lbl, n_lung_cc = cc_label(out == 2)
    assert n_lung_cc == 2

    # Tiny valid bladder never disappears
    assert int(np.count_nonzero(out == 1)) > 0


def test_protect_internal_oars_and_body_containment() -> None:
    sp = (0.20, 0.20, 0.20)
    vol = np.zeros((48, 48, 48), dtype=np.uint8)
    zz, yy, xx = np.ogrid[:48, :48, :48]

    body = (((zz - 24) / 20.0) ** 2 + ((yy - 24) / 18.0) ** 2 + ((xx - 24) / 18.0) ** 2) <= 1.0
    vol[body] = 13

    liver = (((zz - 24) / 8.0) ** 2 + ((yy - 24) / 8.0) ** 2 + ((xx - 20) / 8.0) ** 2) <= 1.0
    muscle = (((zz - 24) / 6.0) ** 2 + ((yy - 24) / 6.0) ** 2 + ((xx - 34) / 6.0) ** 2) <= 1.0
    tumor = (((zz - 24) / 7.0) ** 2 + ((yy - 24) / 7.0) ** 2 + ((xx - 28) / 7.0) ** 2) <= 1.0

    vol[muscle] = 11
    vol[tumor] = 12
    vol[liver] = 4  # raw liver occupies x <= 28

    raw_internal_oars = (vol >= 1) & (vol <= 10)
    out, rep = postprocess_label_volume(
        vol,
        sp,
        config=ContourPostprocessConfig(mode="calibrated", sigma_mm=0.35, conflict_policy="protect_internal_oars"),
        body_label_id=13,
    )

    # Single uint8 non-overlapping map; tumor (12) never invades raw or final internal OARs (1..10)
    assert int(np.count_nonzero((out == 12) & raw_internal_oars)) == 0
    assert int(np.count_nonzero((out == 12) & ((out >= 1) & (out <= 10)))) == 0
    # Body (13) + internal labels cover 100% of all foreground structures 1..12
    assert np.all(out[(out >= 1) & (out <= 12)] > 0)
    assert "body" in rep["per_structure"]
    assert rep["per_structure"]["body"]["eff_sigma_mm"] == pytest.approx(1.20 * 0.35)


def test_full_mouse_13class_runtime_under_one_second() -> None:
    sp = (0.20, 0.20, 0.20)
    shape = (160, 160, 160)
    vol = np.zeros(shape, dtype=np.uint8)
    zz, yy, xx = np.ogrid[:160, :160, :160]
    vol[(((zz - 80) / 65.0) ** 2 + ((yy - 80) / 50.0) ** 2 + ((xx - 80) / 45.0) ** 2) <= 1.0] = 13
    for cid, (cz, cy, cx, rz, ry, rx) in [
        (1, (125, 80, 80, 7, 10, 10)),
        (2, (50, 80, 80, 18, 22, 26)),
        (3, (55, 72, 80, 9, 12, 12)),
        (4, (80, 78, 80, 15, 22, 26)),
        (5, (105, 82, 80, 18, 22, 24)),
        (6, (95, 92, 65, 9, 11, 11)),
        (7, (92, 85, 98, 7, 9, 8)),
        (8, (88, 72, 92, 9, 12, 12)),
        (9, (32, 80, 80, 14, 5, 5)),
        (10, (80, 98, 80, 50, 10, 12)),
        (11, (125, 88, 60, 14, 15, 13)),
        (12, (102, 56, 98, 9, 12, 12)),
    ]:
        vol[(((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0] = cid

    t0 = time.perf_counter()
    out, rep = postprocess_label_volume(vol, sp, config=ContourPostprocessConfig(mode="calibrated", sigma_mm=0.25))
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Expected < 1.0 s on 160^3 13-class volume, took {elapsed:.3f} s"
    assert len(rep["per_structure"]) == 13
    assert out.shape == shape


def test_sync_postprocessed_case_files_preserves_nifti_headers_and_updates_dose_inputs(tmp_path: Path) -> None:
    sp_xyz = (0.129, 0.129, 0.600)
    shape_xyz = (48, 48, 24)
    affine = np.array(
        [
            [-0.129, 0.0, 0.0, 12.5],
            [0.0, -0.129, 0.0, 15.0],
            [0.0, 0.0, 0.600, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    xx, yy, zz = np.ogrid[: shape_xyz[0], : shape_xyz[1], : shape_xyz[2]]
    body = (((xx - 24) / 14.0) ** 2 + ((yy - 24) / 12.0) ** 2 + ((zz - 12) / 8.0) ** 2) <= 1.0
    lung = (((xx - 20) / 4.0) ** 2 + ((yy - 24) / 4.0) ** 2 + ((zz - 12) / 3.0) ** 2) <= 1.0
    bone = (((xx - 24) / 2.5) ** 2 + ((yy - 30) / 2.5) ** 2 + ((zz - 12) / 5.0) ** 2) <= 1.0
    tumor = (((xx - 34) / 3.5) ** 2 + ((yy - 20) / 3.5) ** 2 + ((zz - 12) / 2.5) ** 2) <= 1.0

    ct_hu = np.full(shape_xyz, -1000.0, dtype=np.float32)
    ct_hu[body] = 40.0
    ct_hu[lung] = -720.0
    ct_hu[bone] = 750.0
    ct_hu[tumor] = 120.0

    # Store CT with int16 slope/inter to verify unscaled HU restoration in dose_inputs
    slope, inter = 2.0, -1000.0
    ct_raw_i16 = np.round((ct_hu - inter) / slope).astype(np.int16)
    ct_path = tmp_path / "ct_input.nii.gz"
    ct_img = nib.Nifti1Image(ct_raw_i16, affine)
    ct_img.header.set_data_dtype(np.int16)
    ct_img.header.set_zooms(sp_xyz)
    ct_img.header.set_slope_inter(slope, inter)
    ct_img.set_sform(affine, code=1)
    ct_img.set_qform(affine, code=1)
    nib.save(ct_img, str(ct_path))

    seg_xyz = np.zeros(shape_xyz, dtype=np.uint8)
    seg_xyz[lung] = 2
    seg_xyz[bone] = 10
    seg_xyz[tumor] = 12  # deliberately slightly outside initial body test
    body_incomplete = body & (~tumor)

    seg_path = tmp_path / "mouse_seg_12class.nii.gz"
    rois_dir = tmp_path / "rois"
    bm_path = tmp_path / "body_mask.nii.gz"
    dose_dir = tmp_path / "dose_inputs"
    pp_report = {"mode": "calibrated", "sigma_mm": 0.25, "max_abs_volume_drift_pct": 0.35}

    # Mode "off" returns None without touching files
    assert (
        sync_postprocessed_case_files(
            seg_xyz,
            body_incomplete,
            sp_xyz,
            seg_nifti_path=seg_path,
            postprocess_report={"mode": "off"},
        )
        is None
    )
    assert not seg_path.exists()

    summary = sync_postprocessed_case_files(
        seg_xyz,
        body_incomplete,
        sp_xyz,
        seg_nifti_path=seg_path,
        per_structure_dir=rois_dir,
        body_mask_path=bm_path,
        dose_ready_dir=dose_dir,
        ct_nifti_path=ct_path,
        postprocess_report=pp_report,
    )
    assert summary is not None
    assert summary["postprocess_report"] == pp_report
    assert summary["body_contour"]["unenclosed_organ_voxels"] == 0
    assert summary["body_contour"]["organ_inclusion_fraction"] == 1.0

    # Verify 1:1 NIfTI header preservation and exact uint8 slope=1, inter=0
    seg_loaded = nib.load(str(seg_path))
    assert seg_loaded.shape == shape_xyz
    assert np.allclose(seg_loaded.affine, affine, atol=1e-5)
    assert tuple(round(float(z), 4) for z in seg_loaded.header.get_zooms()[:3]) == sp_xyz
    assert seg_loaded.get_data_dtype() == np.uint8
    sform_out, scode_out = seg_loaded.get_sform(coded=True)
    qform_out, qcode_out = seg_loaded.get_qform(coded=True)
    assert scode_out == 1 and qcode_out == 1
    assert np.allclose(sform_out, affine, atol=1e-5)
    assert np.allclose(qform_out, affine, atol=1e-5)
    assert np.array_equal(np.asarray(seg_loaded.dataobj), seg_xyz)

    # All 12 per-structure ROIs written
    for cid in range(1, 13):
        cname = MOUSESEG_DEFAULT_CLASS_NAMES[cid]
        roi_p = rois_dir / f"{cid:02d}_{cname}.nii.gz"
        assert roi_p.is_file()
        assert summary["structure_volumes_mm3"][cname] == pytest.approx(
            int(np.count_nonzero(seg_xyz == cid)) * float(np.prod(sp_xyz))
        )

    # Body mask guarantees 100% tumor + OAR containment
    bm_loaded = np.asarray(nib.load(str(bm_path)).dataobj) > 0
    assert np.all(bm_loaded[seg_xyz > 0])

    # dose_inputs files & JSON updated consistently
    for fname in (
        "body_mask.nii.gz",
        "ct_hu_body_masked.nii.gz",
        "kv_material_map.nii.gz",
        "mass_density_g_cm3.nii.gz",
        "dose_prep_summary.json",
    ):
        assert (dose_dir / fname).is_file()

    saved_json = json.loads((dose_dir / "dose_prep_summary.json").read_text(encoding="utf-8"))
    assert saved_json["postprocess_report"] == pp_report
    assert saved_json["structure_volumes_mm3"] == summary["structure_volumes_mm3"]
    kv_mat = np.asarray(nib.load(str(dose_dir / "kv_material_map.nii.gz")).dataobj)
    assert np.all(kv_mat[seg_xyz == 2] == 1)   # lung_air
    assert np.all(kv_mat[seg_xyz == 10] == 3)  # bone
    assert np.all(kv_mat[seg_xyz == 12] == 2)  # soft_tissue tumor enclosed in body


def test_brain_protected_and_dynamic_organ_order() -> None:
    sp = (0.20, 0.20, 0.20)
    vol = np.zeros((48, 48, 48), dtype=np.uint8)
    zz, yy, xx = np.ogrid[:48, :48, :48]

    # Map class 11 -> "brain" (with a 1-voxel pinhole) adjacent to class 12 -> "subcutaneous_tumor",
    # and remap class 1 -> "thigh_muscle" (non-protected) and class 4 -> "trachea" (hollow).
    brain = (((zz - 24) / 7.0) ** 2 + ((yy - 24) / 7.0) ** 2 + ((xx - 20) / 7.0) ** 2) <= 1.0
    tumor = (((zz - 24) / 7.0) ** 2 + ((yy - 24) / 7.0) ** 2 + ((xx - 28) / 7.0) ** 2) <= 1.0
    muscle = (((zz - 24) / 5.0) ** 2 + ((yy - 24) / 5.0) ** 2 + ((xx - 34) / 5.0) ** 2) <= 1.0
    r_trach = np.sqrt((yy - 10) ** 2 + (xx - 24) ** 2)
    trach_wall = (zz >= 12) & (zz <= 36) & (r_trach >= 2.5) & (r_trach <= 4.5)

    vol[muscle] = 1
    vol[tumor] = 12
    vol[brain] = 11
    vol[24, 24, 20] = 0  # 1-voxel pinhole inside brain should fill
    vol[trach_wall] = 4

    custom_labels = {
        1: {"name": "thigh_muscle"},
        4: {"name": "trachea"},
        11: {"name": "brain"},
        12: {"name": "subcutaneous_tumor"},
    }
    raw_brain_mask = vol == 11
    out, rep = postprocess_label_volume(
        vol,
        sp,
        labels=custom_labels,
        config=ContourPostprocessConfig(mode="calibrated", sigma_mm=0.30, conflict_policy="protect_internal_oars"),
        body_label_id=None,
    )

    assert rep["per_structure"]["brain"]["eff_sigma_mm"] == pytest.approx(0.30)
    assert rep["per_structure"]["trachea"]["eff_sigma_mm"] == pytest.approx(0.15)
    assert abs(rep["per_structure"]["brain"]["volume_drift_pct"]) < 1.5
    assert int(out[24, 24, 20]) == 11
    # Tumor (12) must not invade class 11 ("brain") or class 4 ("trachea")
    assert int(np.count_nonzero((out == 12) & raw_brain_mask)) == 0
    assert int(np.count_nonzero((out == 12) & (out == 11))) == 0
    # Trachea lumen at class 4 stays open
    assert int(np.count_nonzero(out[16:32, 9:12, 23:26] == 4)) == 0


def test_max_abs_volume_drift_excludes_tiny_specks_and_2x_stride_008mm_accuracy() -> None:
    # 1. Tiny 0.25 mm^3 speck beside a 20 mm^3 liver should not inflate max_abs_volume_drift_pct
    sp = (0.20, 0.20, 0.20)
    vol = np.zeros((48, 48, 48), dtype=np.uint8)
    zz, yy, xx = np.ogrid[:48, :48, :48]
    liver = (((zz - 24) / 8.5) ** 2 + ((yy - 24) / 8.5) ** 2 + ((xx - 24) / 8.5) ** 2) <= 1.0
    vol[liver] = 4
    vol[4:6, 4:8, 4:8] = 7  # 32 voxels = 0.256 mm^3 (< 0.5 mm^3 min_island_mm3) -> shrinks via island removal

    _, rep = postprocess_label_volume(
        vol,
        sp,
        config=ContourPostprocessConfig(mode="calibrated", sigma_mm=0.25, min_island_mm3=0.5),
        body_label_id=None,
    )
    assert rep["per_structure"]["spleen"]["raw_vol_mm3"] < 5.0
    assert rep["max_abs_volume_drift_pct"] == pytest.approx(abs(rep["per_structure"]["liver"]["volume_drift_pct"]))
    assert rep["max_abs_volume_drift_pct"] < 1.5

    # 2. High-res 0.080 mm subvolume (> 4,000,000 voxels) hits 2x strided SDF path with < 1.5% drift
    sp_08 = (0.08, 0.08, 0.08)
    shape_08 = (164, 164, 164)  # 4,410,944 voxels > 4_000_000
    z8, y8, x8 = np.ogrid[: shape_08[0], : shape_08[1], : shape_08[2]]
    sphere_08 = (((z8 - 82) * 0.08) ** 2 + ((y8 - 82) * 0.08) ** 2 + ((x8 - 82) * 0.08) ** 2) <= (2.5 ** 2)
    _, info_08 = smooth_binary_mask_calibrated(
        sphere_08,
        sp_08,
        sigma_mm=0.30,
        calibrate_volume=True,
        fill_holes=True,
        min_island_mm3=0.5,
    )
    assert abs(info_08["volume_drift_pct"]) < 1.5
