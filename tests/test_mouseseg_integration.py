"""End-to-end integration tests for MouseSeg-CPU, contour post-processing, and kV TOPAS prep.

Covers:
  - Pure-CPU ONNX Runtime execution (``CPUExecutionProvider`` only, zero ``torch`` import,
    zero network access, plus vendored fallback when external ``MOUSESEG_ROOT`` is absent).
  - Thread-safe singleton engine reuse (``get_mouseseg_engine`` returns identical instance
    and ``InferenceSession`` while updating mutable thresholds/policies in-place).
  - Model variants (``clean_int8``, ``clean_fp32``, ``degraded_int8``) and standalone CLI
    (``run_mouseseg_cli`` invoking ``segment_mouse.py --model ...``).
  - Exact 1:1 native NIfTI grid preservation and broken unit ``sform=eye(4)`` repair on a
    mouse micro-CT with a planted subcutaneous flank nodule (class ``12: subcutaneous_tumor``),
    verifying ``mouse_seg_12class.nii.gz``, ``rois/01..12``, and all 5 ``dose_inputs/`` files.
  - Orientation QC on valid and inverted scans, plus full TPS GUI flow:
    ``MainWindow`` -> ``AutoSegmentationPanel`` (with ``Contour Post-Processing``) ->
    ``CT`` / ``Collimator`` / ``DVH`` / ``MonteCarloPanel._compose_topas_text`` ->
    ``session.save_study`` / ``session.load_study`` round-trip.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import generate_binary_structure, label as cc_label

from test_ui_smooth import REPO, _app, _settle  # configures QT_API / VTK first

from PySide6.QtWidgets import QMessageBox, QToolButton

from extensions.auto_segmentation import AutoSegmentationPanel
from main_window import MainWindow
from panels import auto_seg_engine as seg
from panels.monte_carlo import MonteCarloPanel
import session
import theme
import utils


DATA_DIR = Path(REPO) / "data"
PHSP_TEMPLATE = DATA_DIR / "topas_templates" / "phsp_template_default.txt"
ONEDRIVE_MOUSE_CT = Path(
    "/Users/joeys/Library/CloudStorage/OneDrive-UW-Madison/"
    "Research/MouseTumor/LRmaskAI/data/KPSarcoma_m4_T01_CT.crop.nii.gz"
)
ONEDRIVE_FLANK_TUMOR_CT = Path(
    "/Users/joeys/Library/CloudStorage/OneDrive-UW-Madison/"
    "Research/MouseTumor/LRmaskAI/data/KPSarcoma_m3_T04_CT.crop.nii.gz"
)


def _build_synthetic_mouse_ct_xyz(
    shape: tuple[int, int, int] = (96, 96, 96),
    spacing_mm: float = 0.20,
    *,
    noise_sigma_hu: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Build a canonical LPS (X=L, Y=P, Z=S) mouse micro-CT with OARs, cradle, and flank tumor."""
    nx, ny, nz = shape
    hu = np.full(shape, -1000.0, dtype=np.float32)
    x, y, z = np.meshgrid(
        (np.arange(nx, dtype=np.float32) - nx * 0.5) * spacing_mm,
        (np.arange(ny, dtype=np.float32) - ny * 0.5) * spacing_mm,
        (np.arange(nz, dtype=np.float32) - nz * 0.5) * spacing_mm,
        indexing="ij",
    )

    body = ((x / 6.0) ** 2 + (y / 5.0) ** 2 + (z / 8.0) ** 2) <= 1.0
    hu[body] = 40.0

    # Detached posterior plastic/foam cradle (+Y in LPS) — stripped by kV body mask
    cradle = (y >= 7.4) & (y <= 8.6) & (np.abs(x) <= 7.5) & (np.abs(z) <= 8.0)
    hu[cradle] = -250.0

    # Cranial bilateral lungs (-700 HU) and anterior heart (+55 HU)
    lung_l = (((x - 2.2) / 1.8) ** 2 + ((y + 0.5) / 2.0) ** 2 + ((z - 2.5) / 2.5) ** 2) <= 1.0
    lung_r = (((x + 2.2) / 1.8) ** 2 + ((y + 0.5) / 2.0) ** 2 + ((z - 2.5) / 2.5) ** 2) <= 1.0
    hu[lung_l | lung_r] = -700.0
    heart = ((x / 1.5) ** 2 + ((y + 1.2) / 1.5) ** 2 + ((z - 2.0) / 1.6) ** 2) <= 1.0
    hu[heart] = 55.0

    # Dorsal spine (+Y in LPS, +900 HU), liver (+65 HU), and caudal bladder (+10 HU)
    spine = ((x / 1.0) ** 2 + ((y - 2.8) / 1.0) ** 2 + (z / 7.0) ** 2) <= 1.0
    hu[spine] = 900.0
    liver = ((x / 3.5) ** 2 + ((y + 0.5) / 2.5) ** 2 + ((z + 1.0) / 2.0) ** 2) <= 1.0
    hu[liver & ~spine] = 65.0
    bladder = ((x / 1.6) ** 2 + ((y + 1.5) / 1.6) ** 2 + ((z + 5.5) / 1.6) ** 2) <= 1.0
    hu[bladder] = 10.0

    # Protruding subcutaneous flank nodule on flank (+X)
    nodule = (((x - 6.2) / 2.2) ** 2 + (y / 2.0) ** 2 + ((z + 2.0) / 2.2) ** 2) <= 1.0
    hu[nodule] = 75.0

    if noise_sigma_hu > 0.0:
        rng = np.random.RandomState(seed)
        hu = np.clip(hu + rng.normal(0.0, noise_sigma_hu, size=shape).astype(np.float32), -1024.0, 3000.0)
    return hu


def _write_mouse_nifti(
    path: Path,
    vol_xyz: np.ndarray,
    spacing_mm: float = 0.20,
    *,
    broken_unit_sform: bool = False,
) -> Path:
    """Save a canonical-LPS mouse NIfTI with optional broken unit ``sform=eye(4)`` and real ``qform``."""
    nx, ny, nz = vol_xyz.shape
    origin_lps = (-0.5 * nx * spacing_mm, -0.5 * ny * spacing_mm, -0.5 * nz * spacing_mm)
    qform = utils.lps_to_nifti_ras_affine(
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (spacing_mm, spacing_mm, spacing_mm),
        origin_lps,
    )

    if broken_unit_sform:
        nii = nib.Nifti1Image(vol_xyz.astype(np.float32), np.eye(4))
        nii.set_qform(qform, code=1)
        nii.set_sform(np.eye(4), code=1)
    else:
        nii = nib.Nifti1Image(vol_xyz.astype(np.float32), qform)
        nii.set_qform(qform, code=1)
        nii.set_sform(qform, code=1)

    nii.header.set_data_dtype(np.float32)
    nii.header.set_zooms((spacing_mm, spacing_mm, spacing_mm))
    nii.header.set_slope_inter(1.0, 0.0)
    nib.save(nii, str(path))
    return path


def _write_matching_rtdose_dcm(path: Path, dose_zyx: np.ndarray, nifti_path: Path) -> Path:
    """Write a canonical LPS RTDOSE DICOM matching the repaired NIfTI geometry."""
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid

    _, sp, org, *_ = utils.read_nifti_arrays(str(nifti_path))
    nz, ny, nx = dose_zyx.shape
    max_gy = max(float(np.max(dose_zyx)), 1e-6)
    scaling = max_gy / 60000.0
    pix_u16 = np.clip(np.round(dose_zyx / scaling), 0, 65535).astype(np.uint16)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTDoseStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(path), Dataset(), file_meta=meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = int(ny)
    ds.Columns = int(nx)
    ds.NumberOfFrames = str(int(nz))
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = f"{scaling:.10g}"
    ds.ImagePositionPatient = [float(org[0]), float(org[1]), float(org[2])]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [float(sp[1]), float(sp[0])]
    ds.GridFrameOffsetVector = [float(k * sp[2]) for k in range(nz)]
    ds.PixelData = pix_u16.tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_dummy_phsp(tmp_path: Path, stem: str = "test_beam", orig_hist: int = 100) -> Path:
    phsp = tmp_path / f"{stem}.phsp"
    hdr = tmp_path / f"{stem}.header"
    phsp.write_text("0.0 0.0 57.4 0.0 0.0 13.8 1.0 11 0 1\n", encoding="utf-8")
    hdr.write_text(
        "TOPAS ASCII Phase Space\n\n"
        f"Number of Original Histories: {orig_hist}\n"
        f"Number of Original Histories that Reached Phase Space: {orig_hist}\n"
        f"Number of Scored Particles: {orig_hist + 10}\n",
        encoding="utf-8",
    )
    return phsp


def test_pure_cpu_onnx_zero_torch_and_zero_network(tmp_path):
    """Verify pure CPUExecutionProvider ONNX execution without torch or network sockets."""
    ct_path = _write_mouse_nifti(tmp_path / "cpu_only_ct.nii.gz", _build_synthetic_mouse_ct_xyz((64, 64, 64)))
    case_dir = tmp_path / "vendored_case"

    probe_code = """
import socket, sys
from pathlib import Path

sys.modules["torch"] = None
class _NoNetSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Network access blocked")
    def connect(self, *args, **kwargs):
        raise RuntimeError("Network access blocked")
socket.socket = _NoNetSocket
def _no_create_connection(*args, **kwargs):
    raise RuntimeError("Network access blocked")
socket.create_connection = _no_create_connection

from panels import auto_seg_engine as seg
from panels import contour_postprocess as cpp

assert sys.modules["torch"] is None
eng = seg.get_mouseseg_engine("clean_int8", intra_op_threads=2)
providers = eng.session.get_providers()
assert providers == ["CPUExecutionProvider"], f"Unexpected providers: {providers}"
out = seg.run_mouseseg_segmentation(
    source_nifti_path=Path(sys.argv[1]),
    ct_nifti_unmodified=True,
    case_dir=Path(sys.argv[2]),
    model_variant_or_path="clean_int8",
    intra_op_threads=2,
    postprocess_mode="calibrated",
)
assert sys.modules["torch"] is None
assert out.seg_nifti_path.is_file()
assert out.postprocess_report["mode"] == "calibrated"
print("OK_PURE_CPU")
"""
    env = {
        **os.environ,
        "PYTHONPATH": REPO,
        # Force vendored panels/mouseseg_inference.py and models/mouseseg/ fallback
        "MOUSESEG_ROOT": str(tmp_path / "absent_mouseseg_root"),
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(ct_path), str(case_dir)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "OK_PURE_CPU" in proc.stdout


def test_mouseseg_singleton_reuse_and_in_place_updates():
    """Verify get_mouseseg_engine reuses InferenceSession and updates mutable settings."""
    seg.clear_mouseseg_engine_cache()
    e1 = seg.get_mouseseg_engine(
        "clean_int8",
        intra_op_threads=2,
        inter_op_threads=1,
        graph_opt_level="all",
        batch_size=8,
        tumor_threshold=0.50,
        conflict_policy="protect_internal_oars",
        min_tumor_vol_mm3=0.0,
        enable_body_crop=True,
        orientation_mode="auto",
    )
    e2 = seg.get_mouseseg_engine(
        "clean_int8",
        intra_op_threads=2,
        inter_op_threads=1,
        graph_opt_level="all",
        batch_size=4,
        tumor_threshold=0.35,
        conflict_policy="probability_margin",
        min_tumor_vol_mm3=1.5,
        enable_body_crop=False,
        orientation_mode="header",
    )
    assert e1 is e2
    assert e1.session is e2.session
    assert e2.session.get_providers() == ["CPUExecutionProvider"]
    assert e2.batch_size == 4
    assert e2.tumor_threshold == pytest.approx(0.35)
    assert e2.conflict_policy == "probability_margin"
    assert e2.min_tumor_vol_mm3 == pytest.approx(1.5)
    assert e2.enable_body_crop is False
    assert e2.orientation_mode == "header"

    e3 = seg.get_mouseseg_engine("degraded_int8", intra_op_threads=2, inter_op_threads=1)
    assert e3 is not e1
    seg.clear_mouseseg_engine_cache()


def test_mouseseg_model_variants_and_cli(tmp_path):
    """Verify clean_int8, clean_fp32, degraded_int8, and standalone segment_mouse.py CLI."""
    clean_ct = _write_mouse_nifti(
        tmp_path / "clean_mouse.nii.gz",
        _build_synthetic_mouse_ct_xyz((80, 80, 80), 0.20, noise_sigma_hu=0.0),
    )
    noisy_ct = _write_mouse_nifti(
        tmp_path / "noisy_mouse.nii.gz",
        _build_synthetic_mouse_ct_xyz((80, 80, 80), 0.20, noise_sigma_hu=45.0),
    )

    for variant, src_ct in (
        ("clean_int8", clean_ct),
        ("clean_fp32", clean_ct),
        ("degraded_int8", noisy_ct),
    ):
        if not seg.mouseseg_model_available(variant):
            continue
        out = seg.run_mouseseg_segmentation(
            source_nifti_path=src_ct,
            ct_nifti_unmodified=True,
            case_dir=tmp_path / f"case_{variant}",
            model_variant_or_path=variant,
            intra_op_threads=2,
            postprocess_mode="off",
        )
        assert out.seg_nifti_path.is_file()
        assert out.seg_uint8_native.shape == (80, 80, 80)
        assert set(np.unique(out.seg_uint8_native).tolist()).issubset(set(range(13)))
        assert np.any(out.seg_uint8_native > 0)

    if seg.mouseseg_cli_available():
        cli_out = seg.run_mouseseg_cli(
            source_nifti_path=clean_ct,
            ct_nifti_unmodified=True,
            case_dir=tmp_path / "case_cli",
            model_variant_or_path="clean_int8",
            intra_op_threads=2,
            postprocess_mode="calibrated",
        )
        assert cli_out.seg_nifti_path.is_file()
        assert (cli_out.case_dir / "seg_report.json").is_file()
        assert cli_out.dose_ready_dir is not None and cli_out.dose_ready_dir.is_dir()
        assert cli_out.postprocess_report is not None
        assert cli_out.postprocess_report["mode"] == "calibrated"


def test_exact_native_nifti_grid_unit_sform_repair_and_dose_inputs(tmp_path):
    """Verify unit-sform repair, class 12 GTV, 1:1 NIfTI grid, ROIs, and all 5 dose_inputs."""
    vol_xyz = _build_synthetic_mouse_ct_xyz((96, 96, 96), 0.20)
    in_path = _write_mouse_nifti(
        tmp_path / "broken_unit_sform_mouse.nii.gz",
        vol_xyz,
        0.20,
        broken_unit_sform=True,
    )

    in_nii = nib.load(str(in_path))
    repaired_aff, was_repaired = utils.repair_nifti_unit_sform_if_needed(in_nii)
    assert was_repaired is True
    assert tuple(round(float(v), 4) for v in nib.affines.voxel_sizes(repaired_aff)[:3]) == (0.2, 0.2, 0.2)

    case_dir = tmp_path / "case_unit_sform"
    out = seg.run_mouseseg_segmentation(
        source_nifti_path=in_path,
        ct_nifti_unmodified=True,
        case_dir=case_dir,
        model_variant_or_path="clean_int8",
        intra_op_threads=2,
        write_per_structure=True,
        prepare_kv_dose_inputs=True,
        postprocess_mode="calibrated",
        smooth_sigma_mm=0.25,
        calibrate_volume=True,
        fill_holes=True,
        min_island_mm3=0.5,
    )

    assert out.report["repaired_unit_sform"] is True
    assert out.report["input_spacing_mm"] == pytest.approx([0.2, 0.2, 0.2], abs=1e-4)
    assert out.postprocess_report is not None
    assert out.postprocess_report["mode"] == "calibrated"
    assert abs(out.postprocess_report["per_structure"]["subcutaneous_tumor"]["volume_drift_pct"]) <= 1.0
    assert out.postprocess_report["max_abs_volume_drift_pct"] <= 2.5

    def _assert_same_grid(nii_file: Path) -> nib.Nifti1Image:
        assert nii_file.is_file(), f"Missing output NIfTI: {nii_file}"
        loaded = nib.load(str(nii_file))
        assert loaded.shape == in_nii.shape
        assert np.allclose(loaded.get_qform(), in_nii.get_qform(), atol=1e-5)
        rep, _ = utils.repair_nifti_unit_sform_if_needed(loaded)
        assert np.allclose(rep, repaired_aff, atol=1e-5)
        assert tuple(round(float(v), 4) for v in nib.affines.voxel_sizes(rep)[:3]) == (0.2, 0.2, 0.2)
        return loaded

    seg_nii = _assert_same_grid(case_dir / "mouse_seg_12class.nii.gz")
    assert seg_nii.get_data_dtype() == np.uint8
    seg_arr = np.asanyarray(seg_nii.dataobj).astype(np.uint8)
    uniq = set(np.unique(seg_arr).tolist())
    assert uniq.issubset(set(range(13)))
    assert 12 in uniq, f"Expected subcutaneous_tumor class 12 in seg, got {uniq}"

    # Verify all 12 individual ROI masks match the input grid 1:1
    for cid, meta in seg.MOUSESEG_12CLASS_LABELS.items():
        roi_p = case_dir / "rois" / f"{cid:02d}_{meta['name']}.nii.gz"
        roi_nii = _assert_same_grid(roi_p)
        roi_arr = np.asanyarray(roi_nii.dataobj)
        assert set(np.unique(roi_arr).tolist()).issubset({0, 1})
    assert np.any(np.asanyarray(nib.load(str(case_dir / "rois" / "12_subcutaneous_tumor.nii.gz")).dataobj) > 0)

    # Verify all 5 kV dose_inputs/ files
    ddir = case_dir / "dose_inputs"
    body_nii = _assert_same_grid(ddir / "body_mask.nii.gz")
    ct_masked_nii = _assert_same_grid(ddir / "ct_hu_body_masked.nii.gz")
    kv_mat_nii = _assert_same_grid(ddir / "kv_material_map.nii.gz")
    rho_nii = _assert_same_grid(ddir / "mass_density_g_cm3.nii.gz")
    summary_path = ddir / "dose_prep_summary.json"
    assert summary_path.is_file()

    body_arr = np.asanyarray(body_nii.dataobj).astype(np.uint8)
    ct_masked_arr = np.asanyarray(ct_masked_nii.dataobj).astype(np.float32)
    kv_mat_arr = np.asanyarray(kv_mat_nii.dataobj).astype(np.uint8)
    rho_arr = np.asanyarray(rho_nii.dataobj).astype(np.float32)

    assert set(np.unique(body_arr).tolist()).issubset({0, 1})
    assert np.all(body_arr[seg_arr > 0] == 1), "body_mask must enclose 100% of OAR + GTV"
    # Detached posterior cradle at y index 85..91 (7.4..8.6 mm in LPS) must be stripped
    assert int(np.count_nonzero(body_arr[:, 85:91, :])) == 0

    assert np.allclose(ct_masked_arr[body_arr == 0], -1000.0, atol=1e-4)
    assert np.allclose(ct_masked_arr[body_arr == 1], vol_xyz[body_arr == 1], atol=1e-3)

    assert set(np.unique(kv_mat_arr).tolist()).issubset({0, 1, 2, 3})
    assert np.all(kv_mat_arr[body_arr == 0] == 0)

    assert float(np.min(rho_arr)) >= 0.0012 - 1e-6
    assert float(np.max(rho_arr)) <= 2.20 + 1e-6
    assert np.allclose(rho_arr[body_arr == 0], 0.0012, atol=1e-6)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["input_shape"] == [96, 96, 96]
    assert summary["voxel_spacing_mm"] == pytest.approx([0.2, 0.2, 0.2], abs=1e-4)
    assert summary["body_contour"]["organ_inclusion_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert summary["postprocess_report"]["mode"] == "calibrated"


def test_orientation_qc_detects_inverted_pose(tmp_path):
    """Verify orientation_qc flags cranial-caudal/dorsal-ventral inversions in header mode."""
    vol_xyz = _build_synthetic_mouse_ct_xyz((96, 96, 96), 0.20)
    # Invert both AP (Y) and SI (Z) relative to header affine
    inverted_xyz = np.ascontiguousarray(vol_xyz[:, ::-1, ::-1])
    inv_path = _write_mouse_nifti(tmp_path / "inverted_mouse.nii.gz", inverted_xyz, 0.20)

    out_hdr = seg.run_mouseseg_segmentation(
        source_nifti_path=inv_path,
        ct_nifti_unmodified=True,
        case_dir=tmp_path / "case_inv_hdr",
        model_variant_or_path="clean_int8",
        orientation_mode="header",
        intra_op_threads=2,
    )
    assert isinstance(out_hdr.orientation_qc, dict)
    assert out_hdr.orientation_qc.get("plausible") is False
    assert len(out_hdr.orientation_qc.get("warnings") or []) >= 1

    out_auto = seg.run_mouseseg_segmentation(
        source_nifti_path=inv_path,
        ct_nifti_unmodified=True,
        case_dir=tmp_path / "case_inv_auto",
        model_variant_or_path="clean_int8",
        orientation_mode="auto",
        intra_op_threads=2,
    )
    assert isinstance(out_auto.orientation_qc, dict)
    assert out_auto.orientation_qc.get("orientation_mode") == "auto"


def test_mouseseg_tps_gui_end_to_end_collimator_dvh_mc_topas_and_session(tmp_path, monkeypatch):
    """Verify MouseSeg + Contour Post-Processing + CT/Collimator/DVH/MC TOPAS + Session round-trip."""
    studies_cfg = tmp_path / "viewer_config.yaml"
    studies_dir = tmp_path / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(session, "_CONFIG_FILE", studies_cfg)
    session.set_studies_dir(studies_dir)
    monkeypatch.setattr(MonteCarloPanel, "_CFG_PATH", tmp_path / "mc_config.json")
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: QMessageBox.Ok)

    vol_xyz = _build_synthetic_mouse_ct_xyz((96, 96, 96), 0.20)
    ct_path = _write_mouse_nifti(
        tmp_path / "gui_mouse_ct.nii.gz",
        vol_xyz,
        0.20,
        broken_unit_sform=True,
    )
    # Dose grid in canonical LPS (Z, Y, X) delivering 10 Gy inside mouse tissue
    vol_zyx = np.transpose(vol_xyz, (2, 1, 0))
    dose_zyx = np.where(vol_zyx > -400.0, 10.0, 0.1).astype(np.float32)
    dose_path = _write_matching_rtdose_dcm(tmp_path / "gui_mouse_dose.dcm", dose_zyx, ct_path)

    app = _app()
    theme.apply_theme(app)

    w = MainWindow()
    w.resize(1380, 880)
    w.show()
    _settle(app, 4)
    w2 = None
    try:
        ct = w.ct_panel
        cc = w.cc_panel
        mc = w.mc_panel
        dvh = w.dvh_panel
        seg_panel = w.extension_panels["seg"]
        assert isinstance(seg_panel, AutoSegmentationPanel)

        monkeypatch.setattr(
            seg_panel,
            "_default_mouseseg_case_dir",
            lambda: str(tmp_path / "mouseseg_case"),
        )

        ct._load_path(str(ct_path))
        ct._on_load_rtdose_path(str(dose_path))
        _settle(app, 4)

        w.navigate_to("seg")
        _settle(app, 3)

        # MouseSeg is default backend (index 0)
        assert seg_panel._backend_key() == "mouseseg"
        assert seg_panel.postprocess_mode_combo.currentText() == "Calibrated Smooth"
        seg_panel.threads_spin.setValue(2)
        seg_panel.smooth_sigma_spin.setValue(0.25)
        seg_panel.calibrate_vol_cb.setChecked(True)
        seg_panel.fill_holes_cb.setChecked(True)
        seg_panel.min_island_spin.setValue(0.50)

        masks = seg_panel.run_segmentation_sync()
        _settle(app, 3)

        assert "subcutaneous_tumor" in masks
        assert isinstance(seg_panel._orientation_qc, dict)
        assert "plausible" in seg_panel._orientation_qc
        assert "warnings" in seg_panel._orientation_qc
        assert seg_panel._postprocess_report is not None
        assert seg_panel._postprocess_report["mode"] == "calibrated"
        assert abs(seg_panel._postprocess_report["per_structure"]["subcutaneous_tumor"]["volume_drift_pct"]) <= 1.0
        assert seg_panel._postprocess_report["max_abs_volume_drift_pct"] <= 2.5
        assert "ΔV <=" in seg_panel.postprocess_lbl.text()

        # Live contour post-processing switch on cached raw masks (zero ONNX re-run)
        raw_snapshot = {k: v.copy() for k, v in seg_panel._raw_masks.items()}
        seg_panel.postprocess_mode_combo.setCurrentText("Gaussian SDF")
        seg_panel.smooth_sigma_spin.setValue(0.35)
        _settle(app, 2)
        assert seg_panel._postprocess_report["mode"] == "gaussian"
        seg_panel.postprocess_mode_combo.setCurrentText("Calibrated Smooth")
        seg_panel.smooth_sigma_spin.setValue(0.25)
        _settle(app, 2)
        assert seg_panel._postprocess_report["mode"] == "calibrated"
        for k, arr in raw_snapshot.items():
            assert np.array_equal(seg_panel._raw_masks[k], arr)

        # subcutaneous_tumor is auto-selected in PTV combo when present
        assert seg_panel.set_ptv_combo.currentText() == "subcutaneous_tumor"

        # Import to CT, Collimator, DVH, and Monte Carlo
        imported = seg_panel.import_to_workspace()
        _settle(app, 3)
        assert "subcutaneous_tumor" in imported
        assert ct.ptv_name == "subcutaneous_tumor"

        ct_dims = tuple(int(d) for d in ct.image.GetDimensions())
        ct_sp = tuple(float(s) for s in ct.image.GetSpacing())
        ct_org = tuple(float(o) for o in ct.image.GetOrigin())
        for name in imported:
            assert name in ct.structures
            vmask = ct.structures[name]["vtk_mask"]
            assert tuple(int(d) for d in vmask.GetDimensions()) == ct_dims
            assert tuple(float(s) for s in vmask.GetSpacing()) == pytest.approx(ct_sp, abs=1e-5)
            assert tuple(float(o) for o in vmask.GetOrigin()) == pytest.approx(ct_org, abs=1e-5)

        # Collimator receives imported structures and extracts BEV aperture for subcutaneous_tumor
        cc.sync_from_ct()
        _settle(app, 2)
        assert "subcutaneous_tumor" in cc.bev_contours
        assert cc._ptv_display == "subcutaneous_tumor"
        assert cc.ptv_label.text() == "subcutaneous_tumor"
        cc._on_extract_bev(silent=True)
        assert len(cc.bev_points) >= 3

        # DVH computes stats for imported structures
        w.navigate_to("dvh")
        _settle(app, 3)
        assert "subcutaneous_tumor" in dvh._dvhs
        assert dvh._dvhs["subcutaneous_tumor"]["mean"] > 5.0

        # Monte Carlo received kV dose prep
        assert mc.use_kv_dose_prep is True
        assert Path(mc.kv_dose_prep_dir) == tmp_path / "mouseseg_case" / "dose_inputs"

        mc_out_dir = tmp_path / "mc_kv_out"
        mc_out_dir.mkdir(parents=True, exist_ok=True)
        phsp = _write_dummy_phsp(tmp_path)
        mc._rb_phsp_mode.setChecked(True)
        mc.set_template_file(str(PHSP_TEMPLATE), save=False)
        mc.set_phsp_file(str(phsp), save=False)
        mc.set_output_dir(str(mc_out_dir), save=False)
        composed = mc._compose_topas_text(preview=False, dry_run=False)
        assert composed is not None
        assert "dicom_kv_body_masked" in composed

        kv_dcm_dir = mc_out_dir / "dicom_kv_body_masked"
        kv_mat_txt = mc_out_dir / "kv_microct_hu_materials.txt"
        assert kv_dcm_dir.is_dir() and any(kv_dcm_dir.glob("*.dcm"))
        assert kv_mat_txt.is_file()
        mat_txt = kv_mat_txt.read_text(encoding="utf-8")
        assert "G4_TISSUE_SOFT_ICRP" in mat_txt
        assert "G4_BONE_COMPACT_ICRU" in mat_txt

        # Verify exported kV masked DICOM has -1000 HU outside body_mask
        dcm_arr_zyx, *_ = utils.read_dicom_arrays(str(kv_dcm_dir))
        body_nii = nib.load(str(Path(mc.kv_dose_prep_dir) / "body_mask.nii.gz"))
        body_zyx = np.transpose(np.asanyarray(body_nii.dataobj) > 0, (2, 1, 0))
        assert dcm_arr_zyx.shape == body_zyx.shape
        assert np.all(dcm_arr_zyx[~body_zyx] == -1000)

        # Study save / load round-trip preserves kv_dose_prep_dir, use_kv_dose_prep, and postprocess settings
        study_yaml = session.save_study("mouseseg_e2e_study", w)

        w2 = MainWindow()
        w2.resize(1380, 880)
        w2.show()
        _settle(app, 3)
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)
        session.load_study(study_yaml, w2)
        _settle(app, 4)

        assert w2.mc_panel.kv_dose_prep_dir == str(mc.kv_dose_prep_dir)
        assert w2.mc_panel.use_kv_dose_prep is True
        seg2 = w2.extension_panels["seg"]
        assert seg2.postprocess_mode_combo.currentText() == "Calibrated Smooth"
        assert seg2.smooth_sigma_spin.value() == pytest.approx(0.25)
        assert seg2.calibrate_vol_cb.isChecked() is True
        assert seg2.fill_holes_cb.isChecked() is True
        assert seg2.min_island_spin.value() == pytest.approx(0.50)
    finally:
        if w2 is not None:
            w2.ct_panel.cleanup()
            w2.close()
        w.ct_panel.cleanup()
        w.close()
        _settle(app, 2)


def test_mouseseg_presets_dynamic_labels_and_singleton_tps_runner(tmp_path):
    """Verify TUMOR_PRESETS, dynamic ONNX class-map resolution, and run_tps_mouse_segmentation singleton reuse."""
    assert seg.MODEL_CLEAN_25D_INT8.is_file()
    assert seg.MODEL_LOWDOSE_2D_INT8.is_file()
    assert set(seg.TUMOR_PRESETS.keys()) == {
        "gtv_sensitivity",
        "gtv_small_lesion",
        "gtv_conformal",
        "healthy_screening",
    }
    assert seg.TUMOR_PRESETS["gtv_sensitivity"] == {"tumor_threshold": 0.01, "min_tumor_vol_mm3": 15.0}
    assert seg.TUMOR_PRESETS["gtv_small_lesion"] == {"tumor_threshold": 0.01, "min_tumor_vol_mm3": 5.0}
    assert seg.TUMOR_PRESETS["gtv_conformal"] == {"tumor_threshold": 0.90, "min_tumor_vol_mm3": 15.0}
    assert seg.TUMOR_PRESETS["healthy_screening"] == {"tumor_threshold": 0.995, "min_tumor_vol_mm3": 30.0}

    ct_path = _write_mouse_nifti(
        tmp_path / "preset_mouse.nii.gz",
        _build_synthetic_mouse_ct_xyz((64, 64, 64), 0.20),
        0.20,
    )

    seg.clear_mouseseg_engine_cache()
    base_eng = seg.get_mouseseg_engine("clean_int8", intra_op_threads=2)
    base_sess = base_eng.session

    dyn_labels = seg.get_mouseseg_labels_from_engine(base_eng, include_body=True)
    for cid, cname in base_eng.all_class_names.items():
        if int(cid) == 0:
            continue
        assert int(cid) in dyn_labels
        assert dyn_labels[int(cid)]["name"] == cname
    assert 13 in dyn_labels and dyn_labels[13]["name"] == "body"

    for preset_name, exp in (
        ("gtv_sensitivity", (0.01, 15.0)),
        ("gtv_conformal", (0.90, 15.0)),
        ("healthy_screening", (0.995, 30.0)),
    ):
        res = seg.run_tps_mouse_segmentation(
            ct_path,
            tmp_path / f"seg_{preset_name}.nii.gz",
            preset=preset_name,
            model_variant_or_path="clean_int8",
            intra_op_threads=2,
        )
        assert base_eng.session is base_sess
        assert float(base_eng.tumor_threshold) == pytest.approx(exp[0])
        assert float(base_eng.min_tumor_vol_mm3) == pytest.approx(exp[1])
        cur_eng = seg.get_mouseseg_engine(
            "clean_int8",
            intra_op_threads=2,
            tumor_threshold=exp[0],
            min_tumor_vol_mm3=exp[1],
        )
        assert cur_eng is base_eng
        assert cur_eng.session is base_sess
        assert res["preset"] == preset_name
        assert res["tumor_threshold"] == pytest.approx(exp[0])
        assert res["min_tumor_vol_mm3"] == pytest.approx(exp[1])
        assert res["labels"][12]["name"] == "subcutaneous_tumor"


def test_gtv_seed_and_single_lesion_filter_preserves_seeded_or_largest(tmp_path):
    """Verify seed_ijk and keep_single_gtv=True filter multi-component label 12 cleanly and sync outputs."""
    vol_xyz = _build_synthetic_mouse_ct_xyz((96, 96, 96), 0.20)
    # Add a smaller secondary subcutaneous nodule on the opposite flank (-X, -Z)
    nx, ny, nz = vol_xyz.shape
    sp = 0.20
    x, y, z = np.meshgrid(
        (np.arange(nx, dtype=np.float32) - nx * 0.5) * sp,
        (np.arange(ny, dtype=np.float32) - ny * 0.5) * sp,
        (np.arange(nz, dtype=np.float32) - nz * 0.5) * sp,
        indexing="ij",
    )
    sec_nodule = (((x + 6.2) / 1.5) ** 2 + (y / 1.5) ** 2 + ((z - 2.0) / 1.6) ** 2) <= 1.0
    vol_xyz[sec_nodule] = 75.0
    sec_ijk = tuple(int(round(float(np.mean(c)))) for c in np.where(sec_nodule))
    ct_path = _write_mouse_nifti(tmp_path / "two_tumors.nii.gz", vol_xyz, sp)

    # 1. keep_single_gtv=False, seed_ijk=None -> both components present
    both_seg = tmp_path / "both_seg.nii.gz"
    res_both = seg.run_tps_mouse_segmentation(
        ct_path,
        both_seg,
        preset="gtv_small_lesion",
        keep_single_gtv=False,
        seed_ijk=None,
        intra_op_threads=2,
    )
    both_arr = np.asanyarray(nib.load(str(both_seg)).dataobj)
    lbl_b, n_both = cc_label(both_arr == 12, structure=generate_binary_structure(3, 3))
    assert n_both >= 2, f"Expected >=2 tumor components before filtering, got {n_both}"
    assert res_both["gtv_filter_qc"]["applied"] is False
    comp_sizes = sorted(
        [(int(np.count_nonzero(lbl_b == cid)), cid) for cid in range(1, n_both + 1)],
        reverse=True,
    )
    largest_b_pts = np.argwhere(lbl_b == comp_sizes[0][1])
    second_b_pts = np.argwhere(lbl_b == comp_sizes[1][1])
    sec_ijk = tuple(int(v) for v in second_b_pts[len(second_b_pts) // 2])

    # 2. keep_single_gtv=True, seed_ijk=None -> only largest component remains and ROI/summary sync
    largest_seg = tmp_path / "largest_seg.nii.gz"
    rois_dir = tmp_path / "largest_rois"
    dose_dir = tmp_path / "largest_dose"
    res_largest = seg.run_tps_mouse_segmentation(
        ct_path,
        largest_seg,
        preset="gtv_small_lesion",
        keep_single_gtv=True,
        seed_ijk=None,
        per_structure_dir=rois_dir,
        dose_ready_dir=dose_dir,
        intra_op_threads=2,
    )
    l_arr = np.asanyarray(nib.load(str(largest_seg)).dataobj)
    lbl_l, n_l = cc_label(l_arr == 12, structure=generate_binary_structure(3, 3))
    assert n_l == 1
    assert res_largest["gtv_filter_qc"]["applied"] is True
    assert res_largest["gtv_filter_qc"]["n_components_before"] >= 2
    assert res_largest["gtv_filter_qc"]["n_components_after"] == 1
    assert res_largest["gtv_filter_qc"]["dropped_voxels"] > 0
    assert res_largest["gtv_filter_qc"]["selection_mode"] == "largest"
    cx_l = float(np.mean(np.where(lbl_l == 1)[0]))
    assert cx_l > 48.0  # primary +X flank nodule
    roi12 = np.asanyarray(nib.load(str(rois_dir / "12_subcutaneous_tumor.nii.gz")).dataobj) > 0
    assert np.array_equal(roi12, l_arr == 12)
    summary = json.loads((dose_dir / "dose_prep_summary.json").read_text(encoding="utf-8"))
    assert summary["structure_volumes_mm3"]["subcutaneous_tumor"] == pytest.approx(
        res_largest["structure_volumes_mm3"]["subcutaneous_tumor"], rel=1e-4
    )

    # 3. seed_ijk inside secondary (-X) nodule -> keeps ONLY seeded secondary component
    seeded_seg = tmp_path / "seeded_seg.nii.gz"
    res_seeded = seg.run_tps_mouse_segmentation(
        ct_path,
        seeded_seg,
        preset="gtv_small_lesion",
        keep_single_gtv=True,
        seed_ijk=sec_ijk,
        intra_op_threads=2,
    )
    s_arr = np.asanyarray(nib.load(str(seeded_seg)).dataobj)
    lbl_s, n_s = cc_label(s_arr == 12, structure=generate_binary_structure(3, 3))
    assert n_s == 1
    assert res_seeded["gtv_filter_qc"]["selection_mode"] in {"seed_exact", "seed_3x3x3"}
    assert int(np.count_nonzero(lbl_s == 1)) == comp_sizes[1][0]
    assert not np.array_equal(s_arr == 12, l_arr == 12)
    assert int(s_arr[sec_ijk]) == 12


def test_gui_tumor_presets_seed_picker_isocenter_and_state_persistence(tmp_path):
    """Verify AutoSegmentationPanel presets, seed picker, Isocenter button, open postprocess drawer, and state round-trip."""
    ct_path = _write_mouse_nifti(
        tmp_path / "seed_gui_mouse.nii.gz",
        _build_synthetic_mouse_ct_xyz((96, 96, 96), 0.20),
        0.20,
    )
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1380, 880)
    w.show()
    _settle(app, 3)
    try:
        ct = w.ct_panel
        seg_panel = w.extension_panels["seg"]
        assert isinstance(seg_panel, AutoSegmentationPanel)

        ct._load_path(str(ct_path))
        _settle(app, 3)
        w.navigate_to("seg")
        _settle(app, 3)

        # Contour Post-Processing section expanded by default
        pp_btn = None
        for btn in seg_panel.findChildren(QToolButton, "sectionHeader"):
            if "Contour Post-Processing" in btn.text():
                pp_btn = btn
                break
        assert pp_btn is not None and pp_btn.isChecked() is True

        # Default preset & 3-decimal threshold accuracy
        assert seg_panel.ms_preset_combo.currentText() == "GTV Sensitivity"
        assert seg_panel.ms_tumor_thresh_spin.value() == pytest.approx(0.010, abs=1e-4)
        assert seg_panel.ms_min_tumor_spin.value() == pytest.approx(15.0, abs=1e-2)
        assert seg_panel.ms_single_gtv_cb.isChecked() is True

        seg_panel.ms_preset_combo.setCurrentText("Healthy Screening")
        assert seg_panel.ms_tumor_thresh_spin.value() == pytest.approx(0.995, abs=1e-4)
        assert seg_panel.ms_min_tumor_spin.value() == pytest.approx(30.0, abs=1e-2)

        seg_panel.ms_tumor_thresh_spin.setValue(0.420)
        assert seg_panel.ms_preset_combo.currentText() == "Custom"

        seg_panel.ms_preset_combo.setCurrentText("GTV Sensitivity")
        assert seg_panel.ms_tumor_thresh_spin.value() == pytest.approx(0.010, abs=1e-4)

        # Isocenter button maps ct.ref_point_world into clamped (iz, iy, ix)
        ct.ref_point_world = (6.2, 0.0, -2.0)
        seg_panel.btn_iso_seed.click()
        _settle(app, 2)
        assert seg_panel._tumor_seed_zyx is not None
        iz, iy, ix = seg_panel._tumor_seed_zyx
        assert (iz, iy, ix) == (38, 48, 79)
        assert "(79, 48, 38)" in seg_panel.seed_lbl.text()

        # Clear button resets seed
        seg_panel.btn_clear_seed.click()
        assert seg_panel._tumor_seed_zyx is None
        assert "Largest GTV" in seg_panel.seed_lbl.text()

        # Pick Seed toggle + simulated slice click
        seg_panel.orient_combo.setCurrentIndex(0)  # Axial
        seg_panel.slice_slider.setValue(38)
        seg_panel.btn_pick_seed.setChecked(True)
        seg_panel._on_canvas_click(
            SimpleNamespace(button=1, inaxes=seg_panel.figure.axes[0], xdata=15.05, ydata=9.65)
        )
        assert seg_panel.btn_pick_seed.isChecked() is False
        assert seg_panel._tumor_seed_zyx == (38, 48, 75)

        # save_state / load_state persistence
        saved = seg_panel.save_state()
        assert saved["ms_preset"] == "GTV Sensitivity"
        assert saved["ms_keep_single_gtv"] is True
        assert saved["ms_seed_zyx"] == [38, 48, 75]

        seg_panel.btn_clear_seed.click()
        seg_panel.ms_preset_combo.setCurrentText("GTV Conformal")
        seg_panel.load_state(saved)
        assert seg_panel.ms_preset_combo.currentText() == "GTV Sensitivity"
        assert seg_panel.ms_single_gtv_cb.isChecked() is True
        assert seg_panel._tumor_seed_zyx == (38, 48, 75)
    finally:
        w.ct_panel.cleanup()
        w.close()
        _settle(app, 2)


@pytest.mark.skipif(not ONEDRIVE_MOUSE_CT.is_file(), reason="OneDrive real mouse scan not available")
def test_onedrive_real_mouse_kpsarcoma_m4_t01(tmp_path):
    """Verify contrast-filled bladder completion & visceral GTV suppression on real KPSarcoma_m4_T01."""
    out_seg = tmp_path / "kpsarcoma_seg.nii.gz"
    res = seg.run_tps_mouse_segmentation(
        ONEDRIVE_MOUSE_CT,
        out_seg,
        preset="gtv_sensitivity",
        keep_single_gtv=True,
        seed_ijk=None,
        intra_op_threads=4,
    )
    assert res["orientation_qc"]["plausible"] is True
    assert res["orientation_qc"]["warnings"] == []
    vols = res["structure_volumes_mm3"]
    assert vols["lung"] > 200.0
    assert vols["liver"] > 800.0
    assert vols["bone"] > 500.0
    # Contrast-filled pelvic bladder is completed into class 1 (bladder), NEVER misclassified as tumor
    assert vols["bladder"] >= 180.0
    assert vols.get("subcutaneous_tumor", 0.0) == 0.0
    assert res["visceral_gtv_filter_qc"]["applied"] is True
    assert res["visceral_gtv_filter_qc"]["reassigned_to_bladder_voxels"] > 100_000

    seg_arr = np.asanyarray(nib.load(str(out_seg)).dataobj)
    assert int(np.count_nonzero(seg_arr == 12)) == 0
    assert int(np.count_nonzero(seg_arr == 1)) > 350_000


def test_contrast_bladder_and_deep_viscera_never_misclassified_as_gtv(tmp_path):
    """Verify contrast-filled pelvic bladder and deep visceral false positives are suppressed/reassigned."""
    from scipy.ndimage import distance_transform_edt

    shape = (96, 96, 96)
    sp = 0.20
    nx, ny, nz = shape
    x, y, z = np.meshgrid(
        (np.arange(nx, dtype=np.float32) - nx * 0.5) * sp,
        (np.arange(ny, dtype=np.float32) - ny * 0.5) * sp,
        (np.arange(nz, dtype=np.float32) - nz * 0.5) * sp,
        indexing="ij",
    )
    body = ((x / 6.0) ** 2 + (y / 5.0) ** 2 + (z / 8.0) ** 2) <= 1.0
    hu = np.full(shape, -1000.0, dtype=np.float32)
    hu[body] = 40.0

    # Lungs (cranial +Z), spine (+Y), intestine, 40 HU bladder dome + adjacent 200 HU contrast bolus,
    # deep visceral false positive inside intestine, and peripheral subcutaneous flank nodule (+X)
    lungs = (((x - 2.0) / 1.6) ** 2 + ((y + 0.5) / 1.8) ** 2 + ((z - 3.2) / 2.0) ** 2) <= 1.0
    lungs |= (((x + 2.0) / 1.6) ** 2 + ((y + 0.5) / 1.8) ** 2 + ((z - 3.2) / 2.0) ** 2) <= 1.0
    spine = ((x / 0.9) ** 2 + ((y - 2.6) / 0.9) ** 2 + (z / 6.5) ** 2) <= 1.0
    intestine = ((x / 3.2) ** 2 + ((y + 0.3) / 2.2) ** 2 + ((z + 0.8) / 2.0) ** 2) <= 1.0
    blad_dome = ((x / 1.4) ** 2 + ((y + 0.8) / 1.0) ** 2 + ((z + 4.4) / 0.9) ** 2) <= 1.0
    blad_contrast = ((x / 1.5) ** 2 + ((y + 0.8) / 1.4) ** 2 + ((z + 5.6) / 1.3) ** 2) <= 1.0
    deep_visc = ((x / 1.0) ** 2 + ((y + 0.4) / 1.0) ** 2 + ((z + 0.8) / 1.0) ** 2) <= 1.0
    flank_nodule = (((x - 6.0) / 1.8) ** 2 + (y / 1.8) ** 2 + ((z + 1.8) / 1.8) ** 2) <= 1.0

    hu[lungs] = -700.0
    hu[spine] = 900.0
    hu[blad_dome] = 40.0
    hu[blad_contrast] = 200.0
    hu[flank_nodule] = 75.0

    seg_in = np.zeros(shape, dtype=np.uint8)
    seg_in[lungs] = 2
    seg_in[spine] = 10
    seg_in[intestine] = 5
    seg_in[blad_dome] = 1
    seg_in[blad_contrast] = 12  # contrast bladder mislabeled as tumor
    seg_in[deep_visc] = 12      # deep visceral false positive inside intestine
    seg_in[flank_nodule] = 12   # true peripheral flank tumor

    # 1. Direct anatomical filter check: contrast bladder -> class 1, deep viscera -> 0, flank -> 12
    filtered, visc_qc = seg._suppress_visceral_false_positive_gtv(
        seg_in,
        hu_native=hu,
        body_mask_native=body | (seg_in > 0),
        spacing_xyz=(sp, sp, sp),
        labels=seg.MOUSESEG_12CLASS_LABELS,
        tumor_id=12,
    )
    assert visc_qc["applied"] is True
    assert visc_qc["reassigned_to_bladder_voxels"] > 0
    assert visc_qc["rejected_visceral_voxels"] > 0
    assert np.all(filtered[blad_contrast] == 1)
    assert np.all(filtered[deep_visc] == 0)
    assert np.array_equal(filtered == 12, flank_nodule)

    # Explicit user seed inside a component is always honored
    deep_ijk = tuple(int(round(float(np.mean(c)))) for c in np.where(deep_visc))
    filtered_seeded, visc_seeded_qc = seg._suppress_visceral_false_positive_gtv(
        seg_in,
        hu_native=hu,
        body_mask_native=body | (seg_in > 0),
        spacing_xyz=(sp, sp, sp),
        labels=seg.MOUSESEG_12CLASS_LABELS,
        tumor_id=12,
        seed_ijk=deep_ijk,
    )
    assert int(filtered_seeded[deep_ijk]) == 12
    assert visc_seeded_qc["protected_component_id"] is not None

    # 2. Full ONNX inference at p=0.01 on synthetic mouse with 200 HU contrast pelvic bladder + flank nodule
    vol_xyz = _build_synthetic_mouse_ct_xyz(shape, sp)
    syn_blad_contrast = ((x / 1.8) ** 2 + ((y + 0.5) / 1.8) ** 2 + ((z + 5.2) / 1.8) ** 2) <= 1.0
    vol_xyz[syn_blad_contrast] = 200.0
    syn_ct = _write_mouse_nifti(tmp_path / "contrast_bladder_mouse.nii.gz", vol_xyz, sp)
    syn_seg = tmp_path / "contrast_bladder_seg.nii.gz"
    syn_rois = tmp_path / "contrast_rois"
    syn_dose = tmp_path / "contrast_dose"
    res_syn = seg.run_tps_mouse_segmentation(
        syn_ct,
        syn_seg,
        preset="gtv_sensitivity",
        keep_single_gtv=True,
        per_structure_dir=syn_rois,
        dose_ready_dir=syn_dose,
        intra_op_threads=2,
    )
    syn_arr = np.asanyarray(nib.load(str(syn_seg)).dataobj)
    assert np.any(syn_arr == 12), "Peripheral flank nodule must remain class 12"
    assert int(np.count_nonzero(syn_arr[syn_blad_contrast] == 12)) == 0
    tum_xs = np.where(syn_arr == 12)[0]
    assert float(np.mean(tum_xs)) > 48.0, f"Expected peripheral +X flank tumor, got mean x={np.mean(tum_xs)}"
    d_skin_syn = distance_transform_edt((vol_xyz > -450.0) | (syn_arr > 0), sampling=(sp, sp, sp))
    assert float(np.percentile(d_skin_syn[syn_arr == 12], 5.0)) <= 0.6
    assert np.array_equal(np.asanyarray(nib.load(str(syn_rois / "01_bladder.nii.gz")).dataobj) > 0, syn_arr == 1)
    assert np.array_equal(np.asanyarray(nib.load(str(syn_rois / "12_subcutaneous_tumor.nii.gz")).dataobj) > 0, syn_arr == 12)
    dp_sum = json.loads((syn_dose / "dose_prep_summary.json").read_text(encoding="utf-8"))
    assert dp_sum["structure_volumes_mm3"]["subcutaneous_tumor"] == pytest.approx(
        res_syn["structure_volumes_mm3"]["subcutaneous_tumor"], rel=1e-4
    )

    # 3. Real OneDrive flank-tumor mouse (when available): peripheral GTV near skin, bladder separate
    if ONEDRIVE_FLANK_TUMOR_CT.is_file():
        real_seg = tmp_path / "real_flank_seg.nii.gz"
        real_body = tmp_path / "real_flank_body.nii.gz"
        res_real = seg.run_tps_mouse_segmentation(
            ONEDRIVE_FLANK_TUMOR_CT,
            real_seg,
            preset="gtv_sensitivity",
            keep_single_gtv=True,
            body_mask_path=real_body,
            intra_op_threads=4,
        )
        r_arr = np.asanyarray(nib.load(str(real_seg)).dataobj)
        b_arr = np.asanyarray(nib.load(str(real_body)).dataobj) > 0
        sp_r = tuple(float(v) for v in res_real["input_spacing_mm"])
        assert np.any(r_arr == 1), "Expected bladder OAR contour"
        assert np.any(r_arr == 12), "Expected real peripheral subcutaneous_tumor"
        # Strided d_skin check on peripheral tumor vs midline bladder
        st = 4
        d_skin_r = distance_transform_edt(b_arr[::st, ::st, ::st], sampling=(sp_r[0] * st, sp_r[1] * st, sp_r[2] * st))
        r_c = r_arr[::st, ::st, ::st]
        assert float(np.percentile(d_skin_r[r_c == 12], 5.0)) <= 0.65
        bx = np.where(r_c == 1)[0]
        tx = np.where(r_c == 12)[0]
        body_x = np.where(b_arr[::st, ::st, ::st])[0]
        x_mid = 0.5 * (float(body_x.min()) + float(body_x.max()))
        half_w = max(1.0, 0.5 * (float(body_x.max()) - float(body_x.min())))
        assert abs(float(np.mean(tx)) - x_mid) / half_w >= 0.45
        assert abs(float(np.mean(bx)) - float(np.mean(tx))) * (sp_r[0] * st) >= 4.0
