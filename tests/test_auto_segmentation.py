"""Unit and GUI integration tests for preclinical mouse CPU auto-segmentation.

Covers TorchScript (``.pt``), MONAI ``state_dict`` (``.pth``), ONNX Runtime
(``.onnx``), custom CLI ``{input_nifti}``/``{output_nifti}``, label discovery
(``dataset.json`` and ``.labels.csv``), built-in mouse HU segmentation,
anisotropic resampling + 3D sliding-window overlap blending, morphological
postprocessing, cancellation, ``WorkspaceAPI.import_structures`` VTK actor
hygiene, and ``AutoSegmentationPanel`` -> ``CT`` / ``DVH`` / ``session`` flows.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import warnings

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ImplicitVRLittleEndian, generate_uid
import pytest
import SimpleITK as sitk
import torch
import torch.nn as nn

torch.set_num_threads(2)

from test_ui_smooth import _app, _settle  # configures QT_API / VTK first

from PySide6.QtCore import Qt

from extensions.auto_segmentation import AutoSegmentationPanel
from main_window import MainWindow
from panels import auto_seg_engine as seg
import session


def _synthetic_mouse_ct(shape: tuple[int, int, int] = (20, 32, 32)) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Build a compact preclinical mouse thorax CT with body, lungs, spine, tumor, and cradle."""
    nz, ny, nx = shape
    hu = np.full(shape, -1000.0, dtype=np.float32)
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, nz, dtype=np.float32),
        np.linspace(-1.0, 1.0, ny, dtype=np.float32),
        np.linspace(-1.0, 1.0, nx, dtype=np.float32),
        indexing="ij",
    )
    # Mouse trunk ellipsoid centered slightly anterior of cradle
    body = ((xx / 0.52) ** 2 + ((yy + 0.08) / 0.44) ** 2 + (zz / 0.78) ** 2) <= 1.0
    hu[body] = 45.0

    # Detached plastic cradle / holder beneath mouse (posterior Y > 0.62)
    cradle = (yy >= 0.68) & (yy <= 0.84) & (np.abs(xx) <= 0.65) & (np.abs(zz) <= 0.80)
    hu[cradle] = -120.0

    # Bilateral lungs (-700 HU strictly inside trunk)
    lung_l = (((xx - 0.20) / 0.16) ** 2 + ((yy + 0.10) / 0.20) ** 2 + (zz / 0.42) ** 2) <= 1.0
    lung_r = (((xx + 0.20) / 0.16) ** 2 + ((yy + 0.10) / 0.20) ** 2 + (zz / 0.42) ** 2) <= 1.0
    hu[lung_l | lung_r] = -700.0

    # Dorsal spine (+620 HU) and focal dense tumor (+220 HU)
    spine = ((xx / 0.10) ** 2 + ((yy - 0.20) / 0.10) ** 2 + (zz / 0.65) ** 2) <= 1.0
    hu[spine] = 620.0
    tumor = (((xx - 0.14) / 0.14) ** 2 + ((yy + 0.24) / 0.14) ** 2 + ((zz - 0.10) / 0.22) ** 2) <= 1.0
    hu[tumor & ~spine] = 220.0

    return hu, (0.20, 0.20, 0.50), (0.0, 0.0, 0.0)


class _ThresholdSegModule(nn.Module):
    """Deterministic 3-class (bg, soft-tissue, high-HU) 1x1x1 3D network."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            # Input normalized to [0, 1] from [-1000, 1000]: air=0.0, tissue~0.52, bone~0.81
            self.conv.weight.zero_()
            self.conv.bias.copy_(torch.tensor([2.0, 0.0, -7.0]))
            self.conv.weight[1, 0, 0, 0, 0] = 6.0   # tissue (~0.52) -> logit 3.12 > 1.32
            self.conv.weight[2, 0, 0, 0, 0] = 16.0  # bone (~0.81) -> logit 5.96 > 4.86

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _BinarySegModule(nn.Module):
    """Deterministic 1-channel logit network for binary sigmoid thresholding."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size=1, bias=True)
        with torch.no_grad():
            self.conv.weight.fill_(10.0)
            self.conv.bias.fill_(-7.0)  # prob >= 0.5 when input >= 0.70 (HU >= 400)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _write_nifti_ct(path: Path, hu: np.ndarray, spacing: tuple[float, float, float], origin: tuple[float, float, float]) -> Path:
    img = sitk.GetImageFromArray(hu.astype(np.float32))
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(sitk.DICOMOrient(img, "LPS"), str(path))
    return path


def _write_rtdose_dcm(path: Path, dose_zyx: np.ndarray, spacing: tuple[float, float, float], origin: tuple[float, float, float]) -> Path:
    nz, ny, nx = dose_zyx.shape
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ImplicitVRLittleEndian

    ds = FileDataset(str(path), Dataset(), file_meta=meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns, ds.NumberOfFrames = ny, nx, nz
    ds.PixelSpacing = [str(spacing[1]), str(spacing[0])]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.ImagePositionPatient = [str(origin[0]), str(origin[1]), str(origin[2])]
    ds.GridFrameOffsetVector = [float(i * spacing[2]) for i in range(nz)]
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    max_val = max(float(np.max(dose_zyx)), 1e-6)
    scaling = max_val / float(2**24)
    ds.DoseGridScaling = f"{scaling:.8g}"
    ds.PixelData = np.round(dose_zyx / scaling).astype(np.uint32).tobytes()
    pydicom.dcmwrite(str(path), ds)
    return path


def test_builtin_mouse_hu_segmenter_strips_cradle_and_segments_lungs_and_skeleton():
    hu, spacing, origin = _synthetic_mouse_ct((20, 32, 32))
    cfg = seg.SegmentationConfig(backend="builtin", cpu_threads=2)
    steps: list[tuple[int, int]] = []
    masks, labels = seg.run_auto_segmentation(
        hu, spacing, origin, cfg, progress_cb=lambda d, t: steps.append((d, t))
    )
    assert set(masks.keys()) == {1, 2, 3}
    assert labels[1]["name"] == "Mouse_Body"
    assert labels[2]["name"] == "Lungs"
    assert labels[3]["name"] == "Skeleton"
    assert steps[-1] == (3, 3)

    # Cradle region (posterior row slice y >= 27) must be stripped from Mouse_Body
    assert int(np.count_nonzero(masks[1][:, 28:, :])) == 0
    # Lungs must lie strictly inside filled Mouse_Body and capture -700 HU cavities
    assert np.all(masks[1][masks[2] > 0] > 0)
    assert float(np.mean(hu[masks[2] > 0])) < -450.0
    # Skeleton captures high-HU spine
    assert float(np.mean(hu[masks[3] > 0])) > 400.0


def test_torchscript_multiclass_binary_and_anisotropic_sliding_window_roundtrip(tmp_path):
    hu, spacing, origin = _synthetic_mouse_ct((18, 28, 28))

    ts_multi = tmp_path / "mouse_multi.pt"
    torch.jit.script(_ThresholdSegModule().eval()).save(str(ts_multi))
    # Companion dataset.json auto-discovery
    (tmp_path / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "Mouse_Trunk": 1, "Spine_Bone": 2}}),
        encoding="utf-8",
    )

    cfg = seg.SegmentationConfig(
        backend="pytorch",
        model_path=str(ts_multi),
        resample_mm=(0.30, 0.30, 0.30),
        intensity_mode="Clip HU & Scale [0, 1]",
        hu_min=-1000.0,
        hu_max=1000.0,
        remove_bed=True,
        cpu_threads=2,
        full_volume=False,
        patch_xyz=(16, 16, 16),
        overlap=0.25,
        axis_order="ZYX",
    )
    progress_calls: list[tuple[int, int]] = []
    masks_zyx, labels = seg.run_auto_segmentation(
        hu, spacing, origin, cfg, progress_cb=lambda d, t: progress_calls.append((d, t))
    )
    assert len(progress_calls) >= 2
    assert progress_calls[-1][0] == progress_calls[-1][1]
    assert labels[1]["name"] == "Mouse_Trunk"
    assert labels[2]["name"] == "Spine_Bone"
    assert masks_zyx[1].shape == hu.shape
    assert masks_zyx[2].shape == hu.shape
    assert int(np.count_nonzero(masks_zyx[2])) > 10

    # Verify XYZ axis_order matches ZYX for isotropic 1x1x1 conv
    cfg.axis_order = "XYZ"
    masks_xyz, _ = seg.run_auto_segmentation(hu, spacing, origin, cfg)
    assert np.array_equal(masks_zyx[1], masks_xyz[1])
    assert np.array_equal(masks_zyx[2], masks_xyz[2])

    # Single-channel binary TorchScript model with sigmoid threshold
    ts_bin = tmp_path / "spine_bin.pt"
    torch.jit.script(_BinarySegModule().eval()).save(str(ts_bin))
    (tmp_path / "spine_bin.labels.csv").write_text(
        "LabelValue,Name,Color_R,Color_G,Color_B\n1,Spine_Target,240,180,40\n",
        encoding="utf-8",
    )
    cfg_bin = seg.SegmentationConfig(
        backend="pytorch",
        model_path=str(ts_bin),
        remove_bed=False,
        cpu_threads=2,
        full_volume=True,
        binary_threshold=0.50,
    )
    bin_masks, bin_labels = seg.run_auto_segmentation(hu, spacing, origin, cfg_bin)
    assert set(bin_masks.keys()) == {1}
    assert bin_labels[1]["name"] == "Spine_Target"
    assert float(np.mean(hu[bin_masks[1] > 0])) > 500.0


def test_monai_unet_and_segresnet_state_dict_checkpoints_on_cpu(tmp_path):
    from monai.networks.nets import SegResNet, UNet

    torch.manual_seed(7)
    unet = UNet(
        spatial_dims=3, in_channels=1, out_channels=3,
        channels=(4, 8), strides=(2,), num_res_units=1,
    ).eval()
    unet_pth = tmp_path / "monai_unet.pth"
    torch.save({"state_dict": unet.state_dict()}, str(unet_pth))

    pred_fn = seg.build_pytorch_predictor(unet_pth, cpu_threads=2, arch_hint="Auto / TorchScript")
    sample = np.random.RandomState(0).randn(1, 1, 16, 16, 16).astype(np.float32)
    with torch.inference_mode():
        expected = unet(torch.from_numpy(sample)).numpy()
    got = pred_fn(sample)
    assert got.shape == (1, 3, 16, 16, 16)
    assert np.allclose(got, expected, atol=1e-5)

    # SegResNet raw tensor state_dict with module. prefix
    sres = SegResNet(
        spatial_dims=3, init_filters=8, in_channels=1, out_channels=2,
        blocks_down=(1, 2), blocks_up=(1,),
    ).eval()
    prefixed_sd = {f"module.{k}": v for k, v in sres.state_dict().items()}
    sres_pth = tmp_path / "segresnet.pth"
    torch.save(prefixed_sd, str(sres_pth))
    sres_pred = seg.build_pytorch_predictor(sres_pth, cpu_threads=2, arch_hint="MONAI SegResNet")
    assert sres_pred(sample).shape == (1, 2, 16, 16, 16)


def test_onnx_runtime_cpu_inference_and_cli_placeholder_roundtrip(tmp_path):
    hu, spacing, origin = _synthetic_mouse_ct((16, 24, 24))
    onnx_path = tmp_path / "mouse_seg.onnx"
    net = _ThresholdSegModule().eval()
    dummy = torch.zeros(1, 1, 16, 16, 16, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            net, dummy, str(onnx_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {2: "D", 3: "H", 4: "W"}, "logits": {2: "D", 3: "H", 4: "W"}},
            opset_version=17, dynamo=False,
        )

    cfg_onnx = seg.SegmentationConfig(
        backend="onnx",
        model_path=str(onnx_path),
        remove_bed=True,
        cpu_threads=2,
        patch_xyz=(16, 16, 16),
        overlap=0.25,
    )
    onnx_masks, _ = seg.run_auto_segmentation(hu, spacing, origin, cfg_onnx)
    assert 1 in onnx_masks and 2 in onnx_masks
    assert onnx_masks[2].shape == hu.shape
    assert float(np.mean(hu[onnx_masks[2] > 0])) > 450.0

    # Custom CLI command with {input_nifti} and {output_nifti}
    cli_script = tmp_path / "cli_seg.py"
    cli_script.write_text(
        "import sys, SimpleITK as sitk, numpy as np\n"
        "img = sitk.ReadImage(sys.argv[1])\n"
        "arr = sitk.GetArrayFromImage(img)\n"
        "lbl = np.zeros(arr.shape, dtype=np.uint8)\n"
        "lbl[arr > 0] = 1\n"
        "lbl[arr > 400] = 2\n"
        "out = sitk.GetImageFromArray(lbl)\n"
        "out.CopyInformation(img)\n"
        "sitk.WriteImage(out, sys.argv[2])\n",
        encoding="utf-8",
    )
    cfg_cli = seg.SegmentationConfig(
        backend="cli",
        cli_command=f'"{sys.executable}" "{cli_script}" "{{input_nifti}}" "{{output_nifti}}"',
        remove_bed=True,
        cpu_threads=2,
    )
    cli_masks, _ = seg.run_auto_segmentation(hu, spacing, origin, cfg_cli)
    assert set(cli_masks.keys()) == {1, 2}
    assert float(np.mean(hu[cli_masks[2] > 0])) > 450.0


def test_postprocessing_islands_largest_cc_hole_fill_and_cancellation():
    raw = np.zeros((16, 20, 20), dtype=np.uint8)
    # Main cube 6x6x6 = 216 voxels with hollow 2x2x2 center
    raw[4:10, 4:10, 4:10] = 1
    raw[6:8, 6:8, 6:8] = 0
    # Detached medium component (27 voxels) and tiny 2-voxel island
    raw[11:14, 12:15, 12:15] = 1
    raw[1, 1, 1:3] = 1

    # Island filter removes 2-voxel speck (0.016 mm³ < 0.10 mm³) while keeping 27-voxel piece (0.216 mm³)
    cleaned = seg.postprocess_mask(raw, (0.2, 0.2, 0.2), keep_largest_cc=False, min_island_mm3=0.10, fill_holes_3d=False)
    assert int(cleaned[1, 1, 1]) == 0
    assert int(cleaned[12, 13, 13]) == 1
    assert int(cleaned[6, 6, 6]) == 0

    # Largest CC + 3D hole fill drops medium component and fills hollow interior
    filled_lcc = seg.postprocess_mask(raw, (0.2, 0.2, 0.2), keep_largest_cc=True, min_island_mm3=0.10, fill_holes_3d=True)
    assert int(filled_lcc[12, 13, 13]) == 0
    assert int(filled_lcc[6, 6, 6]) == 1
    assert int(np.count_nonzero(filled_lcc)) == 216

    # Cancellation between sliding-window patches raises SegmentationCancelled promptly
    cancel_ev = threading.Event()
    vol = np.zeros((24, 24, 24), dtype=np.float32)

    def _pred(batch: np.ndarray) -> np.ndarray:
        cancel_ev.set()
        return np.zeros((1, 2, *batch.shape[2:]), dtype=np.float32)

    with pytest.raises(seg.SegmentationCancelled):
        seg.sliding_window_inference_3d(vol, _pred, patch_xyz=(12, 12, 12), overlap=0.25, cancel_event=cancel_ev)


def test_gui_panel_import_to_ct_dvh_export_session_and_zero_orphan_vtk_actors(tmp_path, monkeypatch):
    app = _app()
    monkeypatch.setattr(session, "get_studies_dir", lambda: tmp_path / "studies")

    hu, spacing, origin = _synthetic_mouse_ct((16, 28, 28))
    ct_path = _write_nifti_ct(tmp_path / "mouse_ct.nii.gz", hu, spacing, origin)
    dose_zyx = np.where(hu > -400.0, 10.0, 0.2).astype(np.float32)
    dose_path = _write_rtdose_dcm(tmp_path / "mouse_dose.dcm", dose_zyx, spacing, origin)

    w = MainWindow()
    w.resize(1380, 880)
    w.show()
    _settle(app, 3)

    w2 = None
    try:
        assert "seg" in w.extension_panels
        seg_panel = w.extension_panels["seg"]
        assert isinstance(seg_panel, AutoSegmentationPanel)

        ct = w.ct_panel
        ct._load_path(str(ct_path))
        ct._on_load_rtdose_path(str(dose_path))
        _settle(app, 3)

        w.navigate_to("seg")
        _settle(app, 3)

        # Run built-in segmentation and verify editable table + PTV selector + instant postprocessing
        seg_panel.backend_combo.setCurrentText("Built-in: Mouse Body, Lungs & Bone")
        seg_panel.threads_spin.setValue(2)
        masks = seg_panel.run_segmentation_sync()
        assert {"Mouse_Body", "Lungs", "Skeleton"} <= set(masks.keys())
        assert seg_panel.is_ready()[0] is True
        assert seg_panel.table.rowCount() == 3

        # Rename Skeleton -> Tumor_PTV in-place in QTableWidget
        for r in range(seg_panel.table.rowCount()):
            if seg_panel.table.item(r, 2).text() == "Skeleton":
                seg_panel.table.item(r, 2).setText("Tumor_PTV")
                break
        _settle(app, 2)
        assert seg_panel.set_ptv_combo.currentText() == "Tumor_PTV"

        # Export labelmap NIfTI + .labels.csv sidecar and verify loadable metadata
        nii_out, csv_out = seg.export_labelmap_nifti(
            seg_panel.selected_masks(),
            tmp_path / "exported_seg.nii.gz",
            spacing,
            origin,
            colors=seg_panel.selected_colors(),
        )
        assert nii_out.is_file() and csv_out.is_file()
        parsed_csv = seg.load_label_metadata(csv_out)
        assert {v["name"] for v in parsed_csv.values()} == {"Mouse_Body", "Lungs", "Tumor_PTV"}

        # Import into CT & DVH and verify structures, PTV selection, and DVH computation
        imported = seg_panel.import_to_workspace()
        w.navigate_to("dvh")
        _settle(app, 3)
        assert imported == ["Mouse_Body", "Lungs", "Tumor_PTV"]
        assert set(ct.structures.keys()) == {"Mouse_Body", "Lungs", "Tumor_PTV"}
        assert ct.ptv_name == "Tumor_PTV"
        assert set(w.dvh_panel._dvhs.keys()) == {"Mouse_Body", "Lungs", "Tumor_PTV"}
        assert w.dvh_panel._dvhs["Tumor_PTV"]["mean"] == pytest.approx(10.0, rel=1e-2)
        w.navigate_to("seg")
        _settle(app, 2)

        # Record exact VTK prop counts across 3D and all 3 MPR renderers
        def _prop_counts():
            return (
                ct.ren_3d.GetViewProps().GetNumberOfItems(),
                ct.ren_axial.GetViewProps().GetNumberOfItems(),
                ct.ren_coronal.GetViewProps().GetNumberOfItems(),
                ct.ren_sagittal.GetViewProps().GetNumberOfItems(),
            )

        baseline_props = _prop_counts()

        # Repeated imports with replace_existing=True must leave ZERO orphan VTK actors
        for _ in range(3):
            seg_panel.import_to_workspace()
            _settle(app, 2)
            assert _prop_counts() == baseline_props
            assert ct.struct_list.count() == 3

        # replace_existing=False appends unique _2 suffixes cleanly
        seg_panel.replace_cb.setChecked(False)
        suffixed = w.ct_panel.workspace.import_structures(
            {"Tumor_PTV": seg_panel.selected_masks()["Tumor_PTV"]},
            replace_existing=False,
        )
        assert suffixed == ["Tumor_PTV_2"]
        assert "Tumor_PTV_2" in ct.structures

        # Session YAML save & restore roundtrip for AutoSegmentationPanel state
        seg_panel.overlap_spin.setValue(0.40)
        seg_panel.min_island_spin.setValue(1.25)
        seg_panel.orient_combo.setCurrentText("Coronal")
        study_yaml = session.save_study("seg_state_check", w)

        w2 = MainWindow()
        w2.resize(1380, 880)
        w2.show()
        _settle(app, 2)
        session.load_study(study_yaml, w2)
        _settle(app, 3)
        seg_r = w2.extension_panels["seg"]
        assert seg_r.overlap_spin.value() == pytest.approx(0.40)
        assert seg_r.min_island_spin.value() == pytest.approx(1.25)
        assert seg_r.orient_combo.currentText() == "Coronal"
    finally:
        if w2 is not None:
            w2.ct_panel.cleanup()
            w2.close()
        w.ct_panel.cleanup()
        w.close()
