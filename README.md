<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/branding/comet_logo_horizontal_dark.png" />
    <img src="docs/branding/comet_logo_horizontal.png" alt="COMET" width="420" />
  </picture>
</h1>

<p align="center"><b>C</b>omputational <b>O</b>ptimization and <b>M</b>odeling for <b>E</b>-FLASH <b>T</b>herapy</p>

<p align="center"><b>Paper:</b> <a href="https://arxiv.org/abs/2611.41654">arXiv:2611.41654</a> &nbsp;·&nbsp; <a href="#citation">Cite</a> &nbsp;·&nbsp; <a href="LICENSE">License</a></p>

COMET (Computational Optimization and Modeling for e-FLASH Therapy) is an open source
Python treatment planning system for small animal preclinical and clinical radiotherapy
research, from conventional dose rates to ultra high dose rate (UHDR) FLASH. Its emblem is a
comet-shaped isodose distribution. The desktop interface combines PySide6, VTK, SimpleITK,
and Matplotlib in one clinical workspace.
Core tabs cover computed tomography (CT) and structure visualization and beam eye view
(BEV) collimator design. Planning tools also support OpenTOPAS Monte Carlo dose and 1 sigma
statistical uncertainty simulation, radiochromic film 2D gamma verification, and cumulative
dose volume histogram (DVH) and dose rate volume histogram (DRVH) evaluation. A bundled
extension adds CPU mouse auto segmentation with
[MouseSeg](https://github.com/wizrads/MouseSeg). COMET is intended for research
use only. The
accompanying preprint, [arXiv:2611.41654](https://arxiv.org/abs/2611.41654), describes the
planning workflow and its film validation in mouse and anthropomorphic head phantoms, under
the earlier name FLASH TPS.

<p align="center">
  <img src="docs/screenshots/home_workspace.png" alt="COMET Home workspace showing six step workflow status, loaded study summary, and quick actions" width="100%" />
</p>

*Home workspace showing the six step treatment planning workflow, active study summary, recent datasets, and study actions.*

| CT, Isodose, and Film | UHDR Dose Rate Wash |
| :---: | :---: |
| <img src="docs/screenshots/ct_mpr_isodose_film.png" alt="COMET 2x2 MPR and 3D CT workspace with normalized Monte Carlo isodose lines and registered Coronal film overlay" width="100%" /> | <img src="docs/screenshots/ct_uhdr_dose_rate.png" alt="CT tab UHDR dose rate wash overlay" width="100%" /> |
| Synchronized MPR, 3D volume, `body` clipped isodoses, and Coronal film. | Pulsed UHDR dose rate (`Gy/s`) wash across MPR and 3D views. |

## Application Tabs

| Tab | Shortcut | What it does |
| --- | --- | --- |
| `Home` | `Ctrl+1` | Six step workflow tracker, study status, recent files, and study save and open |
| `CT` | `Ctrl+2` | 2x2 MPR and 3D viewer with structures, contouring, PTV selection, dose wash, isodose lines, UHDR dose rate, normalization, and film overlay |
| `Collimator` | `Ctrl+3` | Beam's eye view aperture design over a DRR with margins and polygon simplification, exported as an OpenTOPAS `.ap` file |
| `Monte Carlo` | `Ctrl+4` | Composes and runs OpenTOPAS simulations from read only templates, with geometry preview, live console, uncertainty, and TG-268 records |
| `DVH` | `Ctrl+5` | Cumulative DVH and pulsed UHDR DRVH plots with metrics tables, 1 sigma bands, and CSV and PDF export |
| `Segmentation` | `Ctrl+6` | Bundled extension for CPU mouse auto segmentation with MouseSeg ([details](#bundled-extension-preclinical-auto-segmentation)) |
| `FLASH Biology` | `View > Extensions` | Optional example extension computing LQ BED and EQD2 with a FLASH modifying factor |

The planning workflow walks through these tabs in order: load the CT, define structures and
the target, design the aperture, run Monte Carlo, normalize the dose, and evaluate DVHs.

## Installation

Python 3.10 through 3.12 is supported on macOS, Linux, and Windows. On macOS, PySide6
includes its own Qt frameworks, so no separate system Qt installation is needed. Create a
Python environment with either `conda` or `venv`:

```bash
# Option 1: conda
conda env create -f environment.yml && conda activate flash-tps

# Option 2: venv
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

`requirements.txt` and `environment.yml` include `onnxruntime`, `nibabel`, and `psutil` so
the bundled CPU `MouseSeg` ONNX models (`models/mouseseg/`) run immediately at startup.
External PyTorch and MONAI checkpoints (`.pt`, `.pth`) optionally use `pip install torch monai`.

Dose simulation and geometry preview in the `Monte Carlo` tab call an external OpenTOPAS
installation. At startup, COMET searches for the `topas` executable on `PATH`, at
`~/shellScripts/topas`, and at `/Applications/TOPAS/OpenTOPAS-install/bin/topas`. Any local
`topas` binary can also be selected in the `Monte Carlo` sidebar, and that path is saved in
`~/.ct_viewer/mc_config.json`.

## Quick Start and Navigation

Launch an empty workspace, preload a DICOM directory or NIfTI scan, or mount optional example
tabs from the command line:

```bash
python main.py                            # Empty workspace on the Home tab
python main.py /path/to/dicom_dir         # Preload a DICOM CT directory
python main.py scan.nii.gz                # Preload a NIfTI CT scan
python main.py --examples                 # Mount bundled example extension tabs
```

Local DICOM series, NIfTI volumes, RT Dose files, and saved study files can be opened
from the `Home` tab (`Load CT`, `Load RT Dose`, `Load Structure Set`, `Open Study`) or
placed in `data/` locally (ignored by git).
`File > Save Study` (`Ctrl+Shift+W`) and `File > Open Study` (`Ctrl+Shift+O`) store and
restore full planning sessions as `.yaml` study files with a `.npz` contour sidecar. Saved
studies preserve file paths, slice positions, drawn contours, dose normalization,
radiochromic film registration, and extension settings.

Default startup mounts six tabs (`Home`, `CT`, `Collimator`, `Monte Carlo`, `DVH`, and
`Segmentation`), which are bound to `Ctrl+1` through `Ctrl+6`.

Inside the `CT` tab, number keys select standard HU window presets: `1` applies Soft Tissue
(`WL 40, WW 400`), `2` applies Lung (`WL -600, WW 1500`), `3` applies Bone
(`WL 400, WW 1800`), and `4` applies Brain (`WL 40, WW 80`). Pressing `R` resets the window
to the scalar range of the scan, and `T` toggles physical millimeter rulers. Across the
Axial, Coronal, and Sagittal views, mouse wheel scrolling steps through slices, left drag
pans, and right drag zooms. In the 3D viewport, left drag rotates the volume and scrolling
or right drag zooms.

## Planning Workflow

### CT, Contouring, Normalization, and Film Gamma

Loading a DICOM CT folder or NIfTI volume (`Ctrl+L`) places the image onto a canonical Left
Posterior Superior (LPS) grid across synchronized Axial, Coronal, Sagittal, and 3D views.
DICOM RT Structure Sets (`Ctrl+Shift+R`) pass through the same LPS orientation transform as
the CT scan so prone and feet first acquisitions never mirror structures. Integer NIfTI
label maps (`Ctrl+Shift+N`) read optional organ names and RGB colors from a companion
`<stem>.labels.csv` file. Interactive 2D brush and polygon tools in the `Structures` section
support manual contouring, slice interpolation, contour trimming, and NIfTI mask export.

Prescription dose (`Rx`) normalization in the `Dose` section scales the plan to a clicked
spherical region of interest (ROI), a structure centroid ROI, or a structure DVH percentile
(`D5` through `D99` or `Mean`). The raw Monte Carlo dose array stays untouched while 2D
`Color Wash`, cached `Isodose Lines`, and pulsed UHDR dose rate overlays update together
across all views. Dragging the line profile tool across any planar view opens a 1D plot of
dose, dose rate, and HU with 1 sigma Monte Carlo uncertainty bands and CSV export.

Scanned radiochromic film (`Gafchromic EBT3` red channel or UHDR green channel) registers
manually on a pinned Coronal slice through pixel spacing, in plane translation, rotation,
and flip controls. Opening the 2D film gamma window runs physical millimeter Wendling
interpolation with `pymedphys` following `AAPM TG-218` and `AAPM TG-235` guidelines.
Criteria presets include `3% / 1 mm` for preclinical mouse fields and `3% / 2 mm` for larger
fields. Film conversion supports in field auto scale, relative peak, or polynomial optical
density (`netOD`) calibration with global or local normalization and CSV and PDF exports.

<p align="center">
  <img src="docs/screenshots/film_gamma_analysis.png" alt="2D radiochromic film gamma analysis comparing TOPAS reference dose and registered EBT3 film" width="100%" />
</p>

### Collimator Portal and Aperture Export

In the `Collimator` tab, the selected planning target volume (`PTV`) projects onto the
anterior BEV plane (`LPS` X and Z) centered on the beam central axis (CAX) at the PTV
centroid. The portal renders the aperture over a cached log attenuation and bone weighted
digitally reconstructed radiograph (DRR) with verified `R/L/S/I` orientation labels,
exterior millimeter frame rulers, block shading, and mouse pan and zoom controls.

Multi loop target projections support radial margin expansion, optional convex hull
wrapping, and 2D polygon simplification with Ramer Douglas Peucker (`RDP`) or Visvalingam
Whyatt tolerances. Completed apertures export as OpenTOPAS `.ap` coordinate files or
transfer in one click to the `Monte Carlo` tab along with the computed `Patient/TransX,Y`
CAX alignment shifts.

<p align="center">
  <img src="docs/screenshots/collimator_bev_drr.png" alt="Collimator BEV portal over cached DRR radiograph with machined aperture polygon" width="100%" />
</p>

### Monte Carlo Simulation and AAPM TG-268 Reporting

The `Monte Carlo` tab reads OpenTOPAS templates and standalone parameter files without
modifying them and writes timestamped simulation files into `mc_runs/` so relative
`includeFile` paths stay valid. Runs can use a self contained parameter file or combine a
template (`data/topas_templates/phsp_template_default.txt`) with a phase space source
(`.phsp`). In phase space mode, the composer inspects `.header` metadata to configure
`PhaseSpaceMultipleUse`, checks `.ap` aperture vertices against `TsAperture` `RMax` bounds,
optionally applies `Use cradle-stripped kV CT` material maps (`-1000 HU` exterior and
immobilization cradle), and exports canonical LPS DICOM slices when needed.

`Preview Geometry (Qt)` launches a sub second 20 history OpenGL wireframe check before full
particle transport. Batch simulations stream console output with stabilized `1 Hz` progress,
particle rate, and ETA updates. When scoring finishes, `panels/mc_records.py` converts
binary `Sum` and `Standard_Deviation` scorers into a companion 32 bit 1 sigma statistical
uncertainty DICOM volume (`<dose_stem>_uncertainty.dcm`) and writes `AAPM TG-268`
(`RECORDS`) simulation metadata to `<dose_stem>_records.json`. Built in exporters generate
Markdown reports, draft Methods paragraphs, LaTeX tables, and CSV summaries for manuscripts.

<p align="center">
  <img src="docs/screenshots/monte_carlo_topas.png" alt="Monte Carlo OpenTOPAS runner showing phase space source, aperture alignment, cradle-stripped CT, and 1-sigma uncertainty scoring" width="100%" />
</p>

### DVH and UHDR Dose Rate Evaluation

The `DVH` tab resamples structure masks onto the dose grid once through cached nearest
neighbor `vtkImageReslice` calls. Histogram curves and exact voxel metrics (`D95`, `D50`,
`D5`, `Mean`, `Min`, `Max`) are evaluated directly from the normalized `CT` viewer dose
array so curves and planar washes always match. Alongside cumulative DVH plots, a live
reactive DRVH view computes pulsed UHDR delivery time `T_total = (N_p - 1)/PRF + tau` from
pulse count `N_p`, pulse repetition frequency `PRF`, and pulse width `tau`.

When a companion `_uncertainty.dcm` file is loaded, 1 sigma statistical uncertainty scales
linearly with prescription normalization into shaded confidence ribbons on both DVH and DRVH
curves. Each table row also reports spatial dose grid coverage and highlights values below
threshold in amber when a cropped Monte Carlo scorer omits peripheral structure voxels.
Metrics and plots export to CSV and white canvas vector PDF figures through
`panels/figures.py`.

| Cumulative DVH with 1 Sigma Bands | Pulsed UHDR DRVH |
| :---: | :---: |
| <img src="docs/screenshots/dvh_uncertainty.png" alt="Cumulative DVH plot and metrics table with 1 sigma Monte Carlo confidence bands" width="100%" /> | <img src="docs/screenshots/drvh_uhdr.png" alt="Dose Rate Volume Histogram with 40 Gy/s UHDR threshold and per-structure metrics" width="100%" /> |
| Cumulative DVH with 1 sigma Monte Carlo ribbons and grid coverage. | Pulsed UHDR DRVH showing `40 Gy/s` threshold, `DPP`, and `IDR`. |

## Creating Extension Panels

Contributors can add a new tab in a single Python file without editing core application
modules. Drop a `.py` file subclassing `BasePanel` (`panels/base.py`) into `extensions/`,
and `MainWindow` discovers and registers it at startup. Setting `auto_mount = True` mounts
the tab on the main navigation bar at launch, as used by `extensions/auto_segmentation.py`
(`key = "seg"`). Setting `auto_mount = False` keeps default startup compact and lists the
panel under `View > Extensions` and `--examples`. The bundled reference extension
`extensions/example_flash_biology.py` (`key = "bio"`) computes voxelwise Linear Quadratic
biologically effective dose (`BED`) and equivalent dose in 2 Gy fractions (`EQD2`) weighted
by a normal tissue dose rate FLASH modifying factor (`FMF`). Full helper details appear in
[extensions/README.md](extensions/README.md).

<p align="center">
  <img src="docs/screenshots/flash_biology.png" alt="FLASH Biology extension tab computing cumulative BEDVH and EQD2 with normal tissue FMF" width="100%" />
</p>

Save the starter template below as `extensions/mean_check.py` and run `python main.py`:

```python
import numpy as np
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout
from panels.base import BasePanel

class MeanDoseCheckPanel(BasePanel):
    key = "mean_check"
    title = "Mean Check"
    icon_name = "dose"
    auto_mount = True  # Set False to toggle under View > Extensions or --examples

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        self.readout = QLabel("Load structures and RT Dose to compute mean doses.")
        btn = QPushButton("Recompute")
        btn.clicked.connect(self.on_study_changed)
        lay.addWidget(self.readout)
        lay.addWidget(btn)
        lay.addStretch(1)

    def on_study_changed(self) -> None:
        if not (self.workspace.has_dose and self.workspace.has_structures):
            self.readout.setText("Load structures and RT Dose to compute mean doses.")
            return
        lines = []
        for name in self.workspace.structure_names():
            info = self.workspace.structure_dose(name)
            if info is not None:
                lines.append(f"{name}: {float(np.mean(info['doses_gy'])):.2f} Gy")
        self.readout.setText("\n".join(lines))
```

Every `BasePanel` instance provides `self.workspace` (`WorkspaceAPI` in
`panels/workspace.py`), which returns plain NumPy arrays and Python dictionaries already
scaled by the active prescription and reference point normalization:

| `self.workspace` member | Return value or action |
| --- | --- |
| `has_ct`, `has_dose`, `has_uncertainty`, `has_structures` | `bool` flags indicating loaded study datasets |
| `ct_volume()` | `(hu_zyx, spacing_mm, origin_mm)` in canonical LPS, or `None` |
| `dose_array()` | `(Z, Y, X)` `float64` dose grid in Gy with active scaling, or `None` |
| `dose_uncertainty_array()` | `(Z, Y, X)` `float64` 1 sigma Monte Carlo uncertainty grid in Gy, or `None` |
| `prescription_gy` | Active prescription dose (`Rx`) in Gy (`float`) |
| `mc_records` | `AAPM TG-268` (`RECORDS`) simulation metadata dictionary, or `None` |
| `structure_names()`, `ptv_name`, `structure_color(name)` | Loaded ROI names, selected Target (`PTV`), and `(r, g, b)` color in `[0, 1]` |
| `structure_dose(name)` | `{"name", "doses_gy", "sigmas_gy", "volume_cc", "coverage", "color"}` on the dose grid, or `None` |
| `import_structures(masks_by_name, *, colors=None, replace_existing=True, set_ptv=None)` | Registers `(Z, Y, X)` binary masks on the LPS CT grid into `CT` and `DVH` |
| `uhdr_params()` | `{"prf_hz", "pulse_width_us", "n_pulses", "delivery_time_s", "uhdr_threshold_gy_s"}` |
| `navigate_to(key)`, `show_status(message, timeout_ms=5000)` | Switches the active window tab or writes a status bar message |

Subclasses can also implement four optional lifecycle hooks on `BasePanel`.
`on_study_changed()` runs whenever the CT volume, structures, selected PTV, or dose
normalization updates. `is_ready()` returns `(ok, tooltip)` to show a readiness check on the tab
header, or `None` when no badge is needed. `save_state()` and `load_state(state)` store and
restore a YAML safe dictionary inside `.yaml` study files under `extensions:<key>`.

### Bundled Extension: Preclinical Auto Segmentation

The `Segmentation` tab (`extensions/auto_segmentation.py`) uses
[MouseSeg](https://github.com/wizrads/MouseSeg)
([arXiv:2611.35548](https://arxiv.org/abs/2611.35548)), a whole body mouse micro CT auto
contouring model developed alongside COMET, to segment organs and targets in
3D on CPU without a GPU or PyTorch. It is backed by `panels/auto_seg_engine.py`,
`panels/mouseseg_inference.py`, and `panels/contour_postprocess.py`. The bundled INT8
`onnxruntime` MouseSeg models (`models/mouseseg/`) segment 11 internal organs plus skeleton (`bladder`, `lung`,
`heart`, `liver`, `intestine`, `kidney`, `spleen`, `stomach`, `trachea`, `bone`,
`thigh_muscle`), `subcutaneous_tumor` (GTV), and cradle stripped `body`. Calibrated tumor
presets (`GTV Sensitivity`, `GTV Small Lesion`, `GTV Conformal`), `Single flank lesion`
filtering, `Pick Seed` or `Isocenter` tumor selection, and `protect_internal_oars` conflict
resolution prevent tumor contours from overlapping protected organs.

Physical millimeter volume calibrated signed distance field (`SDF`) smoothing in
`panels/contour_postprocess.py` refines masks with thick slice anisotropy guarding,
organ specific 3D hole filling, and small island removal without rerunning the network.
Enabling `Prepare kV dose inputs` generates a cradle stripped CT and 4 material map (`air`,
`lung_air`, `soft_tissue`, `bone`) that transfers directly to `Monte Carlo` via
`Send kV to MC`. External PyTorch TorchScript, MONAI (`UNet`, `SegResNet`), custom `.onnx`,
or `nnUNet` CLI backends remain supported alongside `<stem>.nii.gz` and
`<stem>.labels.csv` export and workspace import via `self.workspace.import_structures(...)`.

<p align="center">
  <img src="docs/screenshots/mouse_auto_segmentation.png" alt="Preclinical mouse CPU auto segmentation with MouseSeg 12-class OARs, subcutaneous tumor, and calibrated SDF smoothing" width="100%" />
</p>

If you use the `Segmentation` tab in published work, please cite MouseSeg: Schulz JB, Haasch C,
Kwon O, Bednarz BP. MouseSeg: Open Source 3D Mouse Organ and Tumor CT Segmentation in Under
10 Seconds Without GPUs. arXiv:2611.35548 (2026).
[doi:10.48550/arXiv.2611.35548](https://doi.org/10.48550/arXiv.2611.35548). A web version runs
at [mouseseg.joeyschulz.com](https://mouseseg.joeyschulz.com).

## Repository Map and Testing

| Path | Role |
| --- | --- |
| `main.py` | Application entry point, CLI flag parser (`--examples`), and CT preload |
| `main_window.py` | Centered tab bar, menus, keyboard shortcuts, and live extension mounting |
| `theme.py` | Clinical dark palette, Qt stylesheet rules, and Matplotlib styling |
| `icons.py` | Vector clinical icon renderer for tabs, collapsible headers, menus, and buttons |
| `session.py` | `.yaml` study save and restore with `.npz` drawn contour sidecars |
| `utils.py` | SimpleITK DICOM and NIfTI readers, canonical LPS orientation, mask reslicing, and coverage math |
| `panels/base.py` | `BasePanel` base class, shared sidebar splitters, collapsible sections, and spinboxes |
| `panels/workspace.py` | `WorkspaceAPI` (`self.workspace`) for NumPy study access and structure import |
| `panels/home.py` | Workflow stepper, study status summary, recent file lists, and study actions |
| `panels/ct/` | Modular 2x2 MPR and 3D viewer, contouring, dose washes, normalization, and film overlay |
| `panels/contouring.py` | Pure NumPy 2D brush, polygon rasterization, slice interpolation, and mask export |
| `panels/contour_postprocess.py` | Volume calibrated 3D SDF contour smoothing, hole filling, and OAR conflict protection |
| `panels/auto_seg_engine.py` | CPU inference wrapper, resampling, mouse HU segmentation, and kV dose input orchestration |
| `panels/mouseseg_inference.py` | Pure CPU 8 stage ONNX Runtime inference for whole body mouse micro CT and kV material maps |
| `panels/collimator.py` | Anterior BEV portal, cached bone weighted DRR, polygon simplification, and `.ap` export |
| `panels/monte_carlo.py` | Read only OpenTOPAS composer, Qt wireframe preview, and live console runner |
| `panels/mc_helpers.py` | TOPAS parameter substitution, `.phsp` header parser, and `.ap` geometry checks |
| `panels/mc_records.py` | Companion 32 bit `_uncertainty.dcm` builder and `AAPM TG-268` report exporters |
| `panels/uncertainty.py` | Companion file discovery, linear 1 sigma scaling, and DVH and profile error propagation |
| `panels/dvh.py` | Cached cumulative DVH and live reactive UHDR DRVH plots, tables, and exports |
| `panels/gamma_window.py` | Physical millimeter 2D radiochromic film gamma analysis (`pymedphys`) and PDF reports |
| `panels/profile_window.py` | Interactive 1D dose, dose rate, and HU line profile window |
| `panels/figures.py` | Clinical Arial Matplotlib helpers, significant digit formatters, and vector PDF export |
| `models/mouseseg/` | Bundled INT8 ONNX `MouseSeg` weights (`ablation3_kd_clean_int8.onnx`, `student_a_2d_kd_degraded_int8.onnx`) |
| `extensions/` | Auto discovered extension tabs (`extensions/auto_segmentation.py`, `extensions/example_flash_biology.py`) |
| `tests/` | Automated unit, orientation, Monte Carlo, extension, and Qt/VTK regression tests |

Automated tests run with `pytest`. Headless geometry and dose coverage checks execute
without opening VTK windows, and targeted module runs keep verification fast:

```bash
pytest -q tests/test_rtstruct_orientation.py tests/test_dose_coverage.py
pytest -q tests/test_extensions.py tests/test_auto_segmentation.py
pytest -q
```

## Citation

If you use COMET in your research, please cite:

```bibtex
@article{chen2026comet,
  title         = {An open-source treatment planning system for preclinical and clinical electron ultra-high dose rate radiotherapy},
  author        = {Chen, Dixin and Schulz, Joseph B. and Corvino, Angela and Salman, Hamza and Yang, Zi and Melemenidis, Stavros and Skinner, Lawrie B. and Loo, Billy W. and Ashraf, M. Ramish},
  journal       = {arXiv preprint arXiv:2611.41654},
  year          = {2026},
  eprint        = {2611.41654},
  archivePrefix = {arXiv},
  primaryClass  = {physics.med-ph},
  doi           = {10.48550/arXiv.2611.41654},
  url           = {https://arxiv.org/abs/2611.41654},
  note          = {Code: https://github.com/wizrads/COMET}
}
```

GitHub's "Cite this repository" button reads the same reference from
[CITATION.cff](CITATION.cff). If you use the `Segmentation` tab, please also cite
[MouseSeg](#bundled-extension-preclinical-auto-segmentation).

## License & Research Use Disclaimer

- **License:** Released for **Academic and Non-Commercial Research Use Only** under
  **[CC BY-NC 4.0](LICENSE)**. Commercial use requires prior written permission. The bundled
  MouseSeg weights, reference data, and library attributions are listed in
  **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
- **Research Use Only:** COMET is not cleared or approved by the FDA or any other regulatory
  agency for diagnostic use or for planning treatment of human patients. Verify every dose
  distribution, aperture, and metric independently before any irradiation. The software is
  provided "as is", without warranty.
