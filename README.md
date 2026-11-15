<img src="icon.png" alt="FLASH TPS" width="72" align="left" />

# FLASH TPS

FLASH TPS is an open source Python treatment planning system for small animal preclinical
and clinical ultra high dose rate (UHDR) FLASH radiotherapy research. The desktop interface
combines PySide6, VTK, SimpleITK, and Matplotlib in one clinical workspace. Core tabs and
bundled extensions cover computed tomography (CT) and structure visualization, CPU mouse
auto segmentation, and beam eye view (BEV) collimator design. Planning tools also support
OpenTOPAS Monte Carlo dose and 1 sigma statistical uncertainty simulation, radiochromic film
2D gamma verification, and cumulative dose volume histogram (DVH) and dose rate volume
histogram (DRVH) evaluation. FLASH TPS is intended for research use only.

<br clear="left" />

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

The `Segmentation` tab runs immediately with its built in Hounsfield unit (HU) mouse
segmenter. Neural network auto segmentation on CPU uses optional packages that can be
installed in the same environment:

```bash
pip install torch onnxruntime monai
```

Dose simulation and geometry preview in the `Monte Carlo` tab call an external OpenTOPAS
installation. At startup, FLASH TPS searches for the `topas` executable on `PATH`, at
`~/shellScripts/topas`, and at `/Applications/TOPAS/OpenTOPAS-install/bin/topas`. Any local
`topas` binary can also be selected in the `Monte Carlo` sidebar, and that path is saved in
`~/.ct_viewer/mc_config.json`.

## Quick Start and Navigation

Launch an empty workspace, preload a DICOM directory or NIfTI scan, mount optional example
tabs, or open the minimal pure VTK viewer from the command line:

```bash
python main.py                            # Empty workspace on the Home tab
python main.py data/MousePhantomCT        # Preload 222 slice micro CT mouse phantom
python main.py scan.nii.gz                # Preload a NIfTI CT scan
python main.py --examples                 # Mount bundled example extension tabs
python main.py data/MousePhantomCT --vtk  # Minimal pure VTK fallback viewer
```

The bundled `data/MousePhantomCT` dataset contains 222 micro CT slices (`512 x 512` matrix,
`0.129 x 0.129 x 0.600 mm` voxel spacing) for testing preclinical workflows.
`File > Save Study` (`Ctrl+Shift+W`) and `File > Open Study` (`Ctrl+Shift+O`) store and
restore full planning sessions as `.yaml` study files with a `.npz` contour sidecar. Saved
studies preserve file paths, slice positions, drawn contours, dose normalization,
radiochromic film registration, and extension settings.

Default startup mounts six tabs (`Home`, `CT`, `Collimator`, `Monte Carlo`, `DVH`, and
`Segmentation`), which are bound to `Ctrl+1` through `Ctrl+6`. Pressing `Ctrl+D` toggles
the interface and all Matplotlib canvases between dark and light clinical themes.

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

### Preclinical Auto Segmentation

The `Segmentation` tab (`extensions/auto_segmentation.py`, backed by
`panels/auto_seg_engine.py`) runs 3D organ segmentation on preclinical micro CT scans on CPU
without requiring a GPU. Users can load custom trained PyTorch TorchScript models, MONAI
`UNet` or `SegResNet` checkpoints (`.pt`, `.pth`), ONNX Runtime models (`.onnx`), or
external `nnUNet` and custom CLI commands. A built in HU segmenter also extracts mouse body,
lungs, and skeleton without external weights. Organ names and colors load automatically from
`.labels.csv`, `.json`, or `dataset.json` sidecars or from the mouse organ preset.

Preprocessing resamples voxel spacing, clips and normalizes HU intensities, and removes the
mouse cradle before 3D sliding window CPU inference. Inference runs with a configurable CPU
thread count, live patch progress, and user cancellation. Postprocessing then removes small
islands, keeps largest connected components, and fills 3D holes without rerunning the
network. Users inspect contours in an interactive 2D slice preview and edit structure names
in the summary table. Selected masks then import into the `CT` and `DVH` tabs via
`self.workspace.import_structures(...)` or export as `<stem>.nii.gz` and `<stem>.labels.csv`
files.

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

### Monte Carlo Simulation and AAPM TG-268 Reporting

The `Monte Carlo` tab reads OpenTOPAS templates and standalone parameter files without
modifying them and writes timestamped simulation files into `mc_runs/` so relative
`includeFile` paths stay valid. Runs can use a self contained parameter file or combine a
template (`data/topas_templates/phsp_template_default.txt`) with a phase space source
(`.phsp`). In phase space mode, the composer inspects `.header` metadata to configure
`PhaseSpaceMultipleUse`, checks `.ap` aperture vertices against `TsAperture` `RMax` bounds,
and exports canonical LPS DICOM slices when needed.

`Preview Geometry (Qt)` launches a sub second 20 history OpenGL wireframe check before full
particle transport. Batch simulations stream console output with stabilized `1 Hz` progress,
particle rate, and ETA updates. When scoring finishes, `panels/mc_records.py` converts
binary `Sum` and `Standard_Deviation` scorers into a companion 32 bit 1 sigma statistical
uncertainty DICOM volume (`<dose_stem>_uncertainty.dcm`) and writes `AAPM TG-268`
(`RECORDS`) simulation metadata to `<dose_stem>_records.json`. Built in exporters generate
Markdown reports, draft Methods paragraphs, LaTeX tables, and CSV summaries for manuscripts.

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

Subclasses can also implement five optional lifecycle hooks on `BasePanel`.
`on_study_changed()` runs whenever the CT volume, structures, selected PTV, or dose
normalization updates. `on_theme_changed()` runs when switching between dark and light
clinical palettes. `is_ready()` returns `(ok, tooltip)` to show a readiness check on the tab
header, or `None` when no badge is needed. `save_state()` and `load_state(state)` store and
restore a YAML safe dictionary inside `.yaml` study files under `extensions:<key>`.

## Repository Map and Testing

| Path | Role |
| --- | --- |
| `main.py` | Application entry point, CLI flag parser (`--examples`, `--vtk`), and CT preload |
| `main_window.py` | Centered tab bar, menus, keyboard shortcuts, theme switch, and live extension mounting |
| `theme.py` | Clinical dark and light palettes, Qt stylesheet rules, and Matplotlib styling |
| `icons.py` | Vector clinical icon renderer for tabs, collapsible headers, menus, and buttons |
| `session.py` | `.yaml` study save and restore with `.npz` drawn contour sidecars |
| `utils.py` | SimpleITK DICOM and NIfTI readers, canonical LPS orientation, mask reslicing, and coverage math |
| `panels/base.py` | `BasePanel` base class, shared sidebar splitters, collapsible sections, and spinboxes |
| `panels/workspace.py` | `WorkspaceAPI` (`self.workspace`) for NumPy study access and structure import |
| `panels/home.py` | Workflow stepper, study status summary, recent file lists, and study actions |
| `panels/ct/` | Modular 2x2 MPR and 3D viewer, contouring, dose washes, normalization, and film overlay |
| `panels/contouring.py` | Pure NumPy 2D brush, polygon rasterization, slice interpolation, and mask export |
| `panels/auto_seg_engine.py` | CPU inference, resampling, mouse HU segmentation, and morphological postprocessing |
| `panels/collimator.py` | Anterior BEV portal, cached bone weighted DRR, polygon simplification, and `.ap` export |
| `panels/monte_carlo.py` | Read only OpenTOPAS composer, Qt wireframe preview, and live console runner |
| `panels/mc_helpers.py` | TOPAS parameter substitution, `.phsp` header parser, and `.ap` geometry checks |
| `panels/mc_records.py` | Companion 32 bit `_uncertainty.dcm` builder and `AAPM TG-268` report exporters |
| `panels/uncertainty.py` | Companion file discovery, linear 1 sigma scaling, and DVH and profile error propagation |
| `panels/dvh.py` | Cached cumulative DVH and live reactive UHDR DRVH plots, tables, and exports |
| `panels/gamma_window.py` | Physical millimeter 2D radiochromic film gamma analysis (`pymedphys`) and PDF reports |
| `panels/profile_window.py` | Interactive 1D dose, dose rate, and HU line profile window |
| `panels/figures.py` | Clinical Arial Matplotlib helpers, significant digit formatters, and vector PDF export |
| `extensions/` | Auto discovered extension tabs (`extensions/auto_segmentation.py`, `extensions/example_flash_biology.py`) |
| `tests/` | Automated unit, orientation, Monte Carlo, extension, and Qt/VTK regression tests |

Automated tests run with `pytest`. Headless geometry and dose coverage checks execute
without opening VTK windows, and targeted module runs keep verification fast:

```bash
pytest -q tests/test_rtstruct_orientation.py tests/test_dose_coverage.py
pytest -q tests/test_extensions.py tests/test_auto_segmentation.py
pytest -q
```
