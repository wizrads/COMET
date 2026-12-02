# Third-Party Licenses, Models, Data & Attributions

COMET builds on the following models, reference data, external tools, and open-source
libraries. Each third-party component keeps its original license, listed below. COMET's own
license is in [LICENSE](LICENSE).

## 1. Bundled Segmentation Models

1. **MouseSeg (`models/mouseseg/`)**
   - Files: `ablation3_kd_clean_int8.onnx`, `student_a_2d_kd_degraded_int8.onnx`
   - Citation: Schulz, J. B., Haasch, C., Kwon, O., & Bednarz, B. P. (2026). *MouseSeg: Open
     Source 3D Mouse Organ and Tumor CT Segmentation in Under 10 Seconds Without GPUs*.
     arXiv:2611.35548. https://doi.org/10.48550/arXiv.2611.35548
   - Repository: https://github.com/wizrads/MouseSeg
   - License: **Academic and Non-Commercial Research Use Only (`CC BY-NC 4.0`)**. MouseSeg's
     own upstream dataset and teacher model attributions are listed in its
     `THIRD_PARTY_NOTICES.md`.

## 2. Reference Data & Templates

1. **Schneider HU-to-material conversion (`data/HUtoMaterialSchneider.txt`)**
   - TOPAS parameter file implementing the stoichiometric CT calibration of Schneider, W.,
     Bortfeld, T., & Schlegel, W. (2000). *Correlation between CT numbers and tissue parameters
     needed for Monte Carlo simulations of clinical dose distributions*. Physics in Medicine &
     Biology, 45(2), 459. https://doi.org/10.1088/0031-9155/45/2/314

## 3. External Tools (Not Bundled)

- **OpenTOPAS / Geant4**: Monte Carlo dose calculation runs through a separately installed
  `topas` executable. OpenTOPAS (https://github.com/OpenTOPAS/OpenTOPAS) and Geant4
  (https://geant4.web.cern.ch) are not redistributed here and remain under their own licenses.

## 4. Python Dependencies (Installed Separately, Not Redistributed)

| Package | Use in COMET | License |
| --- | --- | --- |
| PySide6 (Qt for Python) | Desktop interface | `LGPL-3.0-only` (or `GPL-2.0-only` / `GPL-3.0-only`) |
| VTK | 2D/3D rendering and reslicing | `BSD-3-Clause` |
| NumPy | Arrays and dose math | `BSD-3-Clause` (bundled components under `0BSD`, `MIT`, `Zlib`, `CC0-1.0`) |
| SciPy | Morphology, interpolation, and convex hull | `BSD-3-Clause` (binary wheels may bundle `libquadmath` under `LGPL-2.1-or-later`) |
| SimpleITK | DICOM/NIfTI I/O and orientation | `Apache-2.0` |
| pydicom | DICOM reading and writing | `MIT` |
| rt-utils | RTSTRUCT rasterization | `MIT` |
| Matplotlib | DVH/DRVH plots and PDF export | Matplotlib License (`PSF`-based) |
| pymedphys | 2D film gamma analysis | `Apache-2.0` |
| PyYAML | Study save and restore | `MIT` |
| nibabel | NIfTI I/O for auto segmentation | `MIT` |
| ONNX Runtime | CPU MouseSeg inference | `MIT` |
| psutil | Memory monitoring during inference | `BSD-3-Clause` |
| rdp | Ramer–Douglas–Peucker polygon simplification (optional) | `MIT` |
| simplification | Visvalingam–Whyatt polygon simplification (optional) | `BlueOak-1.0.0` |
