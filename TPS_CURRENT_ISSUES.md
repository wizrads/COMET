# FLASH TPS: Issues Encountered During Mouse CT/TOPAS Testing

Last updated: 2026-08-13  
Test case: mouse CT with four NIfTI segmentation labels and a TOPAS RTDOSE

This document records problems observed while loading the mouse CT, structures,
and TOPAS dose, normalizing the dose, and calculating DVHs. It distinguishes
confirmed bugs from current limitations so collaborators can reproduce and
prioritize the work.

## Summary

| ID | Problem | Status | Current workaround |
|---|---|---|---|
| TPS-001 | **Normalize** could leave Dose Scale at `1.000` because it used stale cached selections instead of the controls visible in the interface. | Fixed on branch `angela` | Select the controls again or enter the scale manually on older versions. |
| TPS-002 | Structure-based normalization could stop with a VTK `SetVisibility` type error before applying the scale. | Fixed on branch `angela` | Use the fixed branch; otherwise enter the scale manually. |
| TPS-003 | A valid low raw TOPAS dose can produce a blank DVH because the plot discards all points below `0.01 Gy`. | Open | Apply the intended dose normalization before opening the DVH. |
| TPS-004 | Small nonzero dose statistics are displayed as `0.000 Gy` because the DVH table uses three decimal places. | Open | Export the values or inspect them after normalization. |
| TPS-005 | NIfTI segmentation label names and colors are not imported from the accompanying label table. | Open | Keep an external label map or rename the structures for the session. |
| TPS-006 | The TPS has no persistent **Rename ROI** operation. | Open | Session-only renaming; maintain the label-number mapping externally. |
| TPS-007 | DICOM RTSTRUCT/ROI import needs broader compatibility and clearer validation/error reporting. | Open; requires focused investigation | Use the aligned NIfTI segmentation when RTSTRUCT import is unreliable. |
| TPS-008 | The TPS does not warn when an ROI is only partially covered by the cropped RTDOSE grid. The resulting ROI volume and DVH can be incomplete. | Open; dosimetric risk | Confirm dose-grid coverage of every evaluated ROI before accepting a DVH. |
| TPS-009 | Prescription normalization is relative and is not an absolute calibration from TOPAS histories to delivered Gy. | Current limitation | Document the independent calibration factor and distinguish it from DVH normalization. |

## Detailed observations

### TPS-001: Normalize used stale interface state

**Observed behavior:** The interface visibly showed `Structure DVH stat`,
`Segmentation_L4`, and `D95`, but clicking **Normalize** left Dose Scale at
`1.000`.

**Cause:** The normalization handler relied on cached mode, structure, and DVH
statistic values. A structure dropdown can be rebuilt while its signals are
blocked, leaving the visible selection and cached value inconsistent.

**Resolution on `angela`:** The handler now reads the visible controls when the
button is clicked and explicitly synchronizes the cached structure selection.
It also reports missing dose, missing structure, and no-overlap conditions
instead of returning silently.

Commit: `7b08885 Fix DVH normalization control synchronization`

### TPS-002: VTK marker error interrupted normalization

**Observed behavior:** After TPS-001 was addressed, live testing showed that
normalization still stopped before changing the scale.

**Cause:** The structure centroid was NumPy-derived, so the visibility
comparison produced `numpy.bool_`. VTK `SetVisibility` requires a native Python
boolean or integer and raised a `TypeError`.

**Resolution on `angela`:** Convert the visibility value to `bool` before
passing it to VTK.

Commit: `5c26da5 Fix VTK marker visibility during dose normalization`

### TPS-003 and TPS-004: Low-dose DVH display

The raw 40-replay TOPAS RTDOSE used in this test has sub-mGy voxel values. For
the PTV (label 4), the raw values included:

- D95: approximately `0.000379371 Gy`
- Mean: approximately `0.000419988 Gy`
- Maximum: approximately `0.000531438 Gy`

The cumulative DVH was calculated, but the plot appeared empty because it
suppresses values below `0.01 Gy`. The metrics table rounded the same values to
`0.000 Gy`, which looked like a failed calculation even though the data were
nonzero.

For the test normalization `PTV D95 = 30 Gy`, the expected scale was:

`30 Gy / 0.000379371 Gy = 79078.162`

After the fixed Normalize button applied this scale, four DVHs were displayed
and PTV D95 was `30.000 Gy`.

Recommended future behavior: adapt plotting precision and thresholds to the
loaded dose range, or explicitly state that valid data are hidden by the
display threshold.

### TPS-005 and TPS-006: ROI names

Loading `Segmentation.nii` created generic names even though the accompanying
label table contained anatomical names. The confirmed mapping is:

| Label value | Imported TPS name | Source metadata name | Name used in this test |
|---:|---|---|---|
| 1 | `Segmentation_L1` | `Right_lung` | `Right_lung` |
| 2 | `Segmentation_L2` | `Left_lung` | `Left_lung` |
| 3 | `Segmentation_L3` | `Trachea` | `Trachea` |
| 4 | `Segmentation_L4` | `Tumor` | `PTV` |

The temporary names shown during this test did not modify the segmentation
voxels or the source NIfTI file. A future rename feature should preserve the
original label value and propagate the new display name to the CT structure
list, normalization menu, collimator panel, DVH table/plot, session state, and
exports.

### TPS-007: DICOM RTSTRUCT/ROI import

DICOM ROI loading should be tested separately from NIfTI segmentation loading.
The importer should validate and clearly report:

- Frame of Reference UID compatibility;
- referenced CT Study/Series/SOP Instance UIDs;
- contour-to-slice matching;
- ROI names, numbers, colors, and empty contours;
- physical overlap with the loaded CT and RTDOSE;
- whether an import failure is caused by invalid DICOM or an unsupported but
  valid RTSTRUCT variant.

### TPS-008: Cropped RTDOSE versus uncropped CT and structures

The TOPAS scorer covers the cropped simulation CT, while post-processing uses
the original uncropped CT and structures. Coordinate-preserving RTDOSE can be
overlaid correctly, but an ROI extending outside the scored grid will be
truncated during mask resampling. A DVH can then be produced from only the
covered part without an explicit warning.

Recommended future behavior: report the covered voxel fraction and refuse or
flag DVHs that do not meet a defined coverage tolerance.

### TPS-009: Relative normalization versus absolute calibration

The **Normalize** button scales a selected dose statistic to a prescription
target—for example, `PTV D95 = 30 Gy`. This is useful for relative dose-shape
and DVH analysis, but it does not establish the physical relationship between
TOPAS phase-space histories/replays and the delivered experimental dose.

Absolute-dose reporting requires an independently justified calibration. The
TPS should label these concepts separately to prevent a prescription-normalized
distribution from being interpreted as independently calibrated dose.

## Branch and verification

Branch: `angela`

The normalization fixes were tested with the actual mouse segmentation and
RTDOSE. The live application produced:

- structures: `Right_lung`, `Left_lung`, `Trachea`, `PTV`;
- calculated dose scale: `79078.162`;
- normalized PTV D95: `30.000 Gy`;
- four computed DVHs.

