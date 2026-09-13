# FLASH TPS: Issues Encountered During Mouse CT/TOPAS Testing

Last updated: 2026-09-13  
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
| TPS-005 | NIfTI segmentation label names and colors are imported only from a `.labels.csv` sidecar; embedded metadata (Slicer `.seg.nrrd`, DICOM SEG) is still ignored. | Partly fixed on branch `angela` | Export a `.labels.csv` next to the segmentation, or keep an external label map. |
| TPS-006 | The TPS has no persistent **Rename ROI** operation. | Open | Session-only renaming; maintain the label-number mapping externally. |
| TPS-007 | DICOM RTSTRUCT/ROI import needs broader compatibility and clearer validation/error reporting. | Partly fixed on branch `angela`; remaining validation open | Use the aligned NIfTI segmentation when RTSTRUCT import is unreliable. |
| TPS-008 | The TPS does not warn when an ROI is only partially covered by the cropped RTDOSE grid. The resulting ROI volume and DVH can be incomplete. | Fixed on branch `angela` | None needed; read the **Dose cov.** column before accepting a DVH. |
| TPS-009 | Prescription normalization is relative and is not an absolute calibration from TOPAS histories to delivered Gy. | Current limitation | Document the independent calibration factor and distinguish it from DVH normalization. |
| TPS-010 | RTSTRUCT masks were stamped onto the canonical CT grid without reorientation, so structures were **mirrored** for any patient position other than HFS. | Fixed on branch `angela` | None needed; verify structure laterality on older versions. |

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

**Resolution on `angela` (TPS-005, partial):** a segmentation is now paired with
a `<stem>.labels.csv` sidecar (`LabelValue`, `Name`, `Color_R/G/B`) and those
names and colors are used at load time. Colors are read on either a 0-255 or a
0-1 scale. Metadata embedded in the segmentation itself — Slicer `.seg.nrrd`,
DICOM SEG — is still not read, and TPS-006 (a persistent rename operation)
remains open.

### TPS-007 and TPS-010: DICOM RTSTRUCT/ROI import

Two concrete import defects were found and fixed on `angela`.

**Non-square rasterization (TPS-007).** `rt_utils` allocates each contour
canvas as `(Columns, Rows)` while OpenCV fills a 2D array as
`(Rows, Columns)`. Square clinical images hide this; the non-square mouse CT
rasterized on a swapped and clipped canvas. The loader now swaps only those two
metadata values around the rt-utils call and restores the datasets immediately
afterwards.

**Mirrored structures (TPS-010).** `read_dicom_to_vtk()` canonicalizes the CT
with `sitk.DICOMOrient(..., "LPS")`, but `rt_utils` rasterizes in raw DICOM
index order. The raw mask was being stamped straight onto the canonical CT's
dimensions, spacing, and origin, which is only correct when the series is
already LPS-aligned. For HFP, FFS, and FFP the mask came back mirrored against
the CT it described — silently, and plausibly enough to survive a visual check
on a roughly symmetric subject. Masks now pass through the same
`DICOMOrient` call as the CT, and a mask whose grid does not match the CT is
reported by name instead of being drawn. A regression test covering HFS, HFP,
FFS, descending slice order, and coronal acquisition lives at
`tests/test_rtstruct_orientation.py`.

The remaining TPS-007 work is validation and reporting. The importer should
validate and clearly report:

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

**Resolution on `angela`:** `utils.dose_grid_coverage()` reports the fraction
of a structure mask lying inside the dose grid's extent. Both grids are
axis-aligned in LPS, so this is an exact box test rather than an estimate, and
a dose grid coarser than the CT does not read as truncation.

The fraction is surfaced everywhere a truncated ROI could be mistaken for a
complete one:

- a **Dose cov.** column in the DVH and DRVH metrics tables, coloured amber
  below the tolerance, with every cell in the row carrying a tooltip saying
  the values describe the covered part only;
- a line on the DVH figure naming the truncated structures and their
  coverage, because a partly-scored ROI still plots a perfectly plausible
  curve;
- the dose-normalization label, when the anchor is a `Structure DVH stat`.
  This is the most consequential case: the scale factor rescales the entire
  plan, so a statistic drawn from part of an ROI must not pass unremarked.

The tolerance is `utils.DOSE_COVERAGE_WARN_THRESHOLD` (0.995 — slack for
float edge effects, not for missing anatomy). Coverage is reported rather
than enforced: evaluating only the scored part is a legitimate thing to do
deliberately, and refusing would block it. Covered by
`tests/test_dose_coverage.py`.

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

The RTSTRUCT orientation fix (TPS-010) has not been re-tested against the mouse
RTSTRUCT. It is covered by the synthetic regression test above, which
reproduces the mirrored output from the previous code and confirms the
corrected output. The mouse series is HFS, where old and new code agree, so
that case is unchanged.

