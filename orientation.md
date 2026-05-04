# Orientation Notes

## Coordinate systems

- **DICOM / VTK world space**: LPS (X+ = Left, Y+ = Posterior, Z+ = Superior)
- **NIfTI / ITK world space**: RAS (X+ = Right, Y+ = Anterior, Z+ = Superior)
  - LPS → RAS: flip X and Y (`x_ras = -x_lps`, `y_ras = -y_lps`, `z_ras = z_lps`)

## F, G, N vectors

`F`, `G`, `N` are unit vectors in **LPS** patient space extracted from the reader at load time and updated by the user's Flip / Rotate buttons.  They are **never** written back into the VTK image — the pixel buffer stays as loaded.

| Symbol | DICOM tag | Meaning |
|--------|-----------|---------|
| `F`    | IOP[0:3]  | Direction of increasing **column** index (row direction) |
| `G`    | IOP[3:6]  | Direction of increasing **row** index (column direction) |
| `N`    | `cross(F,G)` | Slice-stacking direction (normal) |

Default axial LPS: `F=[1,0,0]`, `G=[0,1,0]`, `N=[0,0,1]`

### Flip / Rotate operations (`ct_viewer.py`)

Only `self.F/G/N` change — the VTK pixel buffer is untouched.

| Button  | Effect |
|---------|--------|
| Flip X  | `F = -F` |
| Flip Y  | `G = -G` |
| Flip Z  | `N = -N` |
| Rot X   | `G, N = N, -G` |
| Rot Y   | `F, N = -N, F` |
| Rot Z   | `F, G = G, -F` |

## Saving NIfTI (`utils.save_nifti`)

Builds a 4×4 sform matrix directly from F, G, N and writes it via `vtkNIFTIImageWriter`.  The LPS→RAS flip is applied to X and Y columns of the matrix.  Because the sform carries the full orientation, no pixel reordering is needed.

## Saving DICOM (`utils.save_dicom`)

### Old broken approach (removed)

Manually detected flips via `F_arr[0] < 0`, `G_arr[1] < 0`, `N_arr[2] < 0` and tried to flip numpy slices.  Only worked for axis-aligned flips and computed wrong origin offsets; broke completely for rotations (axis swaps).

### Current approach — SimpleITK `DICOMOrient`

1. Convert VTK pixel buffer → numpy `(slices, rows, cols)` → `sitk.Image`
2. Set `SetDirection` from F, G, N (row-major 3×3 — each **column** is a VTK axis direction):
   ```
   direction = (F[0], G[0], N[0],
                F[1], G[1], N[1],
                F[2], G[2], N[2])
   ```
3. Call `sitk.DICOMOrient(img, "LPS")` — physically reorders voxels so the output image always has direction = identity and IOP = `[1,0,0, 0,1,0]`
4. Write one `.dcm` per slice; IPP per slice computed via `TransformIndexToPhysicalPoint((0, 0, k))`

This handles flips **and** axis-swap rotations correctly in one call.  Output is compatible with Eclipse, RayStation, and TOPAS (which all require axial identity IOP).

### Debug prints

Every save prints:
```
F=[…]  G=[…]  N=[…]
Input orientation:  RAI        ← detected from direction matrix
Output orientation: LPS        ← must always be LPS
```
If Input shows `LPS` even after flipping, F/G/N are not reaching `save_dicom` correctly.

## VTK pixel spacing bug (fixed in VTK 9.5)

`vtkDICOMImageReader` returned `PixelSpacing` in the wrong order (horizontal/vertical swapped) in versions < 9.5.  The bug was invisible for square pixels.  **Requires `vtk >= 9.5`** — pinned in `requirements.txt`.

## ZeroDivisionError in `_update_mpr_orientations`

`get_mpr_params` returns `spacing_n = abs(spacing[axis])`.  After certain flip/rotate combinations the dominant axis index can be wrong, yielding `spacing_n = 0`.  Fixed by clamping before the division:

```python
spacing_n = max(params["spacing_n"], 1e-6)
total = max(1, round(span / spacing_n)) + 1
```
