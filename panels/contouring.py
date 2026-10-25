"""Geometry helpers for the CT viewer's interactive contouring section.

Pure numpy — no Qt, no VTK — so the rasterisation and slice-interpolation
maths can be exercised standalone (see the doctest-style checks in
``tests/test_contouring.py``).

Conventions
-----------
Mask volumes are ``uint8`` arrays shaped ``(nz, ny, nx)``, matching what
:meth:`CTViewerPanel._build_mask_vtk_image` expects.

A *slice axis* is given in **voxel-axis** terms — ``0 = x`` (sagittal),
``1 = y`` (coronal), ``2 = z`` (axial) — which is the same numbering the
MPR views store in ``views[name]["axis"]``. Numpy's axis for the same plane
is ``2 - axis``.

Within a slice the two remaining voxel axes are ordered ascending: the
*lower* one is the column, the *higher* one is the row. So an axial slice
(axis 2) is ``(row=y, col=x)``, coronal (axis 1) is ``(row=z, col=x)``, and
sagittal (axis 0) is ``(row=z, col=y)``. Polygons are passed as ``(col, row)``
pairs in continuous voxel coordinates.
"""

import numpy as np

# slice axis (voxel terms) → (column voxel axis, row voxel axis)
PLANE_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}

AXIS_NAMES = {0: "Sagittal", 1: "Coronal", 2: "Axial"}


def numpy_axis(axis):
    """Voxel axis (x=0, y=1, z=2) → numpy axis of a (nz, ny, nx) volume."""
    return 2 - axis


def slice_selector(axis, index):
    """Index tuple selecting one slice of a (nz, ny, nx) volume (writable)."""
    if axis == 2:                     # constant z → axial
        return (int(index),)
    if axis == 1:                     # constant y → coronal
        return (slice(None), int(index))
    return (slice(None), slice(None), int(index))   # constant x → sagittal


def slice_shape(vol_shape, axis):
    """(rows, cols) of a slice taken along ``axis`` from a (nz, ny, nx) volume."""
    nz, ny, nx = vol_shape
    return {0: (nz, ny), 1: (nz, nx), 2: (ny, nx)}[axis]


def n_slices(vol_shape, axis):
    nz, ny, nx = vol_shape
    return {0: nx, 1: ny, 2: nz}[axis]


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------

def _line_pixels(p0, p1):
    """Integer pixels along a segment (simple DDA), as (cols, rows)."""
    (c0, r0), (c1, r1) = p0, p1
    n = int(max(abs(c1 - c0), abs(r1 - r0))) + 1
    cols = np.round(np.linspace(c0, c1, n)).astype(int)
    rows = np.round(np.linspace(r0, r1, n)).astype(int)
    return cols, rows


def rasterize_polygon(shape, poly, closed=True):
    """Fill a polygon into a boolean array of ``shape`` = (rows, cols).

    ``poly`` is a sequence of ``(col, row)`` points in continuous voxel
    coordinates. The polygon interior *and* its outline are set, so even a
    stroke too thin to contain any pixel centre still marks something.
    """
    rows, cols = shape
    out = np.zeros((rows, cols), dtype=bool)
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return out

    # --- interior via matplotlib's point-in-polygon test, bbox-limited ---
    if len(pts) >= 3:
        c_lo = max(int(np.floor(pts[:, 0].min())), 0)
        c_hi = min(int(np.ceil(pts[:, 0].max())) + 1, cols)
        r_lo = max(int(np.floor(pts[:, 1].min())), 0)
        r_hi = min(int(np.ceil(pts[:, 1].max())) + 1, rows)
        if c_hi > c_lo and r_hi > r_lo:
            from matplotlib.path import Path

            cc, rr = np.meshgrid(
                np.arange(c_lo, c_hi), np.arange(r_lo, r_hi), indexing="xy"
            )
            probe = np.column_stack([cc.ravel(), rr.ravel()]).astype(float)
            inside = Path(pts).contains_points(probe).reshape(cc.shape)
            out[r_lo:r_hi, c_lo:c_hi] |= inside

    # --- outline, so thin/degenerate strokes are never lost ---
    segs = list(zip(pts, pts[1:]))
    if closed and len(pts) > 2:
        segs.append((pts[-1], pts[0]))
    for a, b in segs:
        cs, rs = _line_pixels(a, b)
        keep = (cs >= 0) & (cs < cols) & (rs >= 0) & (rs < rows)
        out[rs[keep], cs[keep]] = True
    if len(pts) == 1:
        c, r = int(round(pts[0][0])), int(round(pts[0][1]))
        if 0 <= c < cols and 0 <= r < rows:
            out[r, c] = True
    return out


def paint_polygon(vol, axis, index, poly, erase=False, closed=True):
    """Burn a polygon into one slice of ``vol`` in place. Returns voxels changed."""
    index = int(index)
    if not (0 <= index < n_slices(vol.shape, axis)):
        return 0
    stamp = rasterize_polygon(slice_shape(vol.shape, axis), poly, closed=closed)
    if not stamp.any():
        return 0
    sel = slice_selector(axis, index)
    before = vol[sel].copy()
    if erase:
        vol[sel] = np.where(stamp, 0, vol[sel])
    else:
        vol[sel] = np.where(stamp, 1, vol[sel])
    return int((vol[sel] != before).sum())


# ---------------------------------------------------------------------------
# Slice bookkeeping
# ---------------------------------------------------------------------------

def contoured_slices(vol, axis):
    """Sorted indices of slices along ``axis`` that contain any voxels."""
    other = tuple(a for a in range(3) if a != numpy_axis(axis))
    hits = vol.any(axis=other)
    return [int(i) for i in np.flatnonzero(hits)]


# ---------------------------------------------------------------------------
# Shape-based (signed-distance) interpolation between contoured slices
# ---------------------------------------------------------------------------

def _edt_sq_scipy(binary):
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(binary) ** 2


def _dt_1d(f):
    """Felzenszwalb & Huttenlocher 1-D squared distance transform."""
    n = len(f)
    d = np.empty(n, dtype=float)
    v = np.zeros(n, dtype=int)
    z = np.empty(n + 1, dtype=float)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def _edt_sq_numpy(binary):
    """Exact squared EDT without scipy (distance to the nearest False pixel)."""
    big = 1e12
    f = np.where(binary, big, 0.0)
    for _ in range(2):                       # rows, then columns
        f = np.apply_along_axis(_dt_1d, 1, f)
        f = f.T
    return f


def edt_sq(binary):
    """Squared Euclidean distance to the nearest zero pixel."""
    binary = np.asarray(binary, dtype=bool)
    if not binary.any():
        return np.zeros(binary.shape, dtype=float)
    try:
        return _edt_sq_scipy(binary)
    except Exception:                        # scipy is an optional dependency
        return _edt_sq_numpy(binary)


def signed_distance(mask):
    """Signed distance field: negative inside the mask, positive outside."""
    mask = np.asarray(mask, dtype=bool)
    inside = np.sqrt(edt_sq(mask))           # distance from inside to boundary
    outside = np.sqrt(edt_sq(~mask))         # distance from outside to boundary
    return outside - inside


def _bbox_union(a, b, pad=2):
    rows = np.flatnonzero(a.any(axis=1) | b.any(axis=1))
    cols = np.flatnonzero(a.any(axis=0) | b.any(axis=0))
    if len(rows) == 0 or len(cols) == 0:
        return None
    r0 = max(int(rows[0]) - pad, 0)
    r1 = min(int(rows[-1]) + pad + 1, a.shape[0])
    c0 = max(int(cols[0]) - pad, 0)
    c1 = min(int(cols[-1]) + pad + 1, a.shape[1])
    return r0, r1, c0, c1


def _blend_prepare(mask_a, mask_b):
    """Pre-compute the two cropped signed-distance fields for a gap.

    Returns ``(box, sdf_a, sdf_b)`` or ``None``. Hoisting this out of the
    per-slice loop matters: the distance transform is by far the expensive
    part, and it only depends on the two *key* slices.
    """
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    box = _bbox_union(mask_a, mask_b)
    if box is None:
        return None
    r0, r1, c0, c1 = box
    return (
        box,
        signed_distance(mask_a[r0:r1, c0:c1]),
        signed_distance(mask_b[r0:r1, c0:c1]),
    )


def _blend_at(shape, prepared, t):
    box, sdf_a, sdf_b = prepared
    r0, r1, c0, c1 = box
    out = np.zeros(shape, dtype=bool)
    out[r0:r1, c0:c1] = ((1.0 - t) * sdf_a + t * sdf_b) <= 0.0
    return out


def interpolate_between(mask_a, mask_b, t):
    """Shape-based blend of two binary slices at fraction ``t`` ∈ (0, 1).

    Interpolating the signed distance fields (rather than the pixels) keeps a
    single connected, smoothly-moving contour even when the two slices differ
    a lot in size or position — this is the standard "morphological /
    shape-based" interpolation used by treatment-planning systems.
    """
    mask_a = np.asarray(mask_a, dtype=bool)
    prepared = _blend_prepare(mask_a, mask_b)
    if prepared is None:
        return np.zeros(mask_a.shape, dtype=bool)
    return _blend_at(mask_a.shape, prepared, t)


def interpolate_missing(vol, axis, max_gap=None):
    """Fill un-contoured slices between contoured ones, in place.

    Returns ``(n_slices_filled, gaps_skipped)``. Gaps wider than ``max_gap``
    (when given) are left alone, which keeps an accidental stray contour at
    the far end of the volume from generating a huge bogus structure.
    """
    keys = contoured_slices(vol, axis)
    if len(keys) < 2:
        return 0, 0

    filled = skipped = 0
    for k1, k2 in zip(keys, keys[1:]):
        gap = k2 - k1
        if gap < 2:
            continue
        if max_gap is not None and gap - 1 > max_gap:
            skipped += 1
            continue
        m1 = vol[slice_selector(axis, k1)].astype(bool)
        m2 = vol[slice_selector(axis, k2)].astype(bool)
        prepared = _blend_prepare(m1, m2)      # distance transforms: once per gap
        if prepared is None:
            continue
        for k in range(k1 + 1, k2):
            t = (k - k1) / float(gap)
            blend = _blend_at(m1.shape, prepared, t)
            if not blend.any():
                continue
            sel = slice_selector(axis, k)
            vol[sel] = np.where(blend, 1, vol[sel])
            filled += 1
    return filled, skipped
