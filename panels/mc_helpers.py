"""Pure non-Qt helpers for TOPAS Monte Carlo parameter composition and output inspection.

Provides regex-safe TOPAS parameter editing, phase-space ``.header`` parsing,
``.ap`` XYCoordinates polygon bounds and ``TsAperture`` ``RMax`` validation,
``ShowSpecificSlices*`` CT dimension clamping, template-relative path resolution
when composing run files into a separate output directory, live throughput/ETA
formatting, and simulated DICOM RT Dose output inspection.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
from pathlib import Path
import re

import numpy as np


_TOPAS_KEY_RE = re.compile(r"^([sbidu]v?)c?:[ \t]*(.+)$")
_HIST_LINE_RE = re.compile(
    r"^([ \t]*(?:ic?:[ \t]*)?So/[^\s=/]+/NumberOfHistoriesInRun)[ \t]*=[ \t]*([^\n]*)$",
    re.MULTILINE,
)
_HIST_INT_RE = re.compile(
    r"^[ \t]*(?:ic?:[ \t]*)?So/[^\s=/]+/NumberOfHistoriesInRun[ \t]*=[ \t]*(\d+)",
    re.MULTILINE,
)
_THREADS_INT_RE = re.compile(
    r"^[ \t]*ic?:[ \t]*Ts/NumberOfThreads[ \t]*=[ \t]*(\d+)",
    re.MULTILINE,
)
_HISTORY_INTERVAL_RE = re.compile(
    r"^[ \t]*ic?:[ \t]*Ts/ShowHistoryCountAtInterval[ \t]*=[ \t]*(\d+)",
    re.MULTILINE,
)
_APERTURE_TYPE_RE = re.compile(
    r'^[ \t]*sc?:[ \t]*Ge/([^\s=/]+)/Type[ \t]*=[ \t]*"TsAperture"',
    re.MULTILINE,
)
_APERTURE_RMAX_RE = re.compile(
    r"^[ \t]*dc?:[ \t]*Ge/([^\s=/]+)/RMax[ \t]*=[ \t]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]*(mm|cm|m)\b",
    re.MULTILINE,
)
_SOURCE_TYPE_RE = re.compile(
    r"^[ \t]*sc?:[ \t]*So/([^\s=/]+)/Type[ \t]*=",
    re.MULTILINE,
)
_STDOUT_HISTORY_RE = re.compile(
    r"(?:\bHistory(?:\s+count)?\s*[:=]?\s*([\d,]+)(?:\s*(?:of|/)\s*([\d,]+))?"
    r"|-->\s*Event\s+([\d,]+)\s+starts)",
    re.IGNORECASE,
)
_STDOUT_RUN_RE = re.compile(
    r"(?:###\s*Run\s+(\d+)\s+starts|\bRun\s*[:=]\s*(\d+)|\bRun\s+(\d+)\s+(?:starts|of\s+\d+|,\s*History))",
    re.IGNORECASE,
)
_PHSP_ORIG_HIST_RE = re.compile(
    r"Number\s+of\s+Original\s+Histories\s*:\s*(\d+)", re.IGNORECASE
)
_PHSP_REACHED_HIST_RE = re.compile(
    r"Number\s+of\s+Original\s+Histories\s+that\s+Reached\s+Phase\s+Space\s*:\s*(\d+)",
    re.IGNORECASE,
)
_PHSP_PARTICLES_RE = re.compile(
    r"Number\s+of\s+Scored\s+Particles\s*:\s*(\d+)", re.IGNORECASE
)
_PHSP_MAX_KE_RE = re.compile(
    r"Maximum\s+Kinetic\s+Energy\s+of\s+([^\s:]+)\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*MeV",
    re.IGNORECASE,
)
_SHOW_SLICES_RE = re.compile(
    r"^([ \t]*ivc?:[ \t]*Ge/([^\s=/]+)/ShowSpecificSlices([XYZ]))([ \t]*=[ \t]*)([^\n#]*?)([ \t]*(?:#[^\n]*)?)$",
    re.MULTILINE,
)
_INCLUDE_FILE_RE = re.compile(
    r"^([ \t]*includeFile[ \t]*=[ \t]*)([^\n#]*?)([ \t]*(?:#[^\n]*)?)$",
    re.MULTILINE,
)
_REL_QUOTED_PARAM_RE = re.compile(
    r'^([ \t]*sc?:[ \t]*(?:Ge/[^\s=/]+/(?:InputFile|DicomDirectory)|So/[^\s=/]+/PhaseSpaceFileName)[ \t]*=[ \t]*")([^"]+)(")',
    re.MULTILINE,
)

_LENGTH_UNIT_TO_MM = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
}


def _set_topas(content: str, key: str, rhs: str) -> str:
    """Replace ``key = ...`` in TOPAS parameter text, or append if absent.

    When ``key`` begins with a TOPAS type prefix (such as ``d:``, ``s:``, ``i:``,
    ``b:``, ``u:``, ``sv:``, or their changeable ``c`` variants ``dc:``, ``sc:``,
    ``ic:``, ``bc:``, ``uc:``, ``svc:``), existing lines using either ``<type>:``
    or ``<type>c:`` are updated in-place while preserving their prefix rather
    than appending a duplicate parameter that would crash TOPAS.
    """
    m_key = _TOPAS_KEY_RE.match(key.strip())
    if m_key:
        base_type, param_name = m_key.group(1), m_key.group(2).strip()
        lhs_pat = re.escape(base_type) + r"c?:[ \t]*" + re.escape(param_name)
    else:
        lhs_pat = r"(?:[sbidu]v?c?:[ \t]*)?" + re.escape(key.strip())

    pattern = re.compile(
        r"^([ \t]*" + lhs_pat + r")[ \t]*=[ \t]*[^\n]*$",
        re.MULTILINE,
    )
    if pattern.search(content):
        return pattern.sub(lambda m: f"{m.group(1)} = {rhs}", content, count=1)
    prefix = content.rstrip() + "\n" if content.strip() else ""
    return f"{prefix}{key.strip()} = {rhs}\n"


set_topas = _set_topas


def _is_uncertainty_dcm(path: str | os.PathLike[str]) -> bool:
    """Return True if ``path`` looks like a TOPAS uncertainty or std-dev DICOM."""
    low = Path(path).name.lower()
    return "uncertainty" in low or "stddev" in low


is_uncertainty_dcm = _is_uncertainty_dcm


def _format_elapsed(seconds: float) -> str:
    """Format elapsed duration in seconds as ``MM:SS`` or ``H:MM:SS``."""
    total = max(0, int(round(seconds)))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    if hh > 0:
        return f"{hh:d}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


format_elapsed = _format_elapsed


def format_display_rate(rate: float) -> str:
    """Format a particle throughput rate (histories/s) with anti-jitter rounding."""
    if rate >= 1000.0:
        return f"{round(rate, -2):,.0f}/s"
    if rate >= 100.0:
        return f"{round(rate, -1):,.0f}/s"
    if rate >= 10.0:
        return f"{rate:,.0f}/s"
    return f"{rate:.1f}/s"


def format_throughput_eta(
    current_history: int,
    target_histories: int | None,
    elapsed_s: float,
    rate_hps: float | None = None,
    eta_s: float | None = None,
) -> str:
    """Format compact ``(<rate>/s · ETA MM:SS)`` suffix when throughput is measurable."""
    if current_history <= 0 or elapsed_s < 0.5:
        return ""
    rate = float(rate_hps) if rate_hps is not None and rate_hps > 0 else (current_history / elapsed_s)
    if not math.isfinite(rate) or rate <= 0.0:
        return ""
    rate_txt = format_display_rate(rate)
    if target_histories is not None and target_histories > current_history:
        rem_s = (
            float(eta_s)
            if eta_s is not None and math.isfinite(eta_s)
            else (target_histories - current_history) / rate
        )
        return f" ({rate_txt} · ETA {_format_elapsed(max(0.0, rem_s))})"
    return f" ({rate_txt})"


def find_aperture_components(content: str) -> list[str]:
    """Return ordered unique ``TsAperture`` component names declared in ``content``."""
    return list(dict.fromkeys(_APERTURE_TYPE_RE.findall(content)))


_find_aperture_components = find_aperture_components


def inspect_aperture_rmax_mm(
    content: str,
    comp_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Extract numeric ``Ge/<Comp>/RMax`` outer radii (in mm) for ``TsAperture`` components."""
    allowed = set(comp_names) if comp_names is not None else set(find_aperture_components(content))
    rmax_mm: dict[str, float] = {}
    for m in _APERTURE_RMAX_RE.finditer(content):
        comp, raw_val, unit = m.group(1), m.group(2), m.group(3)
        if allowed and comp not in allowed:
            continue
        scale = _LENGTH_UNIT_TO_MM.get(unit)
        if scale is None:
            continue
        try:
            val_mm = float(raw_val) * scale
        except ValueError:
            continue
        if val_mm > 0.0:
            rmax_mm[comp] = val_mm
    return rmax_mm


def parse_phsp_header_text(text: str) -> dict[str, int | float] | None:
    """Parse TOPAS ``.header`` metadata text into history and particle counts."""
    info: dict[str, int | float] = {}
    m_orig = _PHSP_ORIG_HIST_RE.search(text)
    if m_orig:
        info["original_histories"] = int(m_orig.group(1))
    m_reached = _PHSP_REACHED_HIST_RE.search(text)
    if m_reached:
        info["reached_histories"] = int(m_reached.group(1))
    m_part = _PHSP_PARTICLES_RE.search(text)
    if m_part:
        info["scored_particles"] = int(m_part.group(1))

    max_ke = 0.0
    for m_ke in _PHSP_MAX_KE_RE.finditer(text):
        try:
            max_ke = max(max_ke, float(m_ke.group(2)))
        except ValueError:
            pass
    if max_ke > 0.0:
        info["max_kinetic_energy_mev"] = max_ke

    return info if info else None


_parse_phsp_header = parse_phsp_header_text


def inspect_phsp_header(phsp_path: str | os.PathLike[str] | None) -> dict[str, int | float] | None:
    """Parse ``<stem>.header`` next to ``phsp_path`` if present."""
    if not phsp_path:
        return None
    target = os.fspath(phsp_path)
    stem, ext = os.path.splitext(target)
    header_path = target if ext.lower() == ".header" else f"{stem}.header"
    if not os.path.isfile(header_path):
        return None
    try:
        text = Path(header_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return parse_phsp_header_text(text)


_inspect_phsp_header = inspect_phsp_header


def inspect_source_text(text: str) -> dict:
    """Extract ``TsAperture`` components, ``RMax`` bounds, histories, and threads."""
    apertures = find_aperture_components(text)
    rmax_mm = inspect_aperture_rmax_mm(text, apertures)
    hist_vals = [int(v) for v in _HIST_INT_RE.findall(text)]
    thr_m = _THREADS_INT_RE.search(text)
    return {
        "apertures": apertures,
        "aperture_rmax_mm": rmax_mm,
        "histories": sum(hist_vals) if hist_vals else None,
        "threads": int(thr_m.group(1)) if thr_m else None,
    }


def inspect_ap_file(path: str | os.PathLike[str]) -> dict:
    """Parse and validate a TOPAS ``XYCoordinates`` ``.ap`` polygon file (mm).

    Returns a dictionary with ``point_count``, ``unique_points``, ``points``,
    ``width_mm``, ``height_mm``, ``max_radius_mm``, and ``radius_cm``.
    Raises ``ValueError`` or ``OSError`` if the file is missing or malformed.
    """
    pts: list[tuple[float, float]] = []
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        if not first:
            raise ValueError("File is empty")
        try:
            count = int(first.strip())
        except ValueError as exc:
            raise ValueError("First line must be the number of points") from exc
        if count <= 0:
            raise ValueError("Aperture must have at least one point")

        read = 0
        while read < count:
            line = f.readline()
            if not line:
                raise ValueError("File ended before all points were read")
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) != 2:
                raise ValueError(f"Invalid coordinate on line {read + 2}: {stripped}")
            try:
                x, y = float(parts[0]), float(parts[1])
            except ValueError as exc:
                raise ValueError(f"Non-numeric coordinate on line {read + 2}") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Non-finite coordinate on line {read + 2}")
            pts.append((x, y))
            read += 1

    arr = np.asarray(pts, dtype=np.float64)
    x_min, y_min = map(float, arr.min(axis=0))
    x_max, y_max = map(float, arr.max(axis=0))
    width_mm = float(x_max - x_min)
    height_mm = float(y_max - y_min)
    max_r_mm = float(np.max(np.hypot(arr[:, 0], arr[:, 1])))
    area_mm2 = (
        0.5
        * float(
            abs(
                np.dot(arr[:, 0], np.roll(arr[:, 1], -1))
                - np.dot(arr[:, 1], np.roll(arr[:, 0], -1))
            )
        )
        if len(arr) >= 3
        else 0.0
    )

    unique_pts = count
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6:
        unique_pts = len(pts) - 1

    return {
        "point_count": count,
        "unique_points": unique_pts,
        "points": pts,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "area_mm2": area_mm2,
        "area_cm2": area_mm2 / 100.0,
        "max_radius_mm": max_r_mm,
        "radius_cm": (max_r_mm / 10.0) if max_r_mm > 0.0 else 1.0,
    }


def validate_aperture(path: str | os.PathLike[str]) -> tuple[int, float]:
    """Validate ``path`` and return ``(point_count, radius_cm)``."""
    info = inspect_ap_file(path)
    return int(info["point_count"]), float(info["radius_cm"])


def clamp_show_specific_slices(
    content: str,
    ct_dims: Sequence[int] | None,
) -> tuple[str, list[str]]:
    """Clamp out-of-bounds ``ShowSpecificSlicesX/Y/Z`` indices to ``max(0, n_axis // 2)``.

    Negative TOPAS sentinel values (``-1`` center slice, ``-2`` first/center/last)
    and valid ``0 <= idx < n_axis`` indices are preserved unchanged.
    """
    if ct_dims is None or len(ct_dims) < 3:
        return content, []

    axis_sizes = {
        "X": int(ct_dims[0]),
        "Y": int(ct_dims[1]),
        "Z": int(ct_dims[2]),
    }
    notes: list[str] = []

    def _replace(m: re.Match) -> str:
        lhs, comp, axis, eq_sep, raw_rhs, comment = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
            m.group(6) or "",
        )
        n_axis = axis_sizes.get(axis, 0)
        if n_axis <= 0:
            return m.group(0)

        tokens = raw_rhs.split()
        if len(tokens) < 2:
            return m.group(0)
        try:
            vec_len = int(tokens[0])
            vals = [int(tok) for tok in tokens[1 : 1 + vec_len]]
        except ValueError:
            return m.group(0)
        if vec_len <= 0 or len(vals) != vec_len:
            return m.group(0)

        if not any(v >= n_axis for v in vals):
            return m.group(0)

        fallback_idx = max(0, n_axis // 2)
        clamped_raw = [fallback_idx if v >= n_axis else v for v in vals]
        deduped = list(dict.fromkeys(clamped_raw))
        rest = tokens[1 + vec_len :]
        new_rhs = " ".join([str(len(deduped)), *(str(v) for v in deduped), *rest])
        notes.append(
            f"Ge/{comp}/ShowSpecificSlices{axis}: {vals} clamped to {deduped} (CT {axis}={n_axis})"
        )
        return f"{lhs}{eq_sep}{new_rhs}{comment}"

    updated = _SHOW_SLICES_RE.sub(_replace, content)
    return updated, notes


def _resolve_rel_against_dirs(
    rel_path: str,
    search_dirs: Sequence[Path],
    allow_phsp_stem: bool = False,
) -> str | None:
    cleaned = rel_path.strip()
    if not cleaned or os.path.isabs(cleaned):
        return None
    for base in search_dirs:
        cand = base / cleaned
        if cand.exists():
            return os.path.abspath(str(cand)).replace("\\", "/")
        if allow_phsp_stem:
            cand_phsp = base / f"{cleaned}.phsp"
            if cand_phsp.exists():
                stem_abs = os.path.splitext(os.path.abspath(str(cand_phsp)))[0]
                return stem_abs.replace("\\", "/")
    return None


def resolve_template_relative_paths(
    content: str,
    template_dir: str | os.PathLike[str] | None,
    extra_dirs: Sequence[str | os.PathLike[str]] = (),
) -> str:
    """Resolve relative ``includeFile`` and geometry/source file paths against ``template_dir``.

    OpenTOPAS resolves ``includeFile = ../...`` and relative ``InputFile`` /
    ``DicomDirectory`` paths against the directory of the parameter file rather
    than ``TOPAS_PARAMETER_PATH``. Resolving existing template-relative paths
    into canonical POSIX paths allows composed run/preview files to live cleanly
    in ``mc_runs/`` without touching the template directory.
    """
    dirs: list[Path] = []
    for raw in (template_dir, *extra_dirs):
        if raw:
            p = Path(os.path.abspath(os.fspath(raw)))
            if p not in dirs:
                dirs.append(p)
            try:
                rp = p.resolve()
                if rp not in dirs:
                    dirs.append(rp)
            except OSError:
                pass
    if not dirs:
        return content

    def _sub_include(m: re.Match) -> str:
        prefix, raw_rhs, comment = m.group(1), m.group(2), m.group(3) or ""
        stripped = raw_rhs.strip()
        if not stripped:
            return m.group(0)
        whole = _resolve_rel_against_dirs(stripped, dirs)
        if whole is not None:
            return f"{prefix}{whole}{comment}"

        tokens = stripped.split()
        changed = False
        resolved_tokens: list[str] = []
        for tok in tokens:
            unquoted = tok.strip('"')
            hit = _resolve_rel_against_dirs(unquoted, dirs)
            if hit is not None:
                resolved_tokens.append(f'"{hit}"' if " " in hit else hit)
                changed = True
            else:
                resolved_tokens.append(tok)
        if changed:
            return f"{prefix}{' '.join(resolved_tokens)}{comment}"
        return m.group(0)

    def _sub_quoted(m: re.Match) -> str:
        prefix, val, suffix = m.group(1), m.group(2), m.group(3)
        is_phsp = "PhaseSpaceFileName" in prefix
        hit = _resolve_rel_against_dirs(val, dirs, allow_phsp_stem=is_phsp)
        if hit is not None:
            return f"{prefix}{hit}{suffix}"
        return m.group(0)

    out = _INCLUDE_FILE_RE.sub(_sub_include, content)
    out = _REL_QUOTED_PARAM_RE.sub(_sub_quoted, out)
    return out


def replace_source_histories(content: str, count: int) -> str:
    """Set every ``So/<Source>/NumberOfHistoriesInRun`` line to ``count``."""
    if _HIST_LINE_RE.search(content):
        return _HIST_LINE_RE.sub(rf"\1 = {int(count)}", content)
    src_m = _SOURCE_TYPE_RE.search(content)
    src_name = src_m.group(1) if src_m else "PhaseSpaceSource"
    return _set_topas(
        content, f"i:So/{src_name}/NumberOfHistoriesInRun", str(int(count))
    )


def adaptive_history_count_interval(total_histories: int | None) -> int | None:
    """Return a clean ``1-2-5 * 10^k`` progress interval (~1% of ``total_histories``) for large runs."""
    if total_histories is None or int(total_histories) < 20_000:
        return None
    raw = max(100.0, int(total_histories) / 100.0)
    exp = int(math.floor(math.log10(raw)))
    base = 10 ** exp
    best = min(
        (1 * base, 2 * base, 5 * base, 10 * base),
        key=lambda cand: abs(math.log10(cand) - math.log10(raw)),
    )
    return int(best)


def apply_adaptive_history_interval(
    content: str,
    total_histories: int | None,
) -> tuple[str, int | None]:
    """Scale overly chatty ``Ts/ShowHistoryCountAtInterval`` up to ~1% steps on ``>= 20,000`` runs."""
    if total_histories is None or int(total_histories) < 20_000:
        return content, None
    total = int(total_histories)
    m = _HISTORY_INTERVAL_RE.search(content)
    if not m:
        return content, None
    cur_interval = int(m.group(1))
    if cur_interval <= 0 or cur_interval >= total // 200:
        return content, None
    step = adaptive_history_count_interval(total)
    if step is None or step <= cur_interval:
        return content, None
    return _set_topas(content, "i:Ts/ShowHistoryCountAtInterval", str(step)), step


def extract_total_histories(
    content: str,
    beam_source_mode: str = "param",
    phsp_header: dict | None = None,
) -> int | None:
    """Estimate total simulated histories from composed TOPAS parameter text."""
    m_mult = re.search(
        r"^[ \t]*ic?:[ \t]*So/[^\s=/]+/PhaseSpaceMultipleUse[ \t]*=[ \t]*(\d+)",
        content,
        re.MULTILINE,
    )
    if m_mult and int(m_mult.group(1)) > 0 and beam_source_mode == "phsp" and phsp_header:
        per_cycle = phsp_header.get("reached_histories") or phsp_header.get("original_histories")
        if per_cycle and int(per_cycle) > 0:
            return int(m_mult.group(1)) * int(per_cycle)
    vals = [int(v) for v in _HIST_INT_RE.findall(content)]
    total = sum(vals)
    return total if total > 0 else None


def inspect_dicom_dose(path: str | os.PathLike[str]) -> dict | None:
    """Inspect a simulated DICOM RT Dose file and return grid and dose summary stats.

    Returns ``{path, shape, grid_dims, max_gy, mean_nonzero_gy, nonzero_voxels, total_voxels}``,
    or ``None`` if ``path`` does not exist or has no readable pixel array.
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        import pydicom

        ds = pydicom.dcmread(os.fspath(path))
        raw = ds.pixel_array
    except Exception:
        return None

    scaling = float(getattr(ds, "DoseGridScaling", 1.0) or 1.0)
    dose_gy = np.asarray(raw, dtype=np.float64) * scaling
    shape = tuple(int(v) for v in dose_gy.shape)
    if dose_gy.ndim == 3:
        nz, ny, nx = shape
        grid_dims = (nx, ny, nz)
    elif dose_gy.ndim == 2:
        ny, nx = shape
        grid_dims = (nx, ny, 1)
    else:
        grid_dims = (int(dose_gy.size), 1, 1)

    pos_mask = dose_gy > 0.0
    nonzero = int(np.count_nonzero(pos_mask))
    max_gy = float(np.max(dose_gy)) if dose_gy.size else 0.0
    mean_nz_gy = float(np.mean(dose_gy[pos_mask])) if nonzero > 0 else 0.0

    return {
        "path": os.fspath(path),
        "shape": shape,
        "grid_dims": grid_dims,
        "max_gy": max_gy,
        "mean_nonzero_gy": mean_nz_gy,
        "nonzero_voxels": nonzero,
        "total_voxels": int(dose_gy.size),
    }


_DICOM_PATIENT_TYPE_RE = re.compile(
    r'^[ \t]*sc?:[ \t]*Ge/([^\s=/]+)/Type[ \t]*=[ \t]*"TsDicomPatient"',
    re.MULTILINE,
)
_PATIENT_HL_RE = re.compile(
    r"^[ \t]*dc?:[ \t]*Ge/PatientHL[ \t]*=[ \t]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]*(mm|cm|m)\b",
    re.MULTILINE,
)
_SCORER_PROP_RE = re.compile(
    r'^[ \t]*[sbidu]v?c?:[ \t]*Sc/([^\s=/]+)/(Component|OutputType|Quantity)[ \t]*=[ \t]*"([^"]*)"',
    re.MULTILINE,
)


def find_dicom_patient_components(content: str) -> list[str]:
    """Return ordered ``TsDicomPatient`` component names in ``content``."""
    comps = list(dict.fromkeys(_DICOM_PATIENT_TYPE_RE.findall(content)))
    if "Patient" not in comps and re.search(
        r'^[ \t]*sc?:[ \t]*Ge/Patient/DicomDirectory[ \t]*=',
        content,
        re.MULTILINE,
    ):
        comps.append("Patient")
    return comps


def extract_dicom_directory(content: str, comp_name: str = "Patient") -> str | None:
    """Return uncommented ``Ge/<comp_name>/DicomDirectory`` string if present."""
    m = re.search(
        rf'^[ \t]*sc?:[ \t]*Ge/{re.escape(comp_name)}/DicomDirectory[ \t]*=[ \t]*"([^"]+)"',
        content,
        re.MULTILINE,
    )
    return m.group(1).strip() if m else None


def extract_template_patient_hl_cm(content: str) -> float | None:
    """Extract numeric ``Ge/PatientHL`` half-length in cm if declared."""
    m = _PATIENT_HL_RE.search(content)
    if not m:
        return None
    scale_mm = _LENGTH_UNIT_TO_MM.get(m.group(2))
    if scale_mm is None:
        return None
    try:
        val_cm = float(m.group(1)) * scale_mm / 10.0
    except ValueError:
        return None
    return val_cm if val_cm > 0.0 else None


def fast_dicom_box_half_lengths_cm(
    dicom_dir: str | os.PathLike[str] | None,
) -> tuple[float, float, float] | None:
    """Compute CT half-lengths ``(hlx_cm, hly_cm, hlz_cm)`` from first/last DICOM headers only."""
    if not dicom_dir or not os.path.isdir(dicom_dir):
        return None
    try:
        with os.scandir(dicom_dir) as it:
            all_files = sorted(
                entry.path
                for entry in it
                if entry.is_file() and not entry.name.startswith(".")
            )
    except OSError:
        return None
    if not all_files:
        return None

    dcm_files = [p for p in all_files if p.lower().endswith(".dcm")] or all_files
    try:
        import pydicom

        first = pydicom.dcmread(dcm_files[0], stop_before_pixels=True, force=True)
        last = (
            pydicom.dcmread(dcm_files[-1], stop_before_pixels=True, force=True)
            if len(dcm_files) > 1
            else first
        )
        cols = int(getattr(first, "Columns", 0) or 0)
        rows = int(getattr(first, "Rows", 0) or 0)
        if cols <= 0 or rows <= 0:
            return None
        ps = [float(v) for v in getattr(first, "PixelSpacing", [1.0, 1.0])]
        row_sp_mm, col_sp_mm = float(ps[0]), float(ps[1])
        iop = [float(v) for v in getattr(first, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
        row_dir = np.abs(np.asarray(iop[0:3], dtype=np.float64))
        col_dir = np.abs(np.asarray(iop[3:6], dtype=np.float64))
        slc_dir = np.abs(np.cross(iop[0:3], iop[3:6]))
        norm_s = float(np.linalg.norm(slc_dir))
        slc_dir = slc_dir / norm_s if norm_s > 1e-9 else np.array([0.0, 0.0, 1.0])

        dz_mm = 0.0
        n_slices = len(dcm_files)
        if (
            n_slices > 1
            and hasattr(first, "ImagePositionPatient")
            and hasattr(last, "ImagePositionPatient")
        ):
            ipp0 = np.asarray([float(v) for v in first.ImagePositionPatient], dtype=np.float64)
            ipp1 = np.asarray([float(v) for v in last.ImagePositionPatient], dtype=np.float64)
            dz_mm = float(np.linalg.norm(ipp1 - ipp0)) / float(n_slices - 1)
        if dz_mm <= 1e-6:
            dz_mm = float(
                getattr(first, "SpacingBetweenSlices", 0.0)
                or getattr(first, "SliceThickness", 1.0)
                or 1.0
            )
            dz_mm = abs(dz_mm)

        ext_mm = (
            float(cols) * col_sp_mm * row_dir
            + float(rows) * row_sp_mm * col_dir
            + float(n_slices) * dz_mm * slc_dir
        )
        hl_cm = (
            float(ext_mm[0] / 20.0),
            float(ext_mm[1] / 20.0),
            float(ext_mm[2] / 20.0),
        )
        if min(hl_cm) <= 0.0:
            return None
        return hl_cm
    except Exception:
        return None


def compute_ct_half_lengths_cm(
    ct_panel,
    content: str,
) -> tuple[float, float, float]:
    """Determine CT bounding-box half-lengths ``(hlx_cm, hly_cm, hlz_cm)`` in LPS."""
    ct_img = getattr(ct_panel, "image", None) if ct_panel is not None else None
    if ct_img is not None:
        dims = np.asarray(ct_img.GetDimensions(), dtype=np.float64)
        sp = np.asarray(ct_img.GetSpacing(), dtype=np.float64)
        if dims.size >= 3 and np.all(dims > 0) and np.all(sp > 0):
            hl_vtk = dims * sp / 20.0
            f_vec = getattr(ct_panel, "F", None)
            g_vec = getattr(ct_panel, "G", None)
            n_vec = getattr(ct_panel, "N", None)
            if f_vec is not None and g_vec is not None and n_vec is not None:
                mat = np.abs(np.column_stack((f_vec, g_vec, n_vec)))
                hl_lps = mat @ hl_vtk
            else:
                hl_lps = hl_vtk
            return (float(hl_lps[0]), float(hl_lps[1]), float(hl_lps[2]))

    comps = find_dicom_patient_components(content) or ["Patient"]
    for comp in comps:
        dicom_dir = extract_dicom_directory(content, comp)
        if dicom_dir:
            box_hl = fast_dicom_box_half_lengths_cm(dicom_dir)
            if box_hl is not None:
                return box_hl

    pat_hl = extract_template_patient_hl_cm(content)
    if pat_hl is not None:
        return (3.3, float(pat_hl), 6.66)
    return (3.3, 3.3, 6.66)


def compute_ptv_preview_frame_cm(
    ct_panel,
    patient_hl_cm: Sequence[float],
) -> dict[str, float | str] | None:
    """Compute PTV wireframe box center offset and half-lengths (cm) inside ``Patient``."""
    if ct_panel is None or getattr(ct_panel, "image", None) is None:
        return None
    ptv_name = getattr(ct_panel, "ptv_name", None) or getattr(ct_panel, "_ptv_name", None)
    structures = getattr(ct_panel, "structures", None) or {}
    if not ptv_name or ptv_name not in structures:
        return None
    mask_vtk = structures[ptv_name].get("vtk_mask")
    if mask_vtk is None or mask_vtk.GetPointData().GetScalars() is None:
        return None

    from vtk.util import numpy_support

    m_dims = mask_vtk.GetDimensions()
    if min(m_dims) <= 0:
        return None
    raw = numpy_support.vtk_to_numpy(mask_vtk.GetPointData().GetScalars())
    arr_zyx = np.reshape(raw, (int(m_dims[2]), int(m_dims[1]), int(m_dims[0])))
    nz_z = np.flatnonzero(np.any(arr_zyx > 0, axis=(1, 2)))
    if nz_z.size == 0:
        return None
    nz_y = np.flatnonzero(np.any(arr_zyx > 0, axis=(0, 2)))
    nz_x = np.flatnonzero(np.any(arr_zyx > 0, axis=(0, 1)))
    if nz_y.size == 0 or nz_x.size == 0:
        return None

    x0, x1 = int(nz_x[0]), int(nz_x[-1])
    y0, y1 = int(nz_y[0]), int(nz_y[-1])
    z0, z1 = int(nz_z[0]), int(nz_z[-1])

    m_org = np.asarray(mask_vtk.GetOrigin(), dtype=np.float64)
    m_sp = np.asarray(mask_vtk.GetSpacing(), dtype=np.float64)
    ptv_center_mm = m_org + 0.5 * np.array([x0 + x1, y0 + y1, z0 + z1], dtype=np.float64) * m_sp
    ptv_hl_cm = 0.5 * np.array([x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1], dtype=np.float64) * np.abs(m_sp) / 10.0

    ct_img = ct_panel.image
    ct_dims = np.asarray(ct_img.GetDimensions(), dtype=np.float64)
    ct_org = np.asarray(ct_img.GetOrigin(), dtype=np.float64)
    ct_sp = np.asarray(ct_img.GetSpacing(), dtype=np.float64)
    ct_center_mm = ct_org + 0.5 * (ct_dims - 1.0) * ct_sp

    delta_vtk_cm = (ptv_center_mm - ct_center_mm) / 10.0
    f_vec = getattr(ct_panel, "F", None)
    g_vec = getattr(ct_panel, "G", None)
    n_vec = getattr(ct_panel, "N", None)
    if f_vec is not None and g_vec is not None and n_vec is not None:
        mat = np.asarray(np.column_stack((f_vec, g_vec, n_vec)), dtype=np.float64)
        offset_cm = mat @ delta_vtk_cm
        hl_cm = np.abs(mat) @ ptv_hl_cm
    else:
        offset_cm = delta_vtk_cm
        hl_cm = ptv_hl_cm

    # Keep daughter TargetFrame strictly inside mother Patient box (margin 0.001 cm)
    margin = 0.001
    clamped_hl: list[float] = []
    clamped_off: list[float] = []
    for axis in range(3):
        p_hl = max(0.01, float(patient_hl_cm[axis]))
        h = min(max(0.005, float(hl_cm[axis])), max(0.005, p_hl - 2.0 * margin))
        max_d = max(0.0, p_hl - h - margin)
        d = float(np.clip(offset_cm[axis], -max_d, max_d))
        clamped_hl.append(h)
        clamped_off.append(d)

    return {
        "name": str(ptv_name),
        "dx_cm": clamped_off[0],
        "dy_cm": clamped_off[1],
        "dz_cm": clamped_off[2],
        "hlx_cm": clamped_hl[0],
        "hly_cm": clamped_hl[1],
        "hlz_cm": clamped_hl[2],
    }


def convert_dicom_patient_to_preview_box(
    content: str,
    patient_hl_cm: Sequence[float] | None = None,
    target_frame: dict | None = None,
) -> str:
    """Replace ``TsDicomPatient`` with a fast wireframe ``TsBox`` for Qt preview."""
    comps = find_dicom_patient_components(content)
    if not comps:
        return content

    if patient_hl_cm is None:
        patient_hl_cm = compute_ct_half_lengths_cm(None, content)
    hlx_cm, hly_cm, hlz_cm = (
        float(patient_hl_cm[0]),
        float(patient_hl_cm[1]),
        float(patient_hl_cm[2]),
    )

    comp_set = set(comps)
    patient_scorers = {
        m.group(1)
        for m in _SCORER_PROP_RE.finditer(content)
        if m.group(2) == "Component" and m.group(3).strip() in comp_set
    }

    comp_pat = "|".join(re.escape(c) for c in comps)
    dicom_param_re = re.compile(
        rf"^[ \t]*[sbidu]v?c?:[ \t]*Ge/(?:{comp_pat})/"
        r"(?:DicomDirectory|DicomModalityTags|ShowSpecificSlices[A-Za-z]*|CloneRTDoseGridFrom)\b"
    )
    schneider_re = re.compile(
        r"^[ \t]*includeFile[ \t]*=[^\n#]*HUtoMaterialSchneider",
        re.IGNORECASE,
    )
    scorer_re = (
        re.compile(
            rf"^[ \t]*[sbidu]v?c?:[ \t]*Sc/(?:{'|'.join(re.escape(s) for s in sorted(patient_scorers))})/"
        )
        if patient_scorers
        else None
    )

    kept_lines: list[str] = []
    for line in content.splitlines():
        if dicom_param_re.match(line):
            continue
        if schneider_re.match(line):
            continue
        if scorer_re is not None and scorer_re.match(line):
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines) + ("\n" if content.endswith("\n") else "")

    for comp in comps:
        out = _set_topas(out, f"s:Ge/{comp}/Type", '"TsBox"')
        out = _set_topas(out, f"s:Ge/{comp}/Material", '"G4_AIR"')
        out = _set_topas(out, f"d:Ge/{comp}/HLX", f"{hlx_cm:.4f} cm")
        out = _set_topas(out, f"d:Ge/{comp}/HLY", f"{hly_cm:.4f} cm")
        out = _set_topas(out, f"d:Ge/{comp}/HLZ", f"{hlz_cm:.4f} cm")
        out = _set_topas(out, f"s:Ge/{comp}/DrawingStyle", '"WireFrame"')
        out = _set_topas(out, f"s:Ge/{comp}/Color", '"skyblue"')

    if target_frame and not re.search(
        r"^[ \t]*sc?:[ \t]*Ge/TargetFrame/Type\b", out, re.MULTILINE
    ):
        parent_comp = comps[0]
        tf_lines = [
            "",
            "# --- Target (PTV) wireframe preview ---",
            's:Ge/TargetFrame/Type = "TsBox"',
            f's:Ge/TargetFrame/Parent = "{parent_comp}"',
            's:Ge/TargetFrame/Material = "G4_AIR"',
            f"d:Ge/TargetFrame/HLX = {float(target_frame['hlx_cm']):.4f} cm",
            f"d:Ge/TargetFrame/HLY = {float(target_frame['hly_cm']):.4f} cm",
            f"d:Ge/TargetFrame/HLZ = {float(target_frame['hlz_cm']):.4f} cm",
            f"d:Ge/TargetFrame/TransX = {float(target_frame['dx_cm']):.4f} cm",
            f"d:Ge/TargetFrame/TransY = {float(target_frame['dy_cm']):.4f} cm",
            f"d:Ge/TargetFrame/TransZ = {float(target_frame['dz_cm']):.4f} cm",
            's:Ge/TargetFrame/DrawingStyle = "WireFrame"',
            's:Ge/TargetFrame/Color = "red"',
        ]
        out = out.rstrip() + "\n" + "\n".join(tf_lines) + "\n"

    return out


def inject_companion_uncertainty_scorer(content: str, ts: str) -> str:
    """Append a companion binary ``Sum + Standard_Deviation`` scorer for each DICOM patient scorer."""
    patient_comps = set(find_dicom_patient_components(content)) | {"Patient"}
    props: dict[str, dict[str, str]] = {}
    for m in _SCORER_PROP_RE.finditer(content):
        sc_name, prop_key, prop_val = m.group(1), m.group(2), m.group(3).strip()
        props.setdefault(sc_name, {})[prop_key] = prop_val

    blocks: list[str] = []
    for idx, (sc_name, info) in enumerate(props.items()):
        if sc_name.endswith("Unc"):
            continue
        comp = info.get("Component", "")
        out_type = info.get("OutputType", "")
        if comp not in patient_comps or out_type.upper() != "DICOM":
            continue
        unc_name = f"{sc_name}Unc"
        if unc_name in props or re.search(
            rf"^[ \t]*[sbidu]v?c?:[ \t]*Sc/{re.escape(unc_name)}/",
            content,
            re.MULTILINE,
        ):
            continue
        quantity = info.get("Quantity") or "DoseToMedium"
        out_file = f"dose_unc_{ts}" if idx == 0 else f"dose_unc_{sc_name}_{ts}"
        blocks.extend(
            [
                "",
                f"# --- Companion voxel-wise uncertainty scorer for {sc_name} ---",
                f's:Sc/{unc_name}/Quantity = "{quantity}"',
                f's:Sc/{unc_name}/Component = "{comp}"',
                f'b:Sc/{unc_name}/OutputToConsole = "False"',
                f's:Sc/{unc_name}/OutputType = "binary"',
                f's:Sc/{unc_name}/OutputFile = "{out_file}"',
                f's:Sc/{unc_name}/IfOutputFileAlreadyExists = "Overwrite"',
                f'b:Sc/{unc_name}/OutputAfterRun = "True"',
                f'sv:Sc/{unc_name}/Report = 2 "Sum" "Standard_Deviation"',
            ]
        )

    if not blocks:
        return content
    return content.rstrip() + "\n" + "\n".join(blocks) + "\n"
