"""Auto-discovery loader for contributor extension panels in ``extensions/``.

Any ``.py`` file placed in this folder (not starting with ``_``) that defines a
subclass of :class:`panels.base.BasePanel` is discovered at startup:

- ``auto_mount = True`` (the default on ``BasePanel``): mounts immediately as a
  tab in the main window.
- ``auto_mount = False`` (used by bundled examples): stays hidden at startup so
  the default five-tab clinical layout is unchanged, and can be toggled live
  from the ``View`` menu under ``Extensions`` or enabled at launch with
  ``python main.py --examples``.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
from pathlib import Path

from panels.base import BasePanel

log = logging.getLogger(__name__)

EXTENSIONS_DIR = Path(__file__).resolve().parent


def _load_module_from_file(py_file: Path, default_dir: bool):
    if default_dir:
        return importlib.import_module(f"extensions.{py_file.stem}")
    mod_name = f"flash_tps_ext_{py_file.stem}_{abs(hash(py_file.resolve()))}"
    spec = importlib.util.spec_from_file_location(mod_name, py_file)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _panel_classes_in_module(mod) -> list[type[BasePanel]]:
    explicit = getattr(mod, "EXTENSION_PANELS", None)
    if explicit is not None:
        return [
            cls
            for cls in explicit
            if inspect.isclass(cls) and issubclass(cls, BasePanel) and cls is not BasePanel
        ]
    found: list[type[BasePanel]] = []
    for obj in vars(mod).values():
        if (
            inspect.isclass(obj)
            and issubclass(obj, BasePanel)
            and obj is not BasePanel
            and obj.__module__ == mod.__name__
            and not obj.__name__.startswith("_")
        ):
            found.append(obj)
    return found


def load_extensions(
    window,
    *,
    directory: str | Path | None = None,
    enable_examples: bool = False,
) -> list[BasePanel]:
    """Discover and register extension panels from ``directory`` onto ``window``."""
    ext_dir = Path(directory).resolve() if directory is not None else EXTENSIONS_DIR
    if not ext_dir.is_dir():
        return []

    is_default_dir = ext_dir == EXTENSIONS_DIR
    registered: list[BasePanel] = []

    for py_file in sorted(ext_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        try:
            mod = _load_module_from_file(py_file, default_dir=is_default_dir)
            if mod is None:
                continue
            for panel_cls in _panel_classes_in_module(mod):
                should_mount = bool(getattr(panel_cls, "auto_mount", True)) or bool(
                    enable_examples
                )
                panel = window.register_panel(panel_cls, mount=should_mount)
                registered.append(panel)
        except Exception as exc:
            log.warning("Extension load skipped for %s: %s", py_file.name, exc)

    return registered
