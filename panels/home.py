"""Home panel — FLASH TPS landing page (workflow, workspace status, recents, actions)."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import icons
from panels.base import BasePanel
from panels.figures import format_dose_stat


def _set_state_object_name(widget, name):
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class HomePanel(BasePanel):
    title = "Home"

    def _build(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.addStretch(1)

        container = QWidget()
        container.setMaximumWidth(940)
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root = QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(0, 2, 0, 2)
        brand_row.setSpacing(14)
        brand_row.addStretch(1)

        self._brand_logo = QLabel()
        self._brand_logo.setObjectName("brandLogo")
        self._brand_logo.setFixedSize(icons.HOME_LOGO_SIZE, icons.HOME_LOGO_SIZE)
        self._brand_logo.setAlignment(Qt.AlignCenter)
        self._brand_logo.setPixmap(icons.get_app_logo_pixmap(icons.HOME_LOGO_SIZE))
        self._brand_logo.setToolTip("FLASH Treatment Planning System")
        brand_row.addWidget(self._brand_logo)

        brand_text_col = QVBoxLayout()
        brand_text_col.setContentsMargins(0, 0, 0, 0)
        brand_text_col.setSpacing(2)
        brand_text_col.addStretch(1)

        title = QLabel("FLASH")
        title.setObjectName("appTitle")
        f = title.font()
        f.setPointSize(21)
        f.setWeight(QFont.DemiBold)
        title.setFont(f)
        self._brand_title = title
        brand_text_col.addWidget(title)

        subtitle = QLabel("Research Treatment Planning System · For research use only")
        subtitle.setObjectName("appSubtitle")
        self._brand_subtitle = subtitle
        brand_text_col.addWidget(subtitle)

        brand_text_col.addStretch(1)
        brand_row.addLayout(brand_text_col)
        brand_row.addStretch(1)
        root.addLayout(brand_row)

        stepper = QHBoxLayout()
        stepper.setSpacing(6)
        stepper.addStretch()
        self._step_chips = []
        steps = (
            ("1", "Load CT",          "ct"),
            ("2", "Structures & PTV", "ptv"),
            ("3", "Collimator (BEV)", "bev"),
            ("4", "Monte Carlo",      "dose"),
            ("5", "Normalize Dose",   "norm"),
            ("6", "DVH Evaluation",   "dvh"),
        )
        for i, (num, label, key) in enumerate(steps):
            if i:
                arrow = QLabel("›")
                arrow.setObjectName("mutedLabel")
                stepper.addWidget(arrow)
            text = f"{num} · {label}"
            chip = QLabel(text)
            chip.setObjectName("stepPending")
            chip.setAlignment(Qt.AlignCenter)
            self._step_chips.append((key, text, chip))
            stepper.addWidget(chip)
        stepper.addStretch()
        root.addLayout(stepper)

        status_box = QGroupBox("Workspace Status")
        status_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        sg = QGridLayout(status_box)
        sg.setHorizontalSpacing(16)
        sg.setVerticalSpacing(6)

        rows = (
            ("CT Volume",    "_ct_status",     "Not loaded"),
            ("Structures",   "_struct_status", "Not loaded"),
            ("Target (PTV)", "_ptv_status",    "Not selected"),
            ("Monte Carlo",  "_mc_status",     "Not configured"),
            ("RT Dose",      "_dose_status",   "Not loaded"),
        )
        for r, (caption, attr, default_text) in enumerate(rows):
            cap = QLabel(caption)
            cap.setObjectName("fieldLabel")
            sg.addWidget(cap, r, 0)
            value = QLabel(default_text)
            value.setObjectName("statusEmpty")
            setattr(self, attr, value)
            sg.addWidget(value, r, 1)
        sg.setColumnStretch(1, 1)
        root.addWidget(status_box)
        self._status_box = status_box

        recent_box = QGroupBox("Recent Files")
        recent_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        rh = QHBoxLayout(recent_box)
        rh.setSpacing(20)

        self._recent_btn_lists = {}
        self._recent_empty_labels = {}
        recent_columns = (
            ("ct",       "CT Volumes"),
            ("rtstruct", "Structure Sets"),
            ("dose",     "RT Dose"),
        )
        for category, label in recent_columns:
            col = QVBoxLayout()
            col.setSpacing(2)
            hdr = QLabel(label)
            hdr.setObjectName("columnHeader")
            col.addWidget(hdr)

            empty = QLabel("No recent files")
            empty.setObjectName("mutedLabel")
            empty.setContentsMargins(6, 0, 6, 0)
            col.addWidget(empty)
            self._recent_empty_labels[category] = empty

            btns = []
            for _ in range(self.app.recents.max_items):
                b = QPushButton()
                b.setObjectName("recentItem")
                b.setCursor(Qt.PointingHandCursor)
                b.setVisible(False)
                b.clicked.connect(self._make_recent_handler(category, b))
                col.addWidget(b)
                btns.append(b)
            col.addStretch()
            self._recent_btn_lists[category] = btns
            rh.addLayout(col, 1)
        root.addWidget(recent_box)
        self._recent_box = recent_box
        root.addStretch(1)

        action_bar = QWidget()
        action_bar.setObjectName("homeActionBar")
        actions = QHBoxLayout(action_bar)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        actions.addStretch(1)
        self._action_btns = []
        for text, slot in (
            ("Open Study…",         self._open_study),
            ("Save Study",          self._save_study),
            ("Load CT…",            self._load_ct),
            ("Load Structure Set…", self._load_rtstruct),
            ("Load RT Dose…",       self._load_dose),
        ):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            if text == "Load CT…":
                b.setObjectName("primaryButton")
            b.clicked.connect(slot)
            actions.addWidget(b)
            self._action_btns.append(b)
        actions.addStretch(1)
        root.addWidget(action_bar)

        outer.addWidget(container, 1)
        outer.addStretch(1)

        if hasattr(self.app.ct_panel, "busy_changed"):
            self.app.ct_panel.busy_changed.connect(
                lambda busy: [
                    w.setEnabled(not busy)
                    for w in (recent_box, *self._action_btns)
                ]
            )

        self.refresh_status()

    def refresh_status(self):
        """Re-read state from the CT panel and recents store."""
        ct = self.app.ct_panel

        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

        ptv = getattr(ct, "ptv_name", None)
        if ptv and ptv in getattr(ct, "structures", {}):
            self._ptv_status.setText(ptv)
            _set_state_object_name(self._ptv_status, "statusReady")
        else:
            self._ptv_status.setText("Not selected")
            _set_state_object_name(self._ptv_status, "statusEmpty")

        if ct.image:
            d = ct.image.GetDimensions()
            sp = ct.image.GetSpacing()
            self._ct_status.setText(
                f"{d[0]} × {d[1]} × {d[2]}  ·  {sp[0]:.3f} × {sp[1]:.3f} × {sp[2]:.3f} mm"
            )
            _set_state_object_name(self._ct_status, "statusReady")
        else:
            self._ct_status.setText("Not loaded")
            _set_state_object_name(self._ct_status, "statusEmpty")

        if ct.dose_image:
            self._dose_status.setText(f"Max {format_dose_stat(ct._max_dose, 2)} Gy")
            _set_state_object_name(self._dose_status, "statusReady")
        else:
            self._dose_status.setText("Not loaded")
            _set_state_object_name(self._dose_status, "statusEmpty")

        n = len(ct.structures)
        if n:
            self._struct_status.setText(f"{n} structure{'s' if n != 1 else ''}")
            _set_state_object_name(self._struct_status, "statusReady")
        else:
            self._struct_status.setText("Not loaded")
            _set_state_object_name(self._struct_status, "statusEmpty")

        self._refresh_mc_status()

        for category, btns in self._recent_btn_lists.items():
            entries = self.app.recents.get(category)
            self._recent_empty_labels[category].setVisible(not entries)
            for i, btn in enumerate(btns):
                if i < len(entries):
                    path = entries[i]
                    btn.setText(Path(path).name or path)
                    btn.setToolTip(path)
                    btn.setVisible(True)
                else:
                    btn.setVisible(False)

    def _refresh_mc_status(self):
        """Update the Monte Carlo workspace status row without triggering recursion."""
        if not hasattr(self, "_mc_status"):
            return
        mc = getattr(self.app, "mc_panel", None)
        if mc is None:
            self._mc_status.setText("Not configured")
            _set_state_object_name(self._mc_status, "statusEmpty")
            return

        if hasattr(mc, "is_running"):
            running = bool(mc.is_running())
        else:
            proc = getattr(mc, "topas_process", None)
            running = bool(proc is not None and proc.poll() is None)

        if running:
            self._mc_status.setText("Simulation running…")
            _set_state_object_name(self._mc_status, "statusReady")
            return

        mode = getattr(mc, "beam_source_mode", "param")
        ap_file = getattr(mc, "aperture_file", None)
        ap_ready = bool(ap_file and Path(ap_file).is_file()) or bool(
            getattr(mc, "aperture_sent", False)
        )

        if mode == "phsp":
            tpl = getattr(mc, "template_file", None)
            phsp = getattr(mc, "phsp_file", None)
            if tpl and Path(tpl).is_file() and phsp and Path(phsp).is_file():
                text = f"Phase Space · {Path(phsp).name}"
                if ap_ready:
                    text += " · Aperture ready"
                self._mc_status.setText(text)
                _set_state_object_name(self._mc_status, "statusReady")
            elif ap_ready:
                self._mc_status.setText("Phase Space · Aperture ready")
                _set_state_object_name(self._mc_status, "statusReady")
            else:
                self._mc_status.setText("Not configured")
                _set_state_object_name(self._mc_status, "statusEmpty")
        else:
            prm = getattr(mc, "parameter_file", None)
            if prm and Path(prm).is_file():
                text = f"Parameter · {Path(prm).name}"
                if ap_ready:
                    text += " · Aperture ready"
                self._mc_status.setText(text)
                _set_state_object_name(self._mc_status, "statusReady")
            elif ap_ready:
                self._mc_status.setText("Aperture ready")
                _set_state_object_name(self._mc_status, "statusReady")
            else:
                self._mc_status.setText("Not configured")
                _set_state_object_name(self._mc_status, "statusEmpty")

    def update_stepper(self, state):
        """Update workflow stepper chips via QSS object names."""
        if not hasattr(self, "_step_chips"):
            return
        current_marked = False
        for key, label, chip in self._step_chips:
            if state.get(key):
                chip.setText(f"✓ {label}")
                _set_state_object_name(chip, "stepDone")
            elif not current_marked:
                current_marked = True
                chip.setText(label)
                _set_state_object_name(chip, "stepActive")
            else:
                chip.setText(label)
                _set_state_object_name(chip, "stepPending")

    def on_theme_changed(self):
        """Re-sync status and stepper badges when the theme toggles."""
        self.refresh_status()

    def _make_recent_handler(self, category, btn):
        def _handler():
            path = btn.toolTip()
            ct = self.app.ct_panel
            if not path or getattr(ct, "busy", False):
                return
            if category == "ct":
                self.app.navigate_to("ct")
                ct._load_path(path)
                return
            if not ct.image:
                QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
                return
            self.app.navigate_to("ct")
            if category == "rtstruct":
                if path.endswith((".nii", ".nii.gz")):
                    ct._on_load_nifti_seg_path(path)
                else:
                    ct._on_load_rtstruct_path(path)
            elif category == "dose":
                ct._on_load_rtdose_path(path)
        return _handler

    def _save_study(self):
        if getattr(self.app.ct_panel, "busy", False):
            return
        self.app._on_save_study()

    def _open_study(self):
        if getattr(self.app.ct_panel, "busy", False):
            return
        self.app._on_open_study()

    def _load_ct(self):
        if getattr(self.app.ct_panel, "busy", False):
            return
        self.app.activateWindow()
        msg = QMessageBox(self)
        msg.setWindowTitle("Load CT")
        msg.setText("Select CT input format:")
        btn_dicom = msg.addButton("DICOM Series…", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI Volume…", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()
        path = None
        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select CT DICOM Folder")
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select CT NIfTI Volume", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            self.app.recents.add("ct", path)
            self.app.navigate_to("ct")
            self.app.ct_panel._load_path(path)

    def _load_dose(self):
        if getattr(self.app.ct_panel, "busy", False):
            return
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        self.app.navigate_to("ct")
        self.app.ct_panel._on_load_rtdose()

    def _load_rtstruct(self):
        if getattr(self.app.ct_panel, "busy", False):
            return
        self.app.activateWindow()
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load RT Structure Set", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self.app.navigate_to("ct")
            self.app.ct_panel._on_load_rtstruct_path(path)
