"""Home panel — FLASH TPS landing page (workspace status, recent files, quick actions)."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from panels.base import BasePanel


class HomePanel(BasePanel):
    title = "Home"

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(12)

        title = QLabel("FLASH TPS")
        title.setObjectName("appTitle")
        title.setAlignment(Qt.AlignCenter)
        f = title.font()
        f.setPointSize(28)
        f.setBold(True)
        title.setFont(f)
        root.addWidget(title)

        subtitle = QLabel("For research use only")
        subtitle.setObjectName("appSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)
        root.addWidget(subtitle)

        # ── Workflow stepper — mirrors MainWindow.workflow_state ────────────
        stepper = QHBoxLayout()
        stepper.setSpacing(6)
        stepper.addStretch()
        self._step_chips = []
        steps = (
            ("1", "Load CT",         "ct"),
            ("2", "Contours + PTV",  "ptv"),
            ("3", "Collimator BEV",  "bev"),
            ("4", "Monte Carlo",     "dose"),
            ("5", "Normalize",       "norm"),
            ("6", "DVH Review",      "dvh"),
        )
        for i, (num, label, key) in enumerate(steps):
            if i:
                arrow = QLabel("→")
                arrow.setObjectName("mutedLabel")
                stepper.addWidget(arrow)
            chip = QLabel(f"{num} · {label}")
            chip.setAlignment(Qt.AlignCenter)
            self._step_chips.append((key, f"{num} · {label}", chip))
            stepper.addWidget(chip)
        stepper.addStretch()
        root.addLayout(stepper)

        status_box = QGroupBox("Workspace Status")
        sg = QGridLayout(status_box)
        sg.setHorizontalSpacing(12)
        sg.setVerticalSpacing(8)

        rows = (
            ("CT Volume:",  "_ct_status",     "Not loaded"),
            ("Structures:", "_struct_status", "Not loaded"),
            ("PTV:",        "_ptv_status",    "Not selected"),
            ("Dose:",       "_dose_status",   "Not loaded"),
        )
        for r, (caption, attr, default_text) in enumerate(rows):
            cap = QLabel(caption)
            cf = cap.font()
            cf.setBold(True)
            cap.setFont(cf)
            sg.addWidget(cap, r, 0)
            value = QLabel(default_text)
            setattr(self, attr, value)
            sg.addWidget(value, r, 1)
        sg.setColumnStretch(1, 1)
        root.addWidget(status_box)
        self._status_box = status_box

        recent_box = QGroupBox("Recent Files")
        rh = QHBoxLayout(recent_box)
        rh.setSpacing(16)

        self._recent_btn_lists = {}
        recent_columns = (
            ("ct",       "CT Data"),
            ("dose",     "Dose Files"),
            ("rtstruct", "RT Structs"),
        )
        for category, label in recent_columns:
            col = QVBoxLayout()
            col.setSpacing(2)
            hdr = QLabel(label)
            hf = hdr.font()
            hf.setBold(True)
            hdr.setFont(hf)
            col.addWidget(hdr)
            btns = []
            for _ in range(self.app.recents.max_items):
                b = QPushButton()
                b.setFlat(True)
                b.setStyleSheet(
                    "QPushButton { text-align: left; color: palette(link); }"
                    "QPushButton:hover { text-decoration: underline; }"
                )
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

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self._action_btns = []
        for text, slot in (
            ("Save Study…",  self._save_study),
            ("Open Study…",  self._open_study),
            ("Load CT…",     self._load_ct),
            ("Load Dose…",   self._load_dose),
            ("Load RTSTRUCT…", self._load_rtstruct),
        ):
            b = QPushButton(text)
            if text == "Load CT…":
                b.setObjectName("primaryButton")
            b.clicked.connect(slot)
            actions.addWidget(b, 1)
            self._action_btns.append(b)
        root.addLayout(actions)
        # No second load while one runs: grey out recents + actions.
        self.app.ct_panel.busy_changed.connect(
            lambda busy: [w.setEnabled(not busy)
                          for w in [recent_box, *self._action_btns]])

        self.refresh_status()

    # ── Status / recents ────────────────────────────────────────────────

    def refresh_status(self):
        """Re-read state from the CT panel and recents store, repaint labels."""
        import theme

        ct = self.app.ct_panel
        c = theme.current_colors()
        loaded_style = f"color: {c['ready']}; font-weight: 600;"
        empty_style = f"color: {c['muted']};"

        # Tab readiness indicators track the same state — keep them in sync.
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

        ptv = getattr(ct, "ptv_name", None)
        if ptv and ptv in getattr(ct, "structures", {}):
            self._ptv_status.setText(ptv)
            self._ptv_status.setStyleSheet(loaded_style)
        else:
            self._ptv_status.setText("Not selected")
            self._ptv_status.setStyleSheet(empty_style)

        if ct.image:
            d = ct.image.GetDimensions()
            sp = ct.image.GetSpacing()
            self._ct_status.setText(
                f"{d[0]}×{d[1]}×{d[2]} vox  |  {sp[0]:.3f} mm"
            )
            self._ct_status.setStyleSheet(loaded_style)
        else:
            self._ct_status.setText("Not loaded")
            self._ct_status.setStyleSheet(empty_style)

        if ct.dose_image:
            self._dose_status.setText(f"loaded (max {ct._max_dose:.2f} Gy)")
            self._dose_status.setStyleSheet(loaded_style)
        else:
            self._dose_status.setText("Not loaded")
            self._dose_status.setStyleSheet(empty_style)

        n = len(ct.structures)
        if n:
            self._struct_status.setText(
                f"{n} structure{'s' if n != 1 else ''} loaded"
            )
            self._struct_status.setStyleSheet(loaded_style)
        else:
            self._struct_status.setText("Not loaded")
            self._struct_status.setStyleSheet(empty_style)

        for category, btns in self._recent_btn_lists.items():
            entries = self.app.recents.get(category)
            for i, btn in enumerate(btns):
                if i < len(entries):
                    path = entries[i]
                    label = Path(path).name or path
                    btn.setText(label)
                    btn.setToolTip(path)
                    btn.setVisible(True)
                else:
                    btn.setVisible(False)

    def update_stepper(self, state):
        """Repaint the workflow chips: green = done, blue = current step,
        muted = upcoming. Called by MainWindow.update_workflow_status."""
        if not hasattr(self, "_step_chips"):
            return
        import theme

        c = theme.current_colors()
        base = (
            "padding: 3px 10px; border-radius: 10px; font-size: 12px;"
            " font-weight: 600; border: 1px solid"
        )
        current_marked = False
        for key, label, chip in self._step_chips:
            done = bool(state.get(key))
            if done:
                chip.setText(f"✓ {label}")
                chip.setStyleSheet(
                    f"{base} {c['ready']}; color: {c['ready']};"
                    " background: transparent;"
                )
            elif not current_marked:
                current_marked = True
                chip.setText(label)
                chip.setStyleSheet(
                    f"{base} {c['accent_hi']}; color: white;"
                    f" background: {c['accent']};"
                )
            else:
                chip.setText(label)
                chip.setStyleSheet(
                    f"{base} {c['border']}; color: {c['muted']};"
                    " background: transparent;"
                )

    def _make_recent_handler(self, category, btn):
        def _handler():
            path = btn.toolTip()
            if not path:
                return
            ct = self.app.ct_panel
            if category == "ct":
                # Navigate first so the CT panel is laid out before the
                # initial Render — avoids the brief mis-sized viewport.
                self.app.navigate_to("ct")
                ct._load_path(path)
                return
            if not ct.image:
                QMessageBox.warning(self, "No CT", "Load a CT scan first.")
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

    # ── Quick action slots ──────────────────────────────────────────────

    def _save_study(self):
        self.app._on_save_study()   # quick-save if study is open, else prompts

    def _open_study(self):
        self.app._on_open_study()

    def _load_ct(self):
        self.app.activateWindow()
        msg = QMessageBox(self)
        msg.setWindowTitle("Load CT")
        msg.setText("DICOM folder or NIfTI file?")
        btn_dicom = msg.addButton("DICOM Folder", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI File", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()
        path = None
        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select NIfTI file", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            self.app.recents.add("ct", path)
            # Navigate first so the CT panel is laid out at its final size
            # before _load_path's initial Render runs.
            self.app.navigate_to("ct")
            self.app.ct_panel._load_path(path)

    def _load_dose(self):
        self.app.navigate_to("ct")   # so the busy strip is in view
        self.app.ct_panel._on_load_rtdose()

    def _load_rtstruct(self):
        self.app.activateWindow()
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self.app.navigate_to("ct")
            self.app.ct_panel._on_load_rtstruct_path(path)
