# -*- coding: utf-8 -*-
"""Responsive sidebar, plot-panel, and top-navigation layout helpers."""

from PyQt5 import QtCore, QtWidgets

from .appearance import apply_layout


_NOISE_TEXTS = ("Options for RBF", "Options for kBL", "Options for KBL")

# ---- Tuning knobs (you can change these numbers manually) ----
TOPBAR_GUTTER = 0  # kept for compatibility; top bar now uses layouts
PLOT_SHIFT_DX = 0  # kept for compatibility; plot area now uses layouts


def _set_label_style_clean(widget: QtWidgets.QWidget) -> None:
    for lab in widget.findChildren(QtWidgets.QLabel):
        try:
            lab.setStyleSheet("background: transparent;")
        except Exception:
            pass


def _text_contains_noise(t: str) -> bool:
    if not t:
        return False
    ts = t.strip()
    for n in _NOISE_TEXTS:
        if n in ts:
            return True
    return False


def _hide_noise_global(root: QtWidgets.QWidget, allow_groupboxes=None) -> None:
    """Hide ghost labels AND ghost groupboxes (titles) from old absolute layout."""
    allow_groupboxes = allow_groupboxes or set()

    for lab in root.findChildren(QtWidgets.QLabel):
        try:
            if _text_contains_noise(lab.text()):
                lab.hide()
        except Exception:
            pass

    for gb in root.findChildren(QtWidgets.QGroupBox):
        try:
            if gb in allow_groupboxes:
                continue
            if _text_contains_noise(gb.title()):
                gb.hide()
        except Exception:
            pass


def _hide_top_bar_frames(root: QtWidgets.QWidget) -> None:
    try:
        for fr in root.findChildren(QtWidgets.QFrame):
            if fr.frameShape() in (QtWidgets.QFrame.HLine, QtWidgets.QFrame.VLine, QtWidgets.QFrame.Box,
                                   QtWidgets.QFrame.Panel):
                fr.setStyleSheet("border:0px; background: transparent;")
    except Exception:
        pass


def _clear_layout_widget(parent: QtWidgets.QWidget) -> None:
    lay = parent.layout()
    if lay is None:
        return
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w is not None:
            w.setParent(parent)
    QtWidgets.QWidget().setLayout(lay)


def _hide_unmanaged_children(container: QtWidgets.QWidget, keep: set) -> None:
    for ch in container.findChildren((QtWidgets.QLabel, QtWidgets.QFrame, QtWidgets.QGroupBox)):
        if ch in keep:
            continue
        try:
            if isinstance(ch, QtWidgets.QGroupBox) and _text_contains_noise(ch.title()):
                ch.hide()
            elif isinstance(ch, QtWidgets.QLabel) and _text_contains_noise(ch.text()):
                ch.hide()
            elif isinstance(ch, QtWidgets.QFrame):
                ch.hide()
            else:
                ch.hide()
        except Exception:
            pass


def _ensure_field_width(widget: QtWidgets.QWidget, min_w: int = 120) -> None:
    try:
        widget.setMinimumWidth(min_w)
        widget.setMaximumWidth(16777215)
        widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    except Exception:
        pass


def _shift_plot_panel_right(self, dx: int = None) -> None:
    """Add a gutter between sidebar and plot area. Uses plot_panel geometry if available."""
    if dx is None:
        dx = PLOT_SHIFT_DX
    plot = getattr(self.ui, "plot_panel", None)
    if plot is None:
        return
    try:
        # If plot is layout-managed, moving may be ignored; we also add an internal left margin.
        plot.move(plot.x() + dx, plot.y())
        plot.resize(max(200, plot.width() - dx), plot.height())
    except Exception:
        pass
    try:
        lay = plot.layout()
        if lay is not None:
            m = lay.contentsMargins()
            lay.setContentsMargins(m.left() + dx, m.top(), m.right(), m.bottom())
    except Exception:
        pass
    try:
        plot.setFrameShape(QtWidgets.QFrame.NoFrame)
    except Exception:
        pass


def _install_resize_hook(self) -> None:
    if getattr(self, "_safe_refactor_resize_hook_installed", False):
        return
    self._safe_refactor_resize_hook_installed = True

    self._plot_resize_timer = QtCore.QTimer(self)
    self._plot_resize_timer.setSingleShot(True)
    self._plot_resize_timer.timeout.connect(self._refresh_current_plot_size)

    class ResizeFilter(QtCore.QObject):
        def eventFilter(filter_self, obj, event):
            if event.type() == QtCore.QEvent.Resize:
                if obj is self:
                    apply_layout(self)
                self._plot_resize_timer.start(80)
            return False

    self._layout_filter = ResizeFilter(self)
    self.installEventFilter(self._layout_filter)
    self.ui.plot_panel.viewport().installEventFilter(self._layout_filter)


def _refactor_ui_layout(self) -> None:
    try:
        _set_label_style_clean(self)
        allow = set()
        for name in ("project_frame", "RBF_frame", "settings_layout", "run_layout", "Peak_analysis_frame", "export_frame"):
            gb = getattr(self.ui, name, None)
            if isinstance(gb, QtWidgets.QGroupBox):
                allow.add(gb)

        _hide_noise_global(self, allow_groupboxes=allow)
        _hide_top_bar_frames(self)

        _rebuild_sidebar_with_forms(self)

        _hide_noise_global(self, allow_groupboxes=allow)

        _replace_show_buttons_with_tabs(self)
        screen = self.screen().availableGeometry()
        self.resize(min(self.width(), int(screen.width() * .96)),
                    min(self.height(), int(screen.height() * .92)))
        apply_layout(self)
        _install_resize_hook(self)

        for combo in self.findChildren(QtWidgets.QComboBox):
            combo.setToolTip(combo.currentText())
            combo.currentTextChanged.connect(combo.setToolTip)
        _hide_noise_global(self, allow_groupboxes=allow)
    except Exception:
        pass


def _rebuild_sidebar_with_forms(self) -> None:
    host = getattr(self.ui, "General_frame", None)
    if host is None:
        return

    _clear_layout_widget(host)

    scroll = QtWidgets.QScrollArea(host)
    scroll.setObjectName("SidebarScroll")
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    host_layout = QtWidgets.QVBoxLayout(host)
    host_layout.setContentsMargins(0, 0, 0, 0)
    host_layout.setSpacing(0)
    host_layout.addWidget(scroll, 1)

    container = QtWidgets.QWidget()
    container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
    vbox = QtWidgets.QVBoxLayout(container)
    vbox.setContentsMargins(12, 12, 12, 12)
    vbox.setSpacing(12)

    groups = [
        getattr(self.ui, "project_frame", None),
        getattr(self.ui, "settings_layout", None),
        getattr(self.ui, "RBF_frame", None),
        getattr(self.ui, "run_layout", None),
        getattr(self.ui, "KK_frame", None),
        getattr(self.ui, "Peak_analysis_frame", None),
        getattr(self.ui, "export_frame", None),
    ]
    groups = [g for g in groups if g is not None]

    for gb in groups:
        gb.setParent(container)
        gb.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        vbox.addWidget(gb)
    vbox.addStretch(1)

    scroll.setWidget(container)

    # Leave the full working height available while no status is being reported.
    status = self.statusBar()
    status.setVisible(bool(status.currentMessage()))
    status.messageChanged.connect(lambda text: status.setVisible(bool(text)))

    # Retain the full scientific labels on hover.
    for label, short in (
        (self.ui.discre_label, "Discretization"),
        (self.ui.der_label, "Derivative order"),
        (self.ui.lambda_choice_label, "λ selection"),
        (self.ui.reg_param_label, "Regularization λ"),
        (self.ui.reg_param_label_2, "Optimal λ"),
        (self.ui.sample_no, "Samples"),
        (self.ui.shape_control_label, "RBF shape"),
    ):
        label.setToolTip(label.text())
        label.setText(short)

    host.setMinimumWidth(400)
    host.setMaximumWidth(600)
    host.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)

    if hasattr(self.ui, "project_frame"):
        _layout_project_group(self)
    if hasattr(self.ui, "settings_layout"):
        _layout_settings_group(self)
    if hasattr(self.ui, "RBF_frame"):
        _layout_rbf_group(self)
    if hasattr(self.ui, "run_layout"):
        _layout_run_group(self)
    if hasattr(self.ui, "KK_frame"):
        _layout_kk_group(self)
    if hasattr(self.ui, "Peak_analysis_frame"):
        _layout_peak_group(self)
    if hasattr(self.ui, "export_frame"):
        _layout_export_group(self)

    class NoWheelFilter(QtCore.QObject):
        def eventFilter(self, obj, event):
            if event.type() == QtCore.QEvent.Wheel:
                event.ignore()
                return True
            return super().eventFilter(obj, event)

    self._no_wheel_filter = NoWheelFilter(self)

    for cb in self.findChildren(QtWidgets.QComboBox):
        cb.installEventFilter(self._no_wheel_filter)


def _layout_settings_group(self) -> None:
    gb = self.ui.settings_layout
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)

    grid.setColumnStretch(0, 2)
    grid.setColumnStretch(1, 3)

    labels = [
        self.ui.import_label,
        self.ui.discre_label,
        self.ui.data_used_label,
        self.ui.induct_label,
        self.ui.der_label,
        self.ui.lambda_choice_label,
        self.ui.reg_param_label,
        self.ui.reg_param_label_2,
        self.ui.sample_no,
    ]

    for lab in labels:
        lab.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        lab.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)

    fields = [
        self.ui.discre_choice,
        self.ui.data_used_choice,
        self.ui.induct_choice,
        self.ui.der_choice,
        self.ui.lambda_choice,
        self.ui.reg_param_entry,
        self.ui.reg_param_entry_2,
        self.ui.sample_no_entry,
    ]
    for w in fields:
        w.setMinimumHeight(30)
        w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    self.ui.import_button.setFixedHeight(30)
    self.ui.import_button.setFixedWidth(120)
    self.ui.import_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    keep = set(labels)
    _hide_unmanaged_children(gb, keep)

    row = 0
    import_row = QtWidgets.QHBoxLayout()
    import_row.addStretch(1)
    import_row.addWidget(self.ui.import_button)
    grid.addWidget(self.ui.import_label, 0, 0)
    grid.addLayout(import_row, 0, 1)
    row += 1

    grid.addWidget(self.ui.discre_label, row, 0)
    grid.addWidget(self.ui.discre_choice, row, 1)
    row += 1

    grid.addWidget(self.ui.data_used_label, row, 0)
    grid.addWidget(self.ui.data_used_choice, row, 1)
    row += 1

    grid.addWidget(self.ui.induct_label, row, 0)
    grid.addWidget(self.ui.induct_choice, row, 1)
    row += 1

    grid.addWidget(self.ui.der_label, row, 0)
    grid.addWidget(self.ui.der_choice, row, 1)
    row += 1

    grid.addWidget(self.ui.lambda_choice_label, row, 0)
    grid.addWidget(self.ui.lambda_choice, row, 1)
    row += 1

    grid.addWidget(self.ui.reg_param_label, row, 0)
    grid.addWidget(self.ui.reg_param_entry, row, 1)
    row += 1

    grid.addWidget(self.ui.reg_param_label_2, row, 0)
    grid.addWidget(self.ui.reg_param_entry_2, row, 1)
    row += 1

    grid.addWidget(self.ui.sample_no, row, 0)
    grid.addWidget(self.ui.sample_no_entry, row, 1)


def _layout_rbf_group(self) -> None:
    gb = self.ui.RBF_frame
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)
    grid.setColumnStretch(0, 2)
    grid.setColumnStretch(1, 3)

    for lab in [self.ui.shape_control_label, self.ui.FWHM_control_label]:
        lab.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)

    for w in [self.ui.shape_control_choice, self.ui.FWHM_entry]:
        w.setMinimumHeight(30)
        w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    keep = {self.ui.shape_control_label, self.ui.FWHM_control_label}
    _hide_unmanaged_children(gb, keep)

    grid.addWidget(self.ui.shape_control_label, 0, 0)
    grid.addWidget(self.ui.shape_control_choice, 0, 1)
    grid.addWidget(self.ui.FWHM_control_label, 1, 0)
    grid.addWidget(self.ui.FWHM_entry, 1, 1)


def _layout_kk_group(self) -> None:
    gb = self.ui.KK_frame
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)

    for lab in [
        self.ui.cutoff_label,
        self.ui.max_elements_label,
        self.ui.fit_type_label,
        self.ui.analyze_kkr_label,
    ]:
        lab.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)

    for w in [self.ui.cutoff_entry, self.ui.max_elements_entry, self.ui.fit_type_choice]:
        w.setMinimumHeight(30)
        w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    self.ui.run_kkr_button.setFixedHeight(30)
    self.ui.run_kkr_button.setFixedWidth(110)
    self.ui.run_kkr_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    keep = {
        self.ui.cutoff_label,
        self.ui.max_elements_label,
        self.ui.fit_type_label,
        self.ui.analyze_kkr_label,
    }
    _hide_unmanaged_children(gb, keep)

    grid.addWidget(self.ui.cutoff_label, 0, 0)
    grid.addWidget(self.ui.cutoff_entry, 0, 1)

    grid.addWidget(self.ui.max_elements_label, 1, 0)
    grid.addWidget(self.ui.max_elements_entry, 1, 1)

    grid.addWidget(self.ui.fit_type_label, 2, 0)
    grid.addWidget(self.ui.fit_type_choice, 2, 1)

    grid.addWidget(self.ui.analyze_kkr_label, 3, 0)

    btn_row = QtWidgets.QHBoxLayout()
    btn_row.addStretch(1)
    btn_row.addWidget(self.ui.run_kkr_button)
    grid.addWidget(self.ui.analyze_kkr_label, 3, 0)
    grid.addLayout(btn_row, 3, 1)


def _layout_run_group(self) -> None:
    gb = self.ui.run_layout
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 0)

    rows = [
        (self.ui.simple_run_label, self.ui.simple_run_button),
        (self.ui.bayes_label, self.ui.bayesian_button),
        (self.ui.HT_label, self.ui.HT_button),
    ]
    keep = {r[0] for r in rows}
    _hide_unmanaged_children(gb, keep)

    for r, (lab, btn) in enumerate(rows):
        btn.setMinimumHeight(30)
        btn.setMinimumWidth(110)
        btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        lab.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        grid.addWidget(lab, r, 0)
        grid.addWidget(btn, r, 1, alignment=QtCore.Qt.AlignRight)

    # Fit buttons row (below Hilbert Transform). Keep alignment with Select buttons.
    if hasattr(self.ui, "fit_one_button") and hasattr(self.ui, "fit_all_button"):
        self.ui.fit_one_button.setMinimumHeight(30)
        self.ui.fit_one_button.setMinimumWidth(110)
        self.ui.fit_one_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

        self.ui.fit_all_button.setMinimumHeight(30)
        self.ui.fit_all_button.setMinimumWidth(110)
        self.ui.fit_all_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

        # row index = len(rows)
        grid.addWidget(self.ui.fit_one_button, len(rows), 0, alignment=QtCore.Qt.AlignLeft)
        grid.addWidget(self.ui.fit_all_button, len(rows), 1, alignment=QtCore.Qt.AlignRight)


def _layout_peak_group(self) -> None:
    gb = self.ui.Peak_analysis_frame
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)

    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)

    for lab in [self.ui.peak_method_label, self.ui.reg_param_2]:
        lab.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        lab.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)

    self.ui.peak_method_choice.setMinimumHeight(30)
    self.ui.peak_method_choice.setMinimumWidth(110)
    self.ui.peak_method_choice.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    self.ui.peak_num_entry.hide()
    self.ui.Peak_decon_run.hide()
    self.ui.peak_count_choice.setMinimumHeight(30)
    self.ui.peak_count_choice.setMinimumWidth(110)
    self.ui.peak_count_choice.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    self.ui.peak_decon_button.setFixedHeight(30)
    self.ui.peak_decon_button.setFixedWidth(110)
    self.ui.peak_decon_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
    self.ui.peak_all_button.setFixedHeight(30)
    self.ui.peak_all_button.setFixedWidth(110)
    self.ui.peak_all_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

    keep = {self.ui.peak_method_label, self.ui.reg_param_2}
    _hide_unmanaged_children(gb, keep)

    grid.addWidget(self.ui.peak_method_label, 0, 0)
    grid.addWidget(self.ui.peak_method_choice, 0, 1)

    grid.addWidget(self.ui.reg_param_2, 1, 0)
    grid.addWidget(self.ui.peak_count_choice, 1, 1)

    btn_row = QtWidgets.QHBoxLayout()
    btn_row.addWidget(self.ui.peak_decon_button)
    btn_row.addStretch(1)
    btn_row.addWidget(self.ui.peak_all_button)

    grid.addLayout(btn_row, 2, 0, 1, 2)


def _layout_two_column_card(gb, rows):
    _set_label_style_clean(gb)
    _clear_layout_widget(gb)

    grid = QtWidgets.QGridLayout(gb)
    grid.setContentsMargins(16, 10, 16, 14)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(8)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 0)

    keep = {lab for lab, _ in rows}
    _hide_unmanaged_children(gb, keep)

    button_w = 110
    button_h = 28
    for row, (label, button) in enumerate(rows):
        label.show()
        button.show()
        label.setStyleSheet('background: transparent;')
        label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        label.setFixedHeight(button_h)
        label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        button.setFixedSize(button_w, button_h)
        button.setMinimumSize(button_w, button_h)
        button.setMaximumSize(button_w, button_h)
        button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

        grid.setRowMinimumHeight(row, button_h)
        grid.addWidget(label, row, 0)
        grid.addWidget(button, row, 1, alignment=QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)


def _layout_project_group(self) -> None:
    gb = self.ui.project_frame
    rows = [
        (self.ui.open_project_label, self.ui.open_project_button),
        (self.ui.save_project_label, self.ui.save_project_button),
        (self.ui.new_window_label, self.ui.new_window_button),
    ]
    for name in ('save_project_as_label', 'save_project_as_button'):
        widget = getattr(self.ui, name, None)
        if widget is not None:
            widget.hide()
    self.ui.save_project_button.setToolTip('Right-click to choose Save Project As...')
    _layout_two_column_card(gb, rows)


def _layout_export_group(self) -> None:
    gb = self.ui.export_frame
    self.ui.export_EIS_label.setText('EIS')
    rows = [
        (self.ui.export_DRT_label, self.ui.export_DRT_button),
        (self.ui.export_EIS_label, self.ui.export_EIS_button),
        (self.ui.export_peak_label, self.ui.export_peak_button),
        (self.ui.export_fig_label, self.ui.export_fig_button),
    ]
    _layout_two_column_card(gb, rows)

def _replace_show_buttons_with_tabs(self) -> None:
    bar = getattr(self.ui, "show_layout", None)
    if bar is None:
        return

    btn_map = [
        ("EIS Data", getattr(self.ui, "show_EIS", None)),
        ("Lin-KK Residual", getattr(self.ui, "show_KK_res", None)),
        ("DRT Residual", getattr(self.ui, "show_re_res", None)),
        ("DRT", getattr(self.ui, "show_DRT", None)),
        ("DRT comparison", getattr(self.ui, "show_DRT_comp", None)),
        ("DRT Map", getattr(self.ui, "show_DRT_map", None)),
        ("Peak Comparison", getattr(self.ui, "show_peak_comp", None)),
        ("Magnitude", getattr(self.ui, "show_mag", None)),
        ("Phase", getattr(self.ui, "show_phase", None)),
        ("Re Part", getattr(self.ui, "show_re", None)),
        ("Im Part", getattr(self.ui, "show_im", None)),
        ("EIS Score", getattr(self.ui, "show_score", None))
    ]

    hide_buttons = [
        getattr(self.ui, "show_EIS", None),
        getattr(self.ui, "show_KK_res", None),
        getattr(self.ui, "show_mag", None),
        getattr(self.ui, "show_phase", None),
        getattr(self.ui, "show_re", None),
        getattr(self.ui, "show_im", None),
        getattr(self.ui, "show_re_res", None),
        getattr(self.ui, "show_im_res", None),
        getattr(self.ui, "show_score", None),
        getattr(self.ui, "show_DRT", None),
        getattr(self.ui, "show_DRT_comp", None),
        getattr(self.ui, "show_DRT_map", None),
        getattr(self.ui, "show_peak_comp", None),
    ]

    for b in hide_buttons:
        if b is not None:
            b.hide()

    _clear_layout_widget(bar)

    lay = QtWidgets.QVBoxLayout(bar)
    lay.setContentsMargins(10, 4, 10, 0)
    lay.setSpacing(4)

    scroll = self._tab_scroll = QtWidgets.QScrollArea(bar)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    scroll.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    tab_host = QtWidgets.QWidget(scroll)
    tab_host.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)

    tab_layout = QtWidgets.QHBoxLayout(tab_host)
    tab_layout.setContentsMargins(0, 0, 0, 0)
    tab_layout.setSpacing(8)

    self._top_tab_buttons = []
    self._top_tab_buttons_by_name = {}

    def _make_tab_button(title, src_button):
        btn = QtWidgets.QPushButton(title, tab_host)
        btn.setCheckable(True)
        btn.setMinimumHeight(36)
        btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        def _clicked():
            for b in getattr(self, "_top_tab_buttons", []):
                b.setChecked(False)
            btn.setChecked(True)
            if src_button is not None:
                src_button.click()

        btn.clicked.connect(_clicked)
        return btn

    for title, src_button in btn_map:
        btn = _make_tab_button(title, src_button)
        self._top_tab_buttons.append(btn)
        self._top_tab_buttons_by_name[title] = btn
        if title == 'Peak Comparison':
            btn.hide()
        tab_layout.addWidget(btn)

    tab_layout.addStretch(1)
    scroll.setWidget(tab_host)

    lay.addWidget(scroll)

    try:
        if self._top_tab_buttons:
            self._top_tab_buttons[0].setChecked(True)
        if btn_map[0][1] is not None:
            btn_map[0][1].click()
    except Exception:
        pass

refactor_ui_layout = _refactor_ui_layout
