"""Logical-pixel sizing, light surfaces and tab navigation for the workspace."""

import sys

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from .theme import INK, ACCENT, font


def apply_layout(w):
    u = w.ui
    x = w.width()
    s = u.General_frame.findChild(QtWidgets.QScrollArea, "SidebarScroll")
    side = s.widget()
    sp = u.General_frame.parentWidget()
    # Keep the control columns readable and let the plot take the remaining space.
    small = x < 1150
    big = x > 1440
    inset = 18 if small else (24 if big else 21)
    left, right, px, h = 307, 150, 12, 22
    if x < 1024:
        left, right, inset, px = 278, 132, 15, 11
    first = not hasattr(w, "_layout_metrics")
    metrics = (left, right, inset, px, big)
    if not first and w._layout_metrics == metrics:
        if w._layout_width != x:
            w._layout_width = x
            sp.setSizes([left, max(180, x - left - right - 48), right])
        return
    w._layout_width = x
    w._layout_metrics = metrics
    qss = f"""
 QWidget#sidebarContent QWidget {{font-size:{px}px;}}
 QWidget#sidebarContent QComboBox {{padding-left:{10 if px==12 else 5}px;}}
 QWidget#sidebarContent QComboBox::drop-down {{width:{19 if px==12 else 14}px;}}
 QWidget#sidebarContent QGroupBox, QGroupBox#files_layout {{
    font-size:12px; font-weight:600; color:#434650; background:transparent;
    border:1px solid transparent; border-radius:13px; margin-top:19px; padding:0;
 }}
 QWidget#sidebarContent QGroupBox::title, QGroupBox#files_layout::title {{
    subcontrol-origin:margin;subcontrol-position:top left;left:{inset-2}px;
    top:0px; padding:0; color:#434650;font-weight:600; font-size:12px;
 }}
 QGroupBox#files_layout::title {{left:16px;}}
 """
    u.General_frame.setStyleSheet("")
    u.Files_frame.setStyleSheet("")
    u.frame.setStyleSheet("")
    for fr in (u.frame, u.Files_frame, u.General_frame, u.show_layout):
        fr.setFrameShape(QtWidgets.QFrame.NoFrame)
    side.setObjectName("sidebarContent")
    w.setStyleSheet(qss)
    u.centralwidget.layout().setContentsMargins(12, 12, 12, 12)
    sp.setHandleWidth(12)
    u.General_frame.setMinimumWidth(left)
    u.Files_frame.setMinimumWidth(right)
    sp.setSizes([left, max(180, x - left - right - 48), right])
    s.setStyleSheet("QScrollArea{background:transparent;border:0;}")
    s.viewport().setAutoFillBackground(False)
    side.setStyleSheet("QWidget#sidebarContent {background:transparent;}")
    side.layout().setContentsMargins(0, 0, 0, 10)
    side.layout().setSpacing(8)
    for g in side.findChildren(QtWidgets.QGroupBox):
        grid = g.layout()
        if not isinstance(grid, QtWidgets.QGridLayout):
            continue
        grid.setContentsMargins(inset - 1, 10, inset - 1, 10)
        grid.setHorizontalSpacing(16)
        if g in (u.settings_layout, u.RBF_frame, u.KK_frame):
            grid.setColumnMinimumWidth(0, 88)
        grid.setVerticalSpacing(5)
        if g in (u.settings_layout, u.RBF_frame, u.KK_frame):
            grid.setColumnStretch(0, 0)
            grid.setColumnStretch(1, 1)
        if g in (u.project_frame, u.export_frame):
            for i in range(grid.rowCount()):
                grid.setRowMinimumHeight(i, h)
    for lab in side.findChildren(QtWidgets.QLabel):
        lab.setStyleSheet("font-weight:400; background:transparent;")
        if lab.maximumHeight() == lab.minimumHeight():
            lab.setFixedHeight(h)
        if lab.minimumWidth() > 110:
            lab.setMinimumWidth(0)
    for el in side.findChildren((QtWidgets.QPushButton, QtWidgets.QComboBox, QtWidgets.QLineEdit)):
        if isinstance(el, QtWidgets.QPushButton):
            if el.minimumWidth() >= 88:
                el.setFixedWidth(98 if el != u.import_button else 110)
        el.setFixedHeight(h)
    u.files_layout.layout().setContentsMargins(7, 9, 7, 9)
    u.files_list.setStyleSheet(
        "QListWidget {background:transparent;border:none;outline:none;padding:0;} QListWidget::item {padding:0;min-height:0;}"
    )
    u.files_list.setProperty("rowFontSize", px)
    u.frame.layout().setSpacing(12)
    u.frame.layout().setContentsMargins(0, 0, 0, 0)
    u.show_layout.setFixedHeight(32)
    u.show_layout.setStyleSheet("QFrame#show_layout{background:transparent;border:none;border-radius:17px;}")
    u.show_layout.layout().setContentsMargins(3, 3, 3, 3)
    u.show_layout.layout().setSpacing(0)
    tabs = w._tab_scroll
    tabs.setFixedHeight(26)
    tabs.setStyleSheet("QScrollArea {border:0;background:transparent;}")
    tabs.viewport().setStyleSheet("background:transparent;")
    tabs.widget().layout().setSpacing(1)
    tabs.widget().setStyleSheet("background:transparent;")
    tabs.widget().layout().setContentsMargins(0, 0, 0, 0)
    for btn in w._top_tab_buttons:
        btn.setStyleSheet(
            f"""QPushButton{{font-size:{12 if not big else 13}px;padding:0 3px;background:transparent;border:0;border-radius:12px;color:{INK};min-height:0;}}
  QPushButton:hover,QPushButton:pressed{{background:transparent;}}
  QPushButton:checked{{background:transparent;color:{INK};font-weight:600;}}
  QPushButton[keyboardFocus="true"]:focus{{border:1px solid {ACCENT};}}"""
        )
        btn.setFixedHeight(25)
    u.plot_panel.setFrameShape(QtWidgets.QFrame.NoFrame)
    u.plot_panel.setStyleSheet("QGraphicsView{background:white;border-radius:12px;border:1px solid #ECECF0;}")
    u.plot_panel.setBackgroundBrush(QtGui.QBrush(QtCore.Qt.NoBrush))
    u.plot_panel.viewport().setAutoFillBackground(False)
    u.plot_panel.setViewportMargins(3, 3, 3, 3)
    if first:
        w._navigation = Navigation(w)
        w._backdrop = Backdrop(w, side, s)
    w._navigation.refresh.start(0)


def _toolbar_material(u):
    # Restrict the refraction calculation to the strip behind the tabs.
    root = u.centralwidget
    d = root.devicePixelRatioF()
    Wd, Ht = root.width(), root.height()
    ww, hh = round(Wd * d), min(round(Ht * d), round((u.show_layout.height() + 40) * d))

    def surface(X, Y):
        # Neutral frosted metal, a restrained change of luminance under the toolbar.
        base = np.array([249, 249, 251], dtype="f")
        X, Y = X / Wd, Y / Ht
        center = np.exp(-(((X - 0.58) / 0.36) ** 8))
        sweep = 0.5 + 0.5 * np.cos(22 * X + Y * 9)
        light = np.exp(-Y * Y / 0.016) * center * (0.5 + 0.5 * sweep)
        shift = np.array([-7, -7, -6], dtype="f")
        return base + light[..., None] * shift

    Y, X = np.ogrid[0:hh, 0:ww]
    X = (X.astype("f") + 0.5) / d
    Y = (Y.astype("f") + 0.5) / d
    pixels = surface(X, Y)

    def layer(el, r):
        pos = el.mapTo(root, QtCore.QPoint(0, 0))
        x0, y0 = pos.x(), pos.y()
        wid, ht = el.width(), el.height()
        pad = 14
        if y0 >= Ht or y0 + ht <= 0:
            return
        xs = slice(max(0, round((x0 - pad) * d)), min(ww, round((x0 + wid + pad) * d)))
        ys = slice(max(0, round((y0 - pad) * d)), min(hh, round((y0 + ht + pad) * d)))
        xx, yy = X[:, xs], Y[ys, :]
        region = pixels[ys, xs]
        dx = xx - x0 - wid / 2
        dy = yy - y0 - ht / 2

        def sdf(x, y):
            a = np.abs(x) - wid / 2 + r
            b = np.abs(y) - ht / 2 + r
            return np.hypot(np.maximum(0, a), np.maximum(0, b)) + np.minimum(0, np.maximum(a, b)) - r

        dist = sdf(dx, dy)
        clip = lambda a: np.clip(a, 0, 1)

        def tint(color, amount):
            region[:] += (color - region) * clip(amount)[..., None]

        shadow = sdf(dx, dy - 1)
        tint(np.array([39, 65, 111]), 0.032 * np.exp(-np.maximum(shadow, 0) / 2.8))
        mask = clip(0.5 - dist * d)
        nx = (sdf(dx + 0.2, dy) - dist) * 5
        ny = (sdf(dx, dy + 0.2) - dist) * 5
        bevel = np.exp(np.minimum(dist, 0) / 3.6)
        refract = bevel * 20
        glass = surface(xx - nx * refract, yy - ny * refract)
        glass += np.array([-6, -6, -6])
        glass = glass * (1 - 0.07) + np.array([255, 255, 255]) * 0.07
        tint(glass, mask)
        highlight = clip(0.42 - 0.28 * nx - 0.33 * ny)
        tint(255, mask * 0.10 * clip(0.5 - dy / ht))
        tint(255, mask * bevel * 0.45 * highlight)
        rim = clip(0.5 + (dist + 1) * d) * mask
        tint(255, rim * (0.5 + 0.5 * highlight))
        tint(np.array([69, 100, 168]), mask * bevel * (1 - highlight) * 0.035)

    layer(u.show_layout, 15)
    data = np.ascontiguousarray(np.clip(pixels, 0, 255).astype("uint8"))
    img = QtGui.QImage(data.data, ww, hh, 3 * ww, QtGui.QImage.Format_RGB888).copy()
    img.setDevicePixelRatio(d)
    return QtGui.QPixmap.fromImage(img)


class Backdrop(QtWidgets.QWidget):
    """Keep the light material behind the actual controls as panels resize or scroll."""

    def __init__(self, w, side, area):
        super().__init__(w.ui.centralwidget)
        self.ui = w.ui
        self.area = area
        self.groups = side.findChildren(QtWidgets.QGroupBox)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setGeometry(self.parentWidget().rect())
        self.lower()
        self.key = None
        self.texture = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        for obj in [
            self.parentWidget(),
            side,
            area.viewport(),
            *self.groups,
            self.ui.files_layout,
            self.ui.plot_panel,
            self.ui.show_layout,
        ]:
            obj.installEventFilter(self)
        area.verticalScrollBar().valueChanged.connect(self.update_side)
        self.show()
        self.timer.start(0)

    def update_side(self, *_):
        self.update(self.box(self.area).adjusted(-14, 0, 14, 0))

    def box(self, widget):
        return QtCore.QRect(widget.mapTo(self.parentWidget(), QtCore.QPoint()), widget.size())

    def eventFilter(self, obj, ev):
        if ev.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show, QtCore.QEvent.Hide):
            if obj is self.parentWidget():
                self.setGeometry(obj.rect())
            if obj is self.parentWidget() or obj is self.ui.show_layout:
                self.timer.start(55)
            self.update()
        return False

    def refresh(self):
        if self.width() < 1 or self.height() < 1:
            return
        bar = self.box(self.ui.show_layout)
        key = self.size(), bar, self.devicePixelRatioF()
        if key == self.key:
            return
        self.key = key
        self.texture = _toolbar_material(self.ui)
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        bar = self.box(self.ui.show_layout)
        if self.key == (self.size(), bar, self.devicePixelRatioF()):
            p.drawPixmap(0, 0, self.texture)
        else:
            if not self.timer.isActive():
                self.timer.start(55)
            p.setPen(QtGui.QColor("white"))
            p.setBrush(QtGui.QColor("#EDEEF1"))
            p.drawRoundedRect(bar, 15, 15)
        p.setPen(QtCore.Qt.NoPen)

        def panel(widget, paper=False):
            if not widget.isVisible():
                return
            r = QtCore.QRectF(self.box(widget))
            if not paper:
                r.adjust(0, 19, 0, 0)
            if not r.adjusted(-12, -12, 12, 12).intersects(QtCore.QRectF(event.rect())):
                return
            radius = 12 if paper else 11
            for pad, alpha in [(7, 1), (4, 1), (3, 1), (2, 2), (1, 2), (0, 2)]:
                p.setBrush(QtGui.QColor(39, 65, 111, alpha))
                p.drawRoundedRect(
                    r.translated(0, 1).adjusted(-pad, -pad, pad, pad), radius + pad, radius + pad
                )
            if not paper:
                p.setBrush(QtGui.QColor("white"))
                p.drawRoundedRect(r, radius, radius)

        panel(self.ui.files_layout)
        panel(self.ui.plot_panel, True)
        p.setClipRect(self.box(self.area.viewport()).adjusted(-12, 0, 12, 0))
        for g in self.groups:
            panel(g)
        p.end()


class GlassTrack(QtWidgets.QWidget):
    """Paint a light, non-interactive glass surface underneath the real buttons."""

    def __init__(self, w):
        super().__init__(w.ui.show_layout)
        self.host = w
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.lens = QtCore.QRectF()
        self.hover = None
        self.light_x = None
        self.reduce_motion = False
        if sys.platform == "win32":
            import ctypes

            enabled = ctypes.c_int(1)
            if ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0):
                self.reduce_motion = not enabled.value
        self.anim = QtCore.QVariantAnimation(self)
        self.anim.setDuration(210)
        self.anim.setEasingCurve(QtCore.QEasingCurve.InOutCubic)
        self.anim.valueChanged.connect(self.move_lens)
        self.anim.finished.connect(self.align)
        w._tab_scroll.widget().installEventFilter(self)
        self.setGeometry(self.parentWidget().rect())
        self.lower()
        self.show()
        self.parentWidget().installEventFilter(self)
        for button in w._top_tab_buttons:
            button.setMouseTracking(True)
            button.installEventFilter(self)
        w._tab_scroll.horizontalScrollBar().valueChanged.connect(self.align)

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QtCore.QEvent.Resize:
            self.setGeometry(obj.rect())
            self.align()
        elif event.type() in (QtCore.QEvent.Move, QtCore.QEvent.Resize) and (
            obj is self.host._tab_scroll.widget()
            or (isinstance(obj, QtWidgets.QPushButton) and obj.isChecked())
        ):
            # Qt can move the scroll contents again after the tab widths have settled.
            QtCore.QTimer.singleShot(0, self.align_if_idle)
        elif event.type() == QtCore.QEvent.Enter and isinstance(obj, QtWidgets.QPushButton):
            self.hover = obj
            self.update()
        elif event.type() == QtCore.QEvent.MouseMove and obj is self.hover and not self.reduce_motion:
            self.light_x = obj.mapTo(self.parentWidget(), event.pos()).x()
            self.update()
        elif event.type() == QtCore.QEvent.Leave and obj is self.hover:
            self.hover = None
            self.light_x = None
            self.update()
        return False

    def button_rect(self, b):
        return QtCore.QRectF(QtCore.QRect(b.mapTo(self.parentWidget(), QtCore.QPoint()), b.size()))

    def align_if_idle(self):
        if self.anim.state() == QtCore.QAbstractAnimation.Stopped:
            self.align()

    def align(self, *_):
        self.select(False)

    def select(self, animate):
        button = next((b for b in self.host._top_tab_buttons if b.isChecked() and not b.isHidden()), None)
        self.anim.stop()
        if button is None:
            self.move_lens(QtCore.QRectF())
            return
        target = self.button_rect(button)
        if (
            not animate
            or self.lens.isEmpty()
            or not self.isVisible()
            or self.reduce_motion
            or self.lens == target
        ):
            self.move_lens(target)
            return
        self.anim.setStartValue(self.lens)
        self.anim.setEndValue(target)
        self.anim.start()

    def move_lens(self, r):
        self.lens = r
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

        def gradient(start, end, stops):
            g = QtGui.QLinearGradient(start, end)
            for t, color in stops:
                g.setColorAt(t, QtGui.QColor(color))
            return g

        # Frosted rail with a translucent white lip and a soft, cool lower edge.
        body = gradient(
            rect.topLeft(),
            rect.bottomLeft(),
            [
                (0, "#BFFFFFFF"),
                (0.14, "#DDF2F4F8"),
                (0.76, "#EAE8EBF1"),
                (0.94, "#E2E4E8EF"),
                (1, "#E6F6F7FB"),
            ],
        )
        edge = gradient(
            rect.topLeft(), rect.bottomLeft(), [(0, "#FFFFFFFF"), (0.54, "#DEFFFFFF"), (1, "#78BFC8D6")]
        )
        p.setPen(QtGui.QPen(QtGui.QBrush(edge), 1))
        p.setBrush(body)
        p.drawRoundedRect(rect, 15, 15)
        clip = QtGui.QPainterPath()
        clip.addRoundedRect(rect, 15, 15)
        p.setClipPath(clip)
        p.setPen(QtCore.Qt.NoPen)
        if self.hover is not None and not self.hover.isChecked() and self.hover.isVisible():
            p.setBrush(QtGui.QColor(255, 255, 255, 110))
            p.drawRoundedRect(self.button_rect(self.hover), 13, 13)
        if not self.lens.isEmpty():
            r = QtCore.QRectF(self.lens)
            # Only the glass stretches while moving. The label and hit area stay fixed.
            if self.anim.state() == QtCore.QAbstractAnimation.Running:
                t = self.anim.currentTime() / self.anim.duration()
                bend = 4 * t * (1 - t)
                r.adjust(-4 * bend, 0.7 * bend, 4 * bend, -0.7 * bend)
            x = r.center().x()
            light = self.light_x if self.light_x is not None else x
            glow = QtGui.QRadialGradient(QtCore.QPointF(light, 4), 92)
            glow.setColorAt(0, QtGui.QColor(255, 255, 255, 160))
            glow.setColorAt(1, QtGui.QColor(255, 255, 255, 0))
            p.fillRect(rect, glow)
            for spread, alpha in ((2, 5), (1, 10), (0, 14)):
                p.setBrush(QtGui.QColor(32, 47, 72, alpha))
                p.drawRoundedRect(
                    r.translated(0, 1.2).adjusted(-spread, -spread, spread, spread), 12 + spread, 12 + spread
                )
            p.setBrush(
                gradient(
                    r.topLeft(),
                    r.bottomLeft(),
                    [
                        (0, "#FFFFFF"),
                        (0.23, "#EEFFFFFF"),
                        (0.75, "#DFF7FAFF"),
                        (0.94, "#E3EDF2FA"),
                        (1, "#FFFFFF"),
                    ],
                )
            )
            p.drawRoundedRect(r, 12, 12)
            lens = QtGui.QPainterPath()
            lens.addRoundedRect(r, 12, 12)
            p.setClipPath(lens, QtCore.Qt.IntersectClip)
            # Bend the reflected light towards the pointer without moving the text.
            offset = max(-0.16, min(0.16, (light - x) / r.width())) if r.width() else 0
            shine = gradient(
                r.topLeft(),
                r.bottomRight(),
                [
                    (0, "#77B8CBE1"),
                    (0.22 + offset, "#D9FFFFFF"),
                    (0.51 + offset, "#12FFFFFF"),
                    (0.81 + offset, "#BFFFFFFF"),
                    (1, "#78B3C7DE"),
                ],
            )
            p.fillRect(r, shine)
            rim = gradient(
                r.topLeft(),
                r.bottomLeft(),
                [(0, "#FFFFFFFF"), (0.46, "#B0FFFFFF"), (0.85, "#56CBD6E4"), (1, "#EAFFFFFF")],
            )
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QBrush(rim), 1))
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 11.5, 11.5)
        p.end()


class Navigation(QtCore.QObject):
    def __init__(self, w):
        super().__init__(w)
        self.w = w
        self.switching = False
        self.track = GlassTrack(w)
        self.refresh = QtCore.QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.timeout.connect(self.arrange)
        self.wheel_amount = 0
        self.wheel_clock = QtCore.QElapsedTimer()
        tabs = w._tab_scroll
        for obj in [w.ui.show_layout, tabs.viewport(), tabs, tabs.widget(), *w._top_tab_buttons]:
            obj.installEventFilter(self)
        for b in w._top_tab_buttons:
            b.clicked.connect(self._clicked)

    def _clicked(self):
        # Lay out the new bold label first. Wheel input should settle immediately.
        self.arrange(animate=not self.switching)

    def select_plot(self, option):
        """Programmatic plot changes also update the tabs, without triggering extra plots."""
        names = {
            "EIS_data": "EIS Data",
            "KK_residual": "Lin-KK Residual",
            "DRT_residual": "DRT Residual",
            "DRT_data": "DRT",
            "DRT_comparison": "DRT comparison",
            "DRT_map": "DRT Map",
            "Peak_comparison": "Peak Comparison",
            "Re_data": "Re Part",
            "Im_data": "Im Part",
            "Score": "EIS Score",
        }
        current = self.w._top_tab_buttons_by_name.get(names.get(option, option))
        if current is not None and not current.isChecked() and not current.isHidden():
            for b in self.w._top_tab_buttons:
                b.setChecked(b is current)
            self.arrange()

    def wheel(self, event):
        event.accept()
        if self.switching:
            return
        phase = event.phase()
        if phase in (QtCore.Qt.ScrollEnd, QtCore.Qt.ScrollMomentum):
            self.wheel_amount = 0
            return
        # 120 units per wheel notch or 40 logical pixels per trackpad step.
        pixels = event.pixelDelta()
        delta = event.angleDelta() if pixels.isNull() else pixels
        amount = (delta.y() or delta.x()) * (1 if pixels.isNull() else 3)
        if (
            phase == QtCore.Qt.ScrollBegin
            or not self.wheel_clock.isValid()
            or self.wheel_clock.elapsed() > 350
            or self.wheel_amount * amount < 0
        ):
            self.wheel_amount = 0
        self.wheel_clock.start()
        self.wheel_amount += amount
        if abs(self.wheel_amount) < 120:
            return
        step = 1 if self.wheel_amount < 0 else -1
        self.wheel_amount = 0
        buttons = self.w._top_tab_buttons
        current = next((i for i, b in enumerate(buttons) if b.isChecked()), None)
        if current is None:
            return
        index = current + step
        while 0 <= index < len(buttons):
            b = buttons[index]
            if b.isVisible() and b.isEnabled():
                self.switching = True
                try:
                    b.click()
                finally:
                    self.switching = False
                return
            index += step

    def reveal(self):
        for b in self.w._top_tab_buttons:
            if b.isChecked() and not b.isHidden():
                self.w._tab_scroll.ensureWidgetVisible(b, 0, 0)
                break

    def arrange(self, animate=False):
        tabs = self.w._tab_scroll
        buttons = [b for b in self.w._top_tab_buttons if not b.isHidden()]
        available = tabs.viewport().width()
        if not buttons or available < 30:
            return
        size = 13 if self.w.width() > 1440 else 12
        widths = []
        for b in buttons:
            selected = b.isChecked()
            fm = QtGui.QFontMetrics(font(size, 63 if selected else 50))
            widths.append(fm.horizontalAdvance(b.text()) + (24 if selected else 18))
        n = len(buttons)
        while n > 1 and available - (n - 1) <= sum(widths[:n]) - 10 * n:
            n -= 1
        extra = available - (n - 1) - sum(widths[:n])
        for i, (b, width) in enumerate(zip(buttons, widths)):
            b.setFixedWidth(width + ((extra + i) // n if i < n else 0))
        tabs.widget().layout().activate()
        self.reveal()
        self.track.select(animate)
        QtCore.QTimer.singleShot(0, self.reveal)

    def eventFilter(self, obj, evt):
        if evt.type() == QtCore.QEvent.Wheel:
            self.wheel(evt)
            return True
        if (evt.type() == QtCore.QEvent.Resize and obj is self.w._tab_scroll.viewport()) or (
            evt.type() in (QtCore.QEvent.Show, QtCore.QEvent.Hide) and obj in self.w._top_tab_buttons
        ):
            self.refresh.start(0)
        if evt.type() == QtCore.QEvent.FocusIn and obj in self.w._top_tab_buttons:
            self.w._tab_scroll.ensureWidgetVisible(obj, 0, 0)
        return False
