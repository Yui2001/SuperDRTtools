# -*- coding: utf-8 -*-
"""Reusable file-list delegate and external file-drop event filter."""

import os

from PyQt5 import QtCore, QtGui, QtWidgets
from .theme import ACCENT, INK, SECONDARY, HOVER, font


class PlotReadout(QtWidgets.QWidget):
    """A mouse-transparent, canvas-local readout in logical pixels."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.dot = QtWidgets.QLabel(canvas)
        self.dot.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.dot.setStyleSheet("background:transparent;border:0;")
        self.dot.setFixedSize(14, 14)
        self.dot.hide()
        self.hide()

    def hideEvent(self, event):
        self.dot.hide()
        super().hideEvent(event)

    def present(self, event, title, rows):
        self.dot.hide()
        canvas = self.parentWidget()
        w, h = canvas.width(), canvas.height()
        # Matplotlib events start at the bottom left in device pixels.
        ratio = canvas.device_pixel_ratio
        x, y = round(event.x / ratio), h - round(event.y / ratio)
        px = max(10, min(13, round(9 + min(w, h) / 200)))
        self.body = QtGui.QFont("Arial")
        self.body.setPixelSize(px)
        fm = QtGui.QFontMetrics(self.body)
        self.pad = pad = max(7, px - 3)
        self.line = line = fm.height() + 2
        self.rows = rows
        self.key_width = max(fm.horizontalAdvance(k) for k, _ in rows) + 7
        columns = self.key_width + max(fm.horizontalAdvance(v) for _, v in rows)
        header = min(fm.horizontalAdvance(title), 12 * px)
        width = min(w - 10, max(columns, header) + 2 * pad)
        height = 10 + line * (len(rows) + 1)
        if width < 40 or height > h - 8:
            self.hide()
            return
        self.title = fm.elidedText(title, QtCore.Qt.ElideMiddle, width - 2 * pad)
        gap = max(16, min(36, w // 14))
        left = x + gap if x < w / 2 else x - gap - width
        left = max(5, min(w - width - 5, left))
        top = y - height // 2
        if left - gap < x < left + width + gap:
            top = y + gap if y < h / 2 else y - gap - height
        self.setGeometry(left, max(4, min(h - height - 4, top)), width, height)
        self.show()
        self.update()

    def show_point(self, x, y, color):
        """Paint a transient marker without modifying exported plot artists."""
        if self.isHidden():
            return
        c = self.parentWidget()
        ratio = c.device_pixel_ratio
        x, y = x / ratio, c.height() - y / ratio
        left, top = round(x) - 7, round(y) - 7
        pix = QtGui.QPixmap(round(14 * ratio), round(14 * ratio))
        pix.setDevicePixelRatio(ratio)
        pix.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pix)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        scale = c.figure.dpi / (72 * ratio)
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 1.3 * scale))
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(QtCore.QPointF(x - left, y - top), 3.25 * scale, 3.25 * scale)
        p.end()
        self.dot.setPixmap(pix)
        self.dot.move(left, top)
        self.dot.show()
        self.raise_()
        if self.x() > x and self.x() + self.width() + 22 < c.width() - 4:
            self.move(self.x() + 22, self.y())
        elif self.x() + self.width() < x and self.x() > 26:
            self.move(self.x() - 22, self.y())

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.setPen(QtGui.QColor("#CCD3DE"))
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        p.setFont(self.body)
        align = QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft
        muted = QtGui.QColor("#53657A")
        p.setPen(muted)
        width = self.width() - 2 * self.pad
        p.drawText(self.pad, 4, width, self.line, align, self.title)
        y = 6 + self.line
        for label, value in self.rows:
            p.setPen(muted)
            p.drawText(self.pad, y, self.key_width, self.line, align, label)
            p.setPen(QtGui.QColor("#202936"))
            room = width - self.key_width
            value = p.fontMetrics().elidedText(value, QtCore.Qt.ElideMiddle, room)
            p.drawText(self.pad + self.key_width, y, room, self.line, align, value)
            y += self.line


class FileListDelegate(QtWidgets.QStyledItemDelegate):
    STATUS_ROLE = QtCore.Qt.UserRole + 1

    def sizeHint(self, opt, idx):
        return QtCore.QSize(100, 32)

    def paint(self, p, opt, idx):
        px = self.parent().property("rowFontSize") or 12
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        sel = bool(opt.state & QtWidgets.QStyle.State_Selected)
        rect = opt.rect.adjusted(0, 1, 0, -1)
        if sel or opt.state & QtWidgets.QStyle.State_MouseOver:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(ACCENT if sel else HOVER))
            p.drawRoundedRect(rect, 7, 7)
        name = idx.data()
        status = idx.data(self.STATUS_ROLE) or ""
        cy = rect.center().y()
        p.setPen(
            QtGui.QPen(
                QtGui.QColor("white" if sel else "#0066CC"),
                1.2,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.translate(11, cy - 7)
        p.drawPolygon(
            QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in [(0, 0), (7, 0), (11, 4), (11, 14), (0, 14)]])
        )
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(7, 0), QtCore.QPointF(7, 4), QtCore.QPointF(11, 4)]))
        p.drawLine(3, 8, 8, 8)
        p.drawLine(3, 11, 7, 11)
        p.translate(-11, 7 - cy)
        p.setPen(QtGui.QColor("white" if sel else INK))
        p.setFont(font(px, 63 if sel else 50))
        room = rect.width() - 46 - QtGui.QFontMetrics(font(px - 1)).horizontalAdvance(status)
        p.drawText(
            rect.adjusted(30, 0, 0, 0),
            QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
            p.fontMetrics().elidedText(name, QtCore.Qt.ElideMiddle, max(0, room)),
        )
        p.setPen(QtGui.QColor("white" if sel else SECONDARY))
        p.setFont(font(max(px - 1, 11)))
        p.drawText(rect.adjusted(0, 0, -10, 0), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, status)
        p.restore()


class ExternalFileDropFilter(QtCore.QObject):
    """Accept dropped EIS/project files without breaking list reordering."""

    def __init__(self, gui_window):
        super().__init__(gui_window)
        self._gui = gui_window

    @staticmethod
    def _extract_paths(event):
        try:
            md = event.mimeData()
            if md is None or not md.hasUrls():
                return []
            paths = []
            for u in md.urls():
                try:
                    if u.isLocalFile():
                        p = u.toLocalFile()
                        if p and os.path.isfile(p):
                            paths.append(p)
                except Exception:
                    continue
            return paths
        except Exception:
            return []

    def eventFilter(self, obj, event):
        et = event.type()
        if et in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove):
            paths = self._extract_paths(event)
            if paths:
                event.acceptProposedAction()
                return True
        elif et == QtCore.QEvent.Drop:
            paths = self._extract_paths(event)
            if paths:
                try:
                    self._gui.import_files_from_paths(paths)
                except Exception:
                    pass
                event.acceptProposedAction()
                return True
        return super().eventFilter(obj, event)
