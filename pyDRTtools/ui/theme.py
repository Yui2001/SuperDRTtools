"""Shared light appearance for the main window, menus and dialogs."""

from PyQt5 import QtCore, QtGui, QtWidgets

INK = "#1C1C20"
SECONDARY = "#5D616E"
ACCENT = "#086BD8"
HOVER = "#EAEFF7"
EDGE = "#DDDFE4"
FIELD = "#F5F6F8"
BASE = "#F9F9FB"


def font(size, weight=QtGui.QFont.Normal):
    result = QtGui.QFont("Segoe UI")
    result.setPixelSize(size)
    result.setWeight(weight)
    return result


class LightStyle(QtWidgets.QProxyStyle):
    def drawPrimitive(self, element, option, painter, widget=None):
        if (
            element not in (QtWidgets.QStyle.PE_IndicatorCheckBox, QtWidgets.QStyle.PE_IndicatorRadioButton)
            or not option.state & QtWidgets.QStyle.State_On
        ):
            super().drawPrimitive(element, option, painter, widget)
            return
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(option.rect)
        color = ACCENT if option.state & QtWidgets.QStyle.State_Enabled else "#9299A5"
        if option.state & QtWidgets.QStyle.State_MouseOver and option.state & QtWidgets.QStyle.State_Enabled:
            color = "#075FC1"
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(color))
        if element == QtWidgets.QStyle.PE_IndicatorRadioButton:
            painter.drawEllipse(rect)
            painter.setBrush(QtCore.Qt.white)
            painter.drawEllipse(rect.center(), 3, 3)
        else:
            painter.drawRoundedRect(rect, 3, 3)
            painter.translate(rect.center())
            painter.setPen(
                QtGui.QPen(QtCore.Qt.white, 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            )
            painter.drawPolyline(
                QtGui.QPolygonF([QtCore.QPointF(-3, 0), QtCore.QPointF(-1, 2.5), QtCore.QPointF(3.5, -2.7)])
            )
        painter.restore()


class Chevron(QtWidgets.QWidget):
    """Scale the arrow with the display, including when a window moves between screens."""

    def __init__(self, combo):
        super().__init__(combo)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.spin = isinstance(combo, QtWidgets.QDoubleSpinBox)
        self.setFixedSize(12, 24 if self.spin else 12)
        combo.installEventFilter(self)
        self.reposition()
        self.show()

    def reposition(self):
        combo = self.parentWidget()
        self.move(combo.width() - 16, (combo.height() - self.height()) // 2)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize:
            self.reposition()
        return False

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(
            QtGui.QPen(
                QtGui.QColor(SECONDARY), 1.4, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin
            )
        )
        if self.spin:
            p.drawPolyline(
                QtGui.QPolygonF([QtCore.QPointF(3, 8), QtCore.QPointF(6, 5), QtCore.QPointF(9, 8)])
            )
            p.translate(0, 11)
        p.drawPolyline(
            QtGui.QPolygonF([QtCore.QPointF(2.6, 4.6), QtCore.QPointF(6, 8), QtCore.QPointF(9.4, 4.6)])
        )
        p.end()


class ChoiceDelegate(QtWidgets.QStyledItemDelegate):
    """Only one layer draws the highlight. The check marks the committed value."""

    def __init__(self, combo):
        super().__init__(combo)
        self.combo = combo

    def update_width(self):
        fm = self.combo.fontMetrics()
        width = max(
            (fm.horizontalAdvance(self.combo.itemText(i)) for i in range(self.combo.count())), default=0
        )
        # Space for the check, row insets, outer frame and an optional scroll bar.
        self.combo.view().setMinimumWidth(width + 54)

    def sizeHint(self, option, index):
        fm = self.combo.fontMetrics()
        return QtCore.QSize(fm.horizontalAdvance(str(index.data() or "")) + 36, max(26, fm.height() + 10))

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        enabled = bool(option.state & QtWidgets.QStyle.State_Enabled)
        selected = enabled and bool(option.state & QtWidgets.QStyle.State_Selected)
        rect = option.rect.adjusted(1, 1, -1, -1)
        if selected:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(ACCENT))
            painter.drawRoundedRect(rect, 6, 6)
        painter.setFont(self.combo.font())
        color = QtGui.QColor("white" if selected else INK if enabled else SECONDARY)
        painter.setPen(color)
        text = rect.adjusted(10, 0, -23, 0)
        label = painter.fontMetrics().elidedText(str(index.data() or ""), QtCore.Qt.ElideRight, text.width())
        painter.drawText(text, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)
        if index.row() == self.combo.currentIndex():
            painter.translate(rect.right() - 12, rect.center().y())
            painter.setPen(
                QtGui.QPen(color, 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            )
            painter.drawPolyline(
                QtGui.QPolygonF([QtCore.QPointF(-4, 0), QtCore.QPointF(-1, 3), QtCore.QPointF(4, -3)])
            )
        painter.restore()


POPUP_RADIUS = 9


def _prepare_popup(popup):
    # Windows can composite the transparent corners of an unframed Qt popup as black.
    # Clip the native window itself instead of relying on per-pixel transparency.
    popup.setWindowFlag(QtCore.Qt.FramelessWindowHint, True)
    popup.setWindowFlag(QtCore.Qt.NoDropShadowWindowHint, True)
    popup.setAutoFillBackground(True)
    palette = popup.palette()
    palette.setColor(QtGui.QPalette.Window, QtCore.Qt.white)
    popup.setPalette(palette)
    popup.setProperty("roundedPopup", True)


def _clip_popup(popup):
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(popup.rect()), POPUP_RADIUS, POPUP_RADIUS)
    popup.setMask(QtGui.QRegion(path.toFillPolygon().toPolygon()))


def configure_choices(combo):
    if isinstance(combo.itemDelegate(), ChoiceDelegate):
        return
    view = QtWidgets.QListView()
    view.setUniformItemSizes(True)
    view.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    view.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    combo.setView(view)
    delegate = ChoiceDelegate(combo)
    combo.setItemDelegate(delegate)
    view.setObjectName("choiceList")
    view.setMouseTracking(True)
    view.setFrameShape(QtWidgets.QFrame.NoFrame)
    view.viewport().setAutoFillBackground(False)
    popup = view.window()
    if popup.windowType() == QtCore.Qt.Popup:
        _prepare_popup(popup)
        popup.setFrameShape(QtWidgets.QFrame.NoFrame)
        popup.setObjectName("choicePopup")
        popup.setStyleSheet("QFrame#choicePopup { border:0; background:white; }")
        view.show()
    combo._chevron = Chevron(combo)
    delegate.update_width()
    combo.model().rowsInserted.connect(delegate.update_width)
    combo.model().dataChanged.connect(delegate.update_width)


class InteractionStyle(QtCore.QObject):
    def eventFilter(self, obj, event):
        kind = event.type()
        if (
            kind in (QtCore.QEvent.Show, QtCore.QEvent.Resize)
            and isinstance(obj, QtWidgets.QWidget)
            and obj.isWindow()
            and obj.property("roundedPopup")
        ):
            _clip_popup(obj)
        if (
            kind == QtCore.QEvent.Show
            and isinstance(obj, QtWidgets.QDialog)
            and not isinstance(obj, (QtWidgets.QFileDialog, QtWidgets.QColorDialog, QtWidgets.QMessageBox))
        ):
            hint = obj.sizeHint()
            obj.resize(obj.size().expandedTo(hint).expandedTo(obj.minimumSizeHint()))
        elif kind == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QComboBox):
            if not isinstance(obj.window(), (QtWidgets.QFileDialog, QtWidgets.QColorDialog)):
                configure_choices(obj)
        elif (
            kind == QtCore.QEvent.Show
            and isinstance(obj, QtWidgets.QDoubleSpinBox)
            and not hasattr(obj, "_chevron")
        ):
            obj._chevron = Chevron(obj)
        elif (
            kind == QtCore.QEvent.FontChange
            and isinstance(obj, QtWidgets.QComboBox)
            and hasattr(obj, "_chevron")
        ):
            delegate = obj.itemDelegate()
            if isinstance(delegate, ChoiceDelegate):
                delegate.update_width()
        elif kind == QtCore.QEvent.Polish:
            if isinstance(obj, QtWidgets.QMenu):
                _prepare_popup(obj)
            elif isinstance(obj, QtWidgets.QDialog) and not isinstance(
                obj,
                (
                    QtWidgets.QFileDialog,
                    QtWidgets.QColorDialog,
                    QtWidgets.QMessageBox,
                    QtWidgets.QInputDialog,
                ),
            ):
                layout = obj.layout()
                if layout:
                    layout.setContentsMargins(18, 16, 18, 16)
                    layout.setSpacing(12)
                    if isinstance(layout, QtWidgets.QFormLayout):
                        layout.setHorizontalSpacing(16)
                        layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
                    obj.setMinimumWidth(max(obj.minimumWidth(), 340))
        elif isinstance(obj, QtWidgets.QPushButton):
            if kind == QtCore.QEvent.FocusIn:
                enabled = event.reason() in (
                    QtCore.Qt.TabFocusReason,
                    QtCore.Qt.BacktabFocusReason,
                    QtCore.Qt.ShortcutFocusReason,
                )
            elif kind in (QtCore.QEvent.FocusOut, QtCore.QEvent.MouseButtonPress):
                enabled = False
            else:
                return False
            if bool(obj.property("keyboardFocus")) != enabled:
                obj.setProperty("keyboardFocus", enabled)
                obj.style().unpolish(obj)
                obj.style().polish(obj)
                obj.update()
        return False


def apply_flat_theme(app):
    app.setStyle(LightStyle("Fusion"))
    palette = app.style().standardPalette()
    for role, color in [
        (QtGui.QPalette.Window, BASE),
        (QtGui.QPalette.Base, "#FFFFFF"),
        (QtGui.QPalette.Text, INK),
        (QtGui.QPalette.ButtonText, INK),
        (QtGui.QPalette.WindowText, INK),
        (QtGui.QPalette.Highlight, ACCENT),
        (QtGui.QPalette.HighlightedText, "#FFFFFF"),
    ]:
        palette.setColor(role, QtGui.QColor(color))
    app.setPalette(palette)
    app.setFont(font(12))
    if not hasattr(app, "_interaction_style"):
        app._interaction_style = InteractionStyle(app)
        app.installEventFilter(app._interaction_style)
    app.setStyleSheet(
        f"""
    QWidget {{ color:{INK}; font-family:'Segoe UI'; font-size:12px; }}
    QMainWindow, QWidget#centralwidget, QDialog {{ background:{BASE}; }}
    QSplitter::handle, QLabel {{ background:transparent; }}
    QScrollArea {{ background:transparent; border:0; }}
    QScrollBar:vertical {{ background:transparent; width:5px; margin:3px 0; }}
    QScrollBar::handle:vertical {{background:#CCD0D9; border-radius:2px; min-height:24px;}}
    QScrollBar::handle:vertical:hover {{background:#A0A5B0;}}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {{height:0;}}
    QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {{background:transparent;}}
    QScrollArea#SidebarScroll QScrollBar:vertical {{ width:3px; }}
    QScrollArea#SidebarScroll QScrollBar::handle:vertical {{background:#ECECF0;}}
    QScrollArea#SidebarScroll QScrollBar::handle:vertical:hover {{background:#ABB1BE;}}
    QLineEdit,QComboBox,QPushButton,QAbstractSpinBox {{
        border-radius:6px; border:1px solid {EDGE}; padding:0 10px; background:white;
        selection-background-color:{ACCENT}; selection-color:white;
    }}
    QComboBox {{background:{FIELD}; border-color:transparent; padding:0 5px 0 10px;}}
    QComboBox::down-arrow {{ image:none; border:0; }}
    QComboBox::drop-down {{border:0; width:19px;}}
    QLineEdit:read-only {{background:{FIELD}; border-color:{FIELD};color:{SECONDARY};}}
    QPushButton:hover,QComboBox:hover {{background:{HOVER};}}
    QPushButton:pressed,QComboBox:on {{background:#E6E8ED;}}
    QPushButton[keyboardFocus="true"]:focus,QLineEdit:focus,QComboBox:focus,QAbstractSpinBox:focus {{border-color:{ACCENT};}}
    QDialog QPushButton, QDialog QLineEdit, QDialog QComboBox, QDialog QAbstractSpinBox {{min-height:25px;}}
    QDialog QDoubleSpinBox {{padding:0 19px 0 7px;}}
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{border:0; width:20px;}}
    QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{background:{HOVER};}}
    QDialog QAbstractSpinBox QLineEdit {{border:0; padding:0;min-height:0;}}
    QDialog QComboBox {{background:white; border:1px solid {EDGE};}}
    QDialog QComboBox:hover {{background:{HOVER};}}
    QDialog QComboBox:focus {{border-color:{ACCENT};}}
    QDialog QPushButton {{min-width:52px;}}
    QDialog QPushButton:default, QPushButton[runSelected="true"] {{
        background:{ACCENT}; color:white; border-color:{ACCENT};font-weight:600;
    }}
    QDialog QPushButton:default:hover, QPushButton[runSelected="true"]:hover {{background:#075FC1;}}
    QDialog QPushButton:default:pressed, QPushButton[runSelected="true"]:pressed {{background:#064F9F;}}
    QPushButton[runSelected="true"][keyboardFocus="true"]:focus,QDialog QPushButton:default[keyboardFocus="true"]:focus {{border-color:#11305B;}}
    QDialog QGroupBox {{background:white; border:1px solid #ECECF0; border-radius:10px;
                        margin-top:19px; padding:0; color:#434650; font-weight:600;}}
    QDialog QGroupBox::title {{subcontrol-origin:margin;subcontrol-position:top left;left:12px;top:0;padding:0;}}
    QCheckBox,QRadioButton {{spacing:6px;min-height:20px;}}
    QCheckBox:disabled,QRadioButton:disabled,QLabel:disabled {{color:{SECONDARY};}}
    QPushButton:disabled,QLineEdit:disabled,QComboBox:disabled,QAbstractSpinBox:disabled,QDialog QPushButton:default:disabled,
    QPushButton[runSelected="true"]:disabled {{color:#777C87;background:#EFF0F3;border-color:#E2E4E9;}}
    QMenu, QListView#choiceList {{
        background:white; border:1px solid {EDGE}; border-radius:{POPUP_RADIUS}px; padding:4px; outline:none;
    }}
    QMenu::item {{padding:5px 16px 5px 11px; border-radius:5px; background:transparent;}}
    QMenu::item:selected {{background:{ACCENT}; color:white;}}
    QMenu::item:disabled {{color:#878C97;}}
    QMenu::separator {{height:1px; margin:4px 6px;background:#ECECF0;}}
    QToolTip {{background:white; color:{INK};border:1px solid #CCD3DE; padding:5px 8px;}}
    QStatusBar {{background:transparent;color:{SECONDARY};}}
    QStatusBar::item {{border:0;}}
    """
    )
