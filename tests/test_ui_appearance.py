"""Interaction regressions for the light workspace and popup lists."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtTest import QTest

from pyDRTtools.app.window_manager import open_new_window
from pyDRTtools.ui.theme import ChoiceDelegate, apply_flat_theme


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_flat_theme(cls.app)

    def setUp(self):
        self.window = open_new_window()
        self.addCleanup(self.close_window)
        self.assertTrue(self.window.isMaximized())
        self.window.showNormal()
        self.window.resize(1280, 746)
        QTest.qWait(100)

    def close_window(self):
        self.window._project_dirty = False
        self.window.close()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_blank_workspace_and_keyboard_focus(self):
        self.assertFalse(self.window.data_store)
        ui = self.window.ui
        self.assertEqual(ui.show_layout.height(), 32)
        self.assertEqual(ui.General_frame.width(), 307)
        self.assertEqual(ui.Files_frame.width(), 150)
        button = ui.bayesian_button
        button.setFocus(QtCore.Qt.TabFocusReason)
        self.assertTrue(button.property("keyboardFocus"))
        QTest.mouseClick(button, QtCore.Qt.LeftButton)
        self.assertFalse(button.property("keyboardFocus"))
        self.assertTrue(button.property("runSelected"))
        self.assertFalse(ui.simple_run_button.property("runSelected"))

    def test_visible_choices_and_escape(self):
        sidebar = self.window.ui.General_frame
        combos = [c for c in sidebar.findChildren(QtWidgets.QComboBox) if c.isVisible()]
        self.assertIn(self.window.ui.discre_choice, combos)
        for combo in combos:
            with self.subTest(field=combo.objectName()):
                old = combo.currentIndex()
                combo.showPopup()
                QTest.qWait(20)
                view = combo.view()
                self.assertIsInstance(view.itemDelegate(), ChoiceDelegate)
                self.assertTrue(view.isVisible())
                popup = view.window()
                mask = popup.mask()
                rect = popup.rect()
                self.assertTrue(mask.contains(rect.center()))
                for corner in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
                    self.assertFalse(mask.contains(corner))
                self.assertGreaterEqual(view.sizeHintForRow(0), 26)
                self.assertLess(view.sizeHintForRow(0), 34)
                longest = max(combo.fontMetrics().horizontalAdvance(combo.itemText(i))
                              for i in range(combo.count()))
                self.assertGreaterEqual(view.viewport().width(), longest + 35)
                QTest.keyClick(view, QtCore.Qt.Key_Down)
                QTest.keyClick(view, QtCore.Qt.Key_Escape)
                self.assertEqual(old, combo.currentIndex())
                self.assertFalse(view.isVisible())

    def test_glass_follows_click_resize_and_reduced_motion(self):
        tabs = self.window._top_tab_buttons_by_name
        track = self.window._navigation.track
        track.reduce_motion = False
        QTest.mouseClick(tabs["DRT comparison"], QtCore.Qt.LeftButton)
        self.assertEqual(track.anim.state(), QtCore.QAbstractAnimation.Running)
        track.anim.setCurrentTime(track.anim.duration() // 2)
        self.assertNotEqual(track.lens, track.button_rect(tabs["DRT comparison"]))
        QTest.qWait(track.anim.duration())
        for width in (900, 1024, 1280):
            self.window.resize(width, 620)
            QTest.qWait(90)
            self.assertEqual(track.lens, track.button_rect(tabs["DRT comparison"]))
        track.reduce_motion = True
        QTest.mouseClick(tabs["DRT"], QtCore.Qt.LeftButton)
        self.assertEqual(track.anim.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(track.lens, track.button_rect(tabs["DRT"]))

    def test_wheel_skips_hidden_tab_and_accumulates_small_steps(self):
        tabs = self.window._top_tab_buttons_by_name
        self.window.resize(900, 540)
        QTest.qWait(100)
        self.assertTrue(tabs["Peak Comparison"].isHidden())
        self.window._navigation.select_plot("DRT_map")
        view = self.window._tab_scroll.viewport()
        for expected in ["DRT Map", "DRT Map", "DRT Map", "Magnitude"]:
            event = QtGui.QWheelEvent(
                QtCore.QPointF(2, 2), QtCore.QPointF(2, 2), QtCore.QPoint(), QtCore.QPoint(0, -30),
                QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False,
            )
            self.app.sendEvent(view, event)
            self.app.processEvents()
            self.assertTrue(tabs[expected].isChecked())
        self.assertEqual(self.window.current_plot_option, "Magnitude")
        button = tabs["Magnitude"]
        track = self.window._navigation.track
        self.assertEqual(track.anim.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(track.lens, track.button_rect(button))
        x = button.mapTo(view, QtCore.QPoint()).x()
        self.assertTrue(0 <= x <= view.width() - button.width())
