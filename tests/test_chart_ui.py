"""Chart layout, interaction and tab reuse regressions."""
import os
import unittest
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtTest import QTest

from pyDRTtools.app.window_manager import open_new_window
from pyDRTtools.ui.canvas import Figure_Canvas


class ChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_peak_cards_and_header_on_resize(self):
        canvas = Figure_Canvas()
        self.addCleanup(canvas.close)
        tau = np.logspace(-6, 2, 300)
        centers = [1.4e-5, 1.4e-4, 0.0024, 0.036, 0.3, 3.5]
        heights = [11, 32, 2, 4, 3, 8]
        results = [dict(tau_s=x, height_ohm=y, resistance_ohm=8.25, fraction_percent=12)
                   for x, y in zip(centers, heights)]
        components = [y * np.exp(-8 * np.log10(tau / x) ** 2) for x, y in zip(centers, heights)]
        gamma = np.sum(components, axis=0)
        canvas.DRT_data(SimpleNamespace(
            method='peak', out_tau_vec=tau, gamma=gamma, gamma_fit_tot=gamma,
            peak_components=components, peak_results=results, N_peaks=6,
            peak_fit_rmse_ohm=0.25, peak_fit_r_squared=0.99))
        for width, height in [(755, 655), (486, 546), (1100, 820)]:
            canvas.fit_to_view(width, height)
            canvas.draw()
            axis_box = canvas.axes.yaxis.get_tightbbox(canvas.get_renderer())
            padding = axis_box.x0 / canvas.get_renderer().points_to_pixels(1)
            self.assertGreater(padding, 4)
            self.assertLess(padding, 15)
            rects = [card.get_bbox_patch().get_window_extent() for card in canvas._peak_cards()]
            self.assertEqual(len(rects), 6)
            for i, rect in enumerate(rects):
                self.assertTrue(all(canvas.axes.bbox.contains(*p) for p in rect.get_points()))
                self.assertFalse(any(rect.overlaps(other) for other in rects[:i]))
            legend = canvas.axes.get_legend().get_window_extent()
            self.assertGreater(legend.ymin, canvas.axes.bbox.ymax)
            self.assertGreater(canvas._peak_summary_artist.get_bbox_patch().get_window_extent().ymin,
                               legend.ymax)
            np.testing.assert_array_equal(canvas.axes.lines[0].get_ydata(), gamma)

    def test_tab_reuse_and_invalidation(self):
        window = open_new_window()
        self.addCleanup(window.close)
        window.showNormal()
        window.resize(1280, 746)
        QTest.qWait(150)
        window.data = SimpleNamespace(method='none', freq=np.logspace(0, 4, 8),
                                      Z_exp=np.ones(8, dtype=complex))

        def switch(button):
            button.click()
            self.app.processEvents()
            self.assertTrue(window._current_proxy.isVisible())
            return window._current_canvas

        ui = window.ui
        first = switch(ui.show_mag)
        switch(ui.show_phase)
        self.assertIs(first, switch(ui.show_mag))
        switch(ui.show_phase)
        window.data.Z_exp *= 2
        window.plotting_callback('Phase')
        updated = switch(ui.show_mag)
        self.assertIsNot(first, updated)
        np.testing.assert_array_equal(updated.axes.lines[0].get_ydata(), np.full(8, 2))
        updated._on_scroll_zoom(SimpleNamespace(inaxes=updated.axes, button='up',
                                                xdata=100, ydata=2))
        self.app.processEvents()
        switch(ui.show_phase)
        self.assertIsNot(updated, switch(ui.show_mag))
        window._clear_plot_panel()
        self.assertFalse(window._plot_cache)
        self.assertFalse(window._current_scene.items())
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
