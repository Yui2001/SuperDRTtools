# -*- coding: utf-8 -*-
"""Controller for the plotting feature."""

import os
import re
from matplotlib.widgets import RectangleSelector
from PyQt5 import QtCore, QtWidgets
from ..ui.canvas import Figure_Canvas


class PlotControllerMixin:
    """Own the plotting GUI workflow."""

    # Only cache views whose interaction state belongs to the canvas.
    # EIS has a live rectangle selector and comparison views track file selection.
    _cacheable_plots = {'DRT_data', 'DRT_map', 'KK_residual', 'DRT_residual',
                        'Magnitude', 'Phase', 'Re_data', 'Im_data', 'Score'}

    def _invalidate_plot_cache(self):
        for canvas, proxy in getattr(self, '_plot_cache', {}).values():
            self._delete_plot_widgets(canvas, proxy)
        self._plot_cache = {}
        self._plot_context = None

    def _panel_context(self):
        view = self.ui.plot_panel.viewport()
        return self.current_file_key, id(self.data), view.size(), view.devicePixelRatioF()

    def _switch_plot(self, plot_to_show):
        """Only explicit tab clicks may reuse a rendered chart."""
        viewport = self.ui.plot_panel.viewport()
        context = self._panel_context()
        if context != getattr(self, '_plot_context', None):
            self._invalidate_plot_cache()
            self._plot_context = context
        else:
            previous = self.current_plot_option
            canvas = getattr(self, '_current_canvas', None)
            if (previous in self._cacheable_plots and previous != plot_to_show
                    and canvas is not None and not canvas.figure.stale
                    and not getattr(canvas, '_zoomed', False)
                    and not getattr(canvas, '_curve_focus_state', None)
                    and not getattr(self, '_peak_label_drag', None)):
                canvas.readout.hide()
                self._current_proxy.hide()
                self._plot_cache[previous] = (canvas, self._current_proxy)
                self._current_canvas = self._current_proxy = None
                if previous == 'DRT_map':
                    self._drt_map_canvas = None

        cached = self._plot_cache.pop(plot_to_show, None)
        # Bound the retained RGBA buffers per window, including high-DPI screens.
        pixels = viewport.width() * viewport.height() * viewport.devicePixelRatioF() ** 2
        while self._plot_cache and len(self._plot_cache) * pixels * 4 > 80 * 1024 ** 2:
            self._delete_plot_widgets(*self._plot_cache.pop(next(iter(self._plot_cache))))
        if cached is None:
            self._render_plot(plot_to_show)
            return

        self._dispose_current_canvas()
        self.current_plot_option = plot_to_show
        navigation = getattr(self, '_navigation', None)
        if navigation is not None:
            navigation.select_plot(plot_to_show)
        self._current_canvas, self._current_proxy = cached
        if plot_to_show == 'DRT_map':
            self._drt_map_canvas = self._current_canvas
        self._current_proxy.show()
        viewport.update()

    def plotting_callback(self, plot_to_show):
        # A programmatic refresh can follow in-place edits, fitting or a file change.
        self._invalidate_plot_cache()
        self._render_plot(plot_to_show)

    def _render_plot(self, plot_to_show):

        if plot_to_show in ('Re_residual', 'Im_residual'):
            plot_to_show = 'DRT_residual'

        # remember current plot selection so file switching keeps the same view
        self.current_plot_option = plot_to_show
        navigation = getattr(self, '_navigation', None)
        if navigation is not None:
            navigation.select_plot(plot_to_show)

        if plot_to_show == 'DRT_comparison':
            self._plot_drt_comparison()
            return

        if plot_to_show == 'DRT_map':
            self._plot_drt_map()
            return

        if plot_to_show == 'Peak_comparison':
            self._plot_peak_comparison()
            return

        # not plotting if no data has been imported
        if self.data is None:
            self._clear_plot_panel()
            return

        # initalize the figure object
        fig = Figure_Canvas()

        # rendering the figure object on to the gui
        fig_to_plot = getattr(fig, plot_to_show)
        fig_to_plot(self.data)
        self._show_canvas_in_plot_panel(fig)
        if plot_to_show == 'EIS_data':
            self._eis_canvas = fig
            try:
                fig.mpl_connect('button_press_event', self._on_eis_button_press)
            except Exception:
                pass
            try:
                self._eis_rect_selector = RectangleSelector(
                    fig.axes,
                    self._on_eis_box_select,
                    useblit=False,
                    button=[1],
                    interactive=False,
                    spancoords='data',
                    minspanx=0.0,
                    minspany=0.0,
                )
                fig._eis_rect_selector = self._eis_rect_selector
            except Exception:
                self._eis_rect_selector = None
            try:
                self._apply_eis_selection_highlight(fig)
            except Exception:
                pass
        elif plot_to_show == 'DRT_data':
            try:
                fig.mpl_connect('button_press_event', self._on_drt_peak_button_press)
                fig.mpl_connect('motion_notify_event', self._on_peak_label_motion)
                fig.mpl_connect('button_release_event', self._on_peak_label_release)
                fig.mpl_connect('key_press_event', self._on_peak_drag_key)
            except Exception:
                pass
            if list(getattr(self.data, 'peak_results', []) or []):
                try:
                    fig.mpl_connect('pick_event', self._on_peak_annotation_pick)
                except Exception:
                    pass
        self.ui.plot_panel.show()

    def _clear_plot_panel(self):
        """Clear the shared plot scene without leaving native Qt objects behind."""
        self._invalidate_plot_cache()
        try:
            scene = self._plot_scene()
            self._dispose_current_canvas()
            self._current_scene = scene
            self._current_canvas = None
            self._current_proxy = None
        except Exception:
            pass

    def _plot_scene(self):
        """Return the single scene owned by the plot view for its whole lifetime."""
        view = self.ui.plot_panel
        scene = getattr(self, '_current_scene', None)
        if scene is None:
            scene = QtWidgets.QGraphicsScene(view)
            view.setScene(scene)
            self._current_scene = scene
        return scene

    def _dispose_current_canvas(self):
        """Safely detach an obsolete Qt-embedded Matplotlib canvas.

        Immediate ``QGraphicsScene.clear()`` destruction can race with queued
        paint/resize events on Windows. Detach the proxy first and defer native
        object deletion until Qt returns to its event loop.
        """
        old_canvas = getattr(self, '_current_canvas', None)
        if hasattr(self, '_cancel_peak_label_drag'):
            self._cancel_peak_label_drag()
        old_proxy = getattr(self, '_current_proxy', None)
        selector = getattr(self, '_eis_rect_selector', None)
        if selector is not None:
            try:
                selector.set_active(False)
                selector.disconnect_events()
            except Exception:
                pass
        self._eis_rect_selector = None
        for name in ('_eis_canvas', '_drt_comp_canvas', '_drt_map_canvas', '_peak_comp_canvas'):
            if getattr(self, name, None) is old_canvas:
                setattr(self, name, None)
        self._delete_plot_widgets(old_canvas, old_proxy)
        self._current_canvas = None
        self._current_proxy = None

    def _delete_plot_widgets(self, old_canvas, old_proxy):
        scene = getattr(self, '_current_scene', None)
        if old_proxy is not None:
            try:
                if scene is not None:
                    scene.removeItem(old_proxy)
            except Exception:
                pass
            try:
                old_proxy.setWidget(None)
            except Exception:
                pass
            try:
                old_proxy.deleteLater()
            except Exception:
                pass
        if old_canvas is not None:
            try:
                old_canvas.setParent(None)
                old_canvas.deleteLater()
            except Exception:
                pass

    def _release_plot_resources(self):
        """Release Matplotlib widgets before Qt destroys the main window."""
        self._clear_plot_panel()
        self._drt_comp_lines = []
        self._drt_comp_selected = None

    def _show_canvas_in_plot_panel(self, fig):
        view = self.ui.plot_panel
        scene = self._plot_scene()
        self._dispose_current_canvas()
        proxy = scene.addWidget(fig)

        view.setAlignment(QtCore.Qt.AlignCenter)

        view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._current_canvas = fig
        self._current_scene = scene
        self._current_proxy = proxy
        self._refresh_current_plot_size()
        self._plot_context = self._panel_context()

    def _refresh_current_plot_size(self):
        """Fit the existing artists without resetting zoom or selection."""
        canvas = getattr(self, '_current_canvas', None)
        proxy = getattr(self, '_current_proxy', None)
        if canvas is None or proxy is None:
            return
        viewport = self.ui.plot_panel.viewport()
        margin = min(8, viewport.width() // 100)
        width = max(1, viewport.width() - 2 * margin)
        height = max(1, viewport.height() - 2 * margin)
        size = width, height, viewport.devicePixelRatioF()
        if getattr(canvas, '_panel_size', None) == size:
            return
        canvas.resize(width, height)
        canvas._panel_size = size
        canvas.fit_to_view(width, height)
        proxy.setPos(margin, margin)
        self._current_scene.setSceneRect(0, 0, viewport.width(), viewport.height())
        canvas.draw_idle()

    def _get_file_keys_in_ui_order(self):
        keys = []
        if hasattr(self.ui, 'files_list'):
            for i in range(self.ui.files_list.count()):
                it = self.ui.files_list.item(i)
                if it is None:
                    continue
                k = it.data(QtCore.Qt.UserRole)
                if k:
                    keys.append(k)
        if not keys:
            keys = list(getattr(self, 'data_store', {}).keys())
        return keys

    def _display_name_for_key(self, key):
        """Return the user-facing name while retaining the original source path."""
        if not key:
            return ""
        try:
            meta = (getattr(self, 'file_meta', {}).get(key, {}) or {})
            name = meta.get('display_name')
            if name is not None and str(name).strip():
                return str(name).strip()
        except Exception:
            pass
        return os.path.basename(key)

    @staticmethod
    def _hex_to_rgb(hex_color: str):
        h = (hex_color or '').strip()
        if not h.startswith('#'):
            h = '#' + h
        if not re.fullmatch(r"#([0-9a-fA-F]{6})", h):
            raise ValueError(f"Invalid hex color: {hex_color}")
        return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

    @staticmethod
    def _rgb_to_hex(rgb):
        return '#%02X%02X%02X' % tuple(int(max(0, min(255, c))) for c in rgb)

    def _compute_gradient_colors(self, n: int, start_hex: str, end_hex: str):
        if n <= 0:
            return []
        if n == 1:
            return [start_hex]
        s = self._hex_to_rgb(start_hex)
        e = self._hex_to_rgb(end_hex)
        cols = []
        for i in range(n):
            t = i / (n - 1)
            rgb = (
                int(round(s[0] + (e[0] - s[0]) * t)),
                int(round(s[1] + (e[1] - s[1]) * t)),
                int(round(s[2] + (e[2] - s[2]) * t)),
            )
            cols.append(self._rgb_to_hex(rgb))
        return cols
