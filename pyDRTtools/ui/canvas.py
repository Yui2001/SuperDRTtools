# -*- coding: utf-8 -*-
"""Matplotlib canvas and rendering primitives used by GUI controllers."""

import matplotlib as mpl

mpl.use("Qt5Agg")
mpl.rcParams['font.family'] = ['Segoe UI', 'Microsoft YaHei', 'DejaVu Sans']
mpl.rcParams['font.size'] = 11
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['mathtext.bf'] = 'Arial:bold'

import matplotlib.pyplot as plt
import numpy as np
from numpy import absolute, angle
from PyQt5 import QtCore, QtWidgets
from .widgets import PlotReadout
from . import chart_style as chart
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from ..services.eis_state import _safe_kk_residual_max
from ..algorithms.peak_analysis import gaussian_component


class Figure_Canvas(FigureCanvas):

    def __init__(self, parent=None, width=7.5, height=6.5, dpi=100):  # create Figure under matplotlib.pyplot

        # deactivate the popping of another figure panel
        self._base_dpi = dpi
        plt.ioff()

        # Never call ``plt.close('all')`` here. Other SuperDRTtools windows may
        # still own live Qt-embedded canvases; closing them globally can cause
        # a native Qt crash when their graphics scenes repaint.
        fig = Figure(figsize=(width, height), dpi=dpi)

        # initalizing parent
        FigureCanvas.__init__(self, fig)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.updateGeometry()
        self.setParent(parent)
        self.readout = PlotReadout(self)
        self.mpl_connect("resize_event", lambda event: self.readout.hide())
        self.axes = fig.add_subplot(111)  # using add_subplot method
        self.axes.set_prop_cycle(color=[chart.BLUE, chart.ORANGE])
        fig.subplots_adjust(left=0.14, bottom=0.13, right=0.9, top=0.9)
        try:
            self.mpl_connect('scroll_event', self._on_scroll_zoom)
        except Exception:
            pass
        try:
            self.mpl_connect('motion_notify_event', self._on_general_motion)
            self.mpl_connect('figure_leave_event', self._on_general_leave)
        except Exception:
            pass
        self._kk_hover_payload = None
        self._kk_hover_annotation = None
        self._eis_hover_payload = None
        self._eis_plot_payload = None

    def fit_to_view(self, width, height):
        """Scale type, markers and lines together, keeping the native pixel count."""
        fig = self.figure
        scale = min(1.0, max(0.66, 0.40 + 0.60 * min(width / 900, height / 800)))
        dpi = self._base_dpi * scale
        fig.set_dpi(dpi * self.device_pixel_ratio)
        fig.set_size_inches(width / dpi, height / dpi, forward=False)
        ax = self.axes
        heatmap = len(fig.axes) > 1
        if not hasattr(self, '_plot_bottom'):
            self._plot_bottom = fig.subplotpars.bottom
            chart.style_axes(ax, heatmap)
        if heatmap:
            chart.layout_map(self, width, height, scale)
            return

        renderer = self.get_renderer()
        top = chart.header(self, renderer)
        fig.subplots_adjust(right=0.95, top=1 - min(0.48, top / fig.bbox.height),
                            bottom=max(self._plot_bottom, min(0.32, 88 * scale / height)))
        if ax.get_aspect() != 'auto':
            # Equal-scale EIS plots can acquire negative ticks when fitted.
            ax.apply_aspect()
        fig.subplots_adjust(left=chart.left_margin(ax, renderer))
        chart.place_cards(self, renderer)

    def _legend(self):
        handles, labels = self.axes.get_legend_handles_labels()
        self._legend_items = handles, labels

    @staticmethod
    def _zoom_axis_limits(cur_min, cur_max, center, scale_factor, log_scale=False):
        if not np.isfinite(cur_min) or not np.isfinite(cur_max) or cur_min == cur_max:
            return cur_min, cur_max
        if center is None or not np.isfinite(center):
            center = (cur_min + cur_max) / 2.0
        if log_scale:
            if cur_min <= 0 or cur_max <= 0 or center <= 0:
                return cur_min, cur_max
            lmin, lmax, lc = np.log10(cur_min), np.log10(cur_max), np.log10(center)
            new_min = 10.0 ** (lc - (lc - lmin) * scale_factor)
            new_max = 10.0 ** (lc + (lmax - lc) * scale_factor)
            return new_min, new_max
        new_min = center - (center - cur_min) * scale_factor
        new_max = center + (cur_max - center) * scale_factor
        return new_min, new_max

    def _on_scroll_zoom(self, event):
        ax = getattr(event, 'inaxes', None)
        if ax is None:
            return
        self._zoomed = True
        base_scale = 1.2
        scale_factor = 1.0 / base_scale if getattr(event, 'button', None) == 'up' else base_scale

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        x_center = event.xdata if getattr(event, 'xdata', None) is not None else (x0 + x1) / 2.0
        y_center = event.ydata if getattr(event, 'ydata', None) is not None else (y0 + y1) / 2.0

        x_reversed = x0 > x1
        y_reversed = y0 > y1
        x_low, x_high = (x1, x0) if x_reversed else (x0, x1)
        y_low, y_high = (y1, y0) if y_reversed else (y0, y1)

        new_x_low, new_x_high = self._zoom_axis_limits(x_low, x_high, x_center, scale_factor,
                                                       log_scale=(ax.get_xscale() == 'log'))
        new_y_low, new_y_high = self._zoom_axis_limits(y_low, y_high, y_center, scale_factor,
                                                       log_scale=(ax.get_yscale() == 'log'))
        ax.set_xlim((new_x_high, new_x_low) if x_reversed else (new_x_low, new_x_high))
        ax.set_ylim((new_y_high, new_y_low) if y_reversed else (new_y_low, new_y_high))
        renderer = self.get_renderer()
        if len(self.figure.axes) == 1:
            # Keep the plot stable during zoom unless longer ticks would clip.
            left = chart.left_margin(ax, renderer)
            if left > self.figure.subplotpars.left + 6 * renderer.points_to_pixels(1) / self.figure.bbox.width:
                self.figure.subplots_adjust(left=left)
        chart.place_cards(self, renderer)
        try:
            self.draw_idle()
        except Exception:
            self.draw()

    @staticmethod
    def _format_hover_frequency(value: float) -> str:
        try:
            v = float(value)
        except Exception:
            return str(value)
        if v == 0:
            return '0'
        if 1e-2 <= abs(v) < 1e4:
            out = f"{v:.3f}"
            out = out.rstrip('0').rstrip('.')
            return out
        return f"{v:.3e}"

    def _on_general_motion(self, event):
        eis_payload = getattr(self, '_eis_hover_payload', None)
        if not eis_payload and not self._kk_hover_payload:
            return
        if eis_payload and getattr(event, 'inaxes', None) is self.axes:
            xs = np.asarray(eis_payload.get('x', []), dtype=float)
            ys = np.asarray(eis_payload.get('y', []), dtype=float)
            if xs.size:
                pts = np.column_stack([xs, ys])
                try:
                    disp = self.axes.transData.transform(pts)
                except Exception:
                    disp = None
                if disp is not None and disp.size:
                    dist2 = (disp[:, 0] - event.x) ** 2 + (disp[:, 1] - event.y) ** 2
                    idx = int(np.argmin(dist2))
                    d = float(np.sqrt(dist2[idx]))
                    if d <= 10 * self.device_pixel_ratio:
                        freq_val = float(np.asarray(eis_payload.get('freq', []), dtype=float)[idx])
                        x_val = float(xs[idx])
                        y_val = float(ys[idx])
                        re_res = np.asarray(eis_payload.get('res_re', []), dtype=float)
                        im_res = np.asarray(eis_payload.get('res_im', []), dtype=float)
                        masked = np.asarray(eis_payload.get('masked', []), dtype=bool)
                        re_txt = 'N/A' if idx >= re_res.size or not np.isfinite(re_res[idx]) else f"{re_res[idx]:.2f}%"
                        im_txt = 'N/A' if idx >= im_res.size or not np.isfinite(im_res[idx]) else f"{im_res[idx]:.2f}%"
                        masked_txt = 'Yes' if idx < masked.size and bool(masked[idx]) else 'No'
                        self.readout.present(event, f"{self._format_hover_frequency(freq_val)} Hz", [
                            ("Z′", f"{x_val:.4g} Ω"), ("−Z″", f"{y_val:.4g} Ω"),
                            ("KK Re residual", re_txt), ("KK Im residual", im_txt),
                            ("Masked", masked_txt),
                        ])
                        return

        payload = getattr(self, '_kk_hover_payload', None)
        if not payload or getattr(event, 'inaxes', None) is not self.axes:
            self.readout.hide()
            return

        best = None
        threshold_px = 12 * self.device_pixel_ratio
        for label, xs, ys in payload:
            pts = np.column_stack([xs, ys])
            try:
                disp = self.axes.transData.transform(pts)
            except Exception:
                continue
            if disp.size == 0:
                continue
            dist2 = (disp[:, 0] - event.x) ** 2 + (disp[:, 1] - event.y) ** 2
            idx = int(np.argmin(dist2))
            d = float(np.sqrt(dist2[idx]))
            if best is None or d < best[0]:
                best = (d, label, float(xs[idx]), float(ys[idx]))

        if best is None or best[0] > threshold_px:
            self.readout.hide()
            return

        _, label, x_val, y_val = best
        self.readout.present(event, f"{self._format_hover_frequency(x_val)} Hz",
                             [(label, f"{y_val:.2f}%")])

    def _on_general_leave(self, event):
        self.readout.hide()

    def EIS_data(self, entry):  # plot the data
        legend_needed = False
        self._kk_hover_payload = None
        self._eis_hover_payload = None
        self._eis_plot_payload = None

        if entry.method == 'BHT':  # for BHT run
            self.axes.plot(entry.mu_Z_re, -entry.mu_Z_im,
                           color=chart.FIT, label='Regressed', linewidth=2.2)
            self.axes.plot(entry.mu_Z_H_re_agm, -entry.mu_Z_H_im_agm,
                           color=chart.ORANGE, linestyle='--', label='Hilbert transform', linewidth=2.2)
            legend_needed = True

        elif entry.method != 'none':  # for simple or Bayesian run
            self.axes.plot(entry.mu_Z_re, -entry.mu_Z_im, color=chart.FIT, linewidth=2, label='DRT fit')
            legend_needed = True

        if getattr(entry, 'kk_valid', False) and hasattr(entry, 'kk_Z_fit'):
            self.axes.plot(entry.kk_Z_fit.real, -entry.kk_Z_fit.imag,
                           color=chart.ORANGE, linestyle='--', linewidth=1.8, label='K-K fit')
            legend_needed = True

        freq0 = np.asarray(getattr(entry, 'freq_0', getattr(entry, 'freq', [])), dtype=float).reshape(-1)
        zre0 = np.asarray(getattr(entry, 'Z_prime_0', getattr(entry, 'Z_prime', [])), dtype=float).reshape(-1)
        zim0 = np.asarray(getattr(entry, 'Z_double_prime_0', getattr(entry, 'Z_double_prime', [])), dtype=float).reshape(-1)
        visible_keep = np.asarray(getattr(entry, 'visible_keep_raw', np.ones(freq0.size, dtype=bool)), dtype=bool).reshape(-1)
        if visible_keep.size != freq0.size:
            visible_keep = np.ones(freq0.size, dtype=bool)
        masked = np.asarray(getattr(entry, 'mask_total_raw', np.zeros(freq0.size, dtype=bool)), dtype=bool).reshape(-1)
        if masked.size != freq0.size:
            masked = np.zeros(freq0.size, dtype=bool)
        kk_re = np.asarray(getattr(entry, 'kk_res_re_raw_pct', np.full(freq0.size, np.nan)), dtype=float).reshape(-1)
        kk_im = np.asarray(getattr(entry, 'kk_res_im_raw_pct', np.full(freq0.size, np.nan)), dtype=float).reshape(-1)
        if kk_re.size != freq0.size:
            kk_re = np.full(freq0.size, np.nan, dtype=float)
        if kk_im.size != freq0.size:
            kk_im = np.full(freq0.size, np.nan, dtype=float)
        kk_max = _safe_kk_residual_max(kk_re, kk_im, freq0.size)

        disp_idx = np.where(visible_keep)[0].astype(int)
        if disp_idx.size:
            severe = np.zeros(disp_idx.size, dtype=int)
            kk_disp = kk_max[disp_idx]
            severe[(np.isfinite(kk_disp)) & (kk_disp > 1.0) & (kk_disp <= 5.0)] = 1
            severe[(np.isfinite(kk_disp)) & (kk_disp > 5.0)] = 2
            masked_disp = masked[disp_idx]

            labels = {0: 'Experimental data', 1: 'KK residual > 1%', 2: 'KK residual > 5%'}
            colors = {0: chart.POINT, 1: '#ED9004', 2: '#7A3DB8'}
            for sev in (0, 1, 2):
                idx_vis = disp_idx[(severe == sev) & (~masked_disp)]
                if idx_vis.size:
                    self.axes.scatter(zre0[idx_vis], -zim0[idx_vis], s=26, c=colors[sev], alpha=0.95,
                                      edgecolors='none', label=labels[sev])
                    legend_needed = True
            for sev in (0, 1, 2):
                idx_mask = disp_idx[(severe == sev) & masked_disp]
                if idx_mask.size:
                    self.axes.scatter(zre0[idx_mask], -zim0[idx_mask], s=26, c=colors[sev], alpha=0.25,
                                      edgecolors='none', label='Masked point' if sev == 0 else None)
                    legend_needed = True

            self._eis_hover_payload = {
                'raw_indices': disp_idx,
                'x': zre0[disp_idx],
                'y': -zim0[disp_idx],
                'freq': freq0[disp_idx],
                'res_re': kk_re[disp_idx],
                'res_im': kk_im[disp_idx],
                'masked': masked[disp_idx],
            }
            self._eis_plot_payload = self._eis_hover_payload

        if legend_needed:
            self._legend()

        self.axes.set_xlabel('Z′ / Ω')
        self.axes.set_ylabel('−Z″ / Ω')
        self.axes.ticklabel_format(axis='both', style='sci', scilimits=(-3, 4))
        self.axes.axis('equal')

    def Magnitude(self, entry):  # plot the magnitude

        if entry.method == 'BHT':  # for BHT run
            self.axes.semilogx(entry.freq, absolute(entry.mu_Z_re + 1j * entry.mu_Z_im),
                               color=chart.FIT, label='Regressed', linewidth=2)
            self.axes.semilogx(entry.freq, absolute(entry.mu_Z_H_re_agm + 1j * entry.mu_Z_H_im_agm),
                               color=chart.ORANGE, linestyle='--', label='Hilbert transform', linewidth=2)
            self.axes.semilogx(entry.freq, absolute(entry.Z_exp), 'o', **chart.POINT_STYLE)
            self._legend()

        elif entry.method != 'none':  # for simple or Bayesian run
            self.axes.semilogx(entry.freq, absolute(entry.mu_Z_re + 1j * entry.mu_Z_im), color=chart.FIT, linewidth=2.2)
            self.axes.semilogx(entry.freq, absolute(entry.Z_exp), 'o', **chart.POINT_STYLE)

        else:  # no computation of the imported data yet
            self.axes.semilogx(entry.freq, absolute(entry.Z_exp), 'o', **chart.POINT_STYLE)

        self.axes.set_xlim([min(entry.freq), max(entry.freq)])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('|Z| / Ω')

    def Phase(self, entry):  # plot the phase

        if entry.method == 'BHT':  # for BHT run
            self.axes.semilogx(entry.freq, angle(entry.mu_Z_re + 1j * entry.mu_Z_im, deg=True),
                               color=chart.FIT, label='Regressed', linewidth=2)
            self.axes.semilogx(entry.freq, angle(entry.mu_Z_H_re_agm + 1j * entry.mu_Z_H_im_agm, deg=True),
                               color=chart.ORANGE, linestyle='--', label='Hilbert transform', linewidth=2)
            self.axes.semilogx(entry.freq, angle(entry.Z_exp, deg=True), 'o', **chart.POINT_STYLE)
            self._legend()

        elif entry.method != 'none':  # for simple or Bayesian run
            self.axes.semilogx(entry.freq, angle(entry.mu_Z_re + 1j * entry.mu_Z_im, deg=True), color=chart.FIT, linewidth=2.2)
            self.axes.semilogx(entry.freq, angle(entry.Z_exp, deg=True), 'o', **chart.POINT_STYLE)

        else:  # no computation of the imported data yet
            self.axes.semilogx(entry.freq, angle(entry.Z_exp, deg=True), 'o', **chart.POINT_STYLE)

        self.axes.set_xlim([min(entry.freq), max(entry.freq)])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('Phase / °')

    def Re_data(self, entry):  # plot the real part

        if entry.method == 'BHT':  # for BHT run
            self.axes.fill_between(entry.freq, entry.mu_Z_H_re_agm - 3 * entry.band_re_agm,
                                   entry.mu_Z_H_re_agm + 3 * entry.band_re_agm, facecolor='#DFEBF9')
            self.axes.semilogx(entry.freq, entry.mu_Z_re, color=chart.FIT, label='Regressed', linewidth=2.2)
            self.axes.semilogx(entry.freq, entry.mu_Z_H_re_agm, color=chart.ORANGE, linestyle='--', label='Hilbert transform', linewidth=2.2)
            self.axes.semilogx(entry.freq, entry.Z_prime, 'o', **chart.POINT_STYLE)
            self._legend()

        elif entry.method != 'none':  # for simple or Bayesian run
            self.axes.semilogx(entry.freq, entry.mu_Z_re, color=chart.FIT, linewidth=2.2)
            self.axes.semilogx(entry.freq, entry.Z_prime, 'o', **chart.POINT_STYLE)

        else:  # no computation of the imported data yet
            self.axes.semilogx(entry.freq, entry.Z_prime, 'o', **chart.POINT_STYLE)

        self.axes.set_xlim([min(entry.freq), max(entry.freq)])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('Z′ / Ω')

    def Im_data(self, entry):  # plot of the imaginary part

        if entry.method == 'BHT':  # for BHT run
            self.axes.fill_between(entry.freq, -entry.mu_Z_H_im_agm - 3 * entry.band_im_agm,
                                   -entry.mu_Z_H_im_agm + 3 * entry.band_im_agm, facecolor='#DFEBF9')
            self.axes.semilogx(entry.freq, -entry.mu_Z_im, color=chart.FIT, label='Regressed', linewidth=2.2)
            self.axes.semilogx(entry.freq, -entry.mu_Z_H_im_agm, color=chart.ORANGE, linestyle='--', label='Hilbert transform', linewidth=2.2)
            self.axes.semilogx(entry.freq, -entry.Z_double_prime, 'o', **chart.POINT_STYLE)
            self._legend()

        elif entry.method != 'none':  # for simple or bayesian run
            self.axes.semilogx(entry.freq, -entry.mu_Z_im, color=chart.FIT, linewidth=2)
            self.axes.semilogx(entry.freq, -entry.Z_double_prime, 'o', **chart.POINT_STYLE)

        else:  # no computation of the imported data yet
            self.axes.semilogx(entry.freq, -entry.Z_double_prime, 'o', **chart.POINT_STYLE)

        self.axes.set_xlim([min(entry.freq), max(entry.freq)])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('−Z″ / Ω')

    def DRT_residual(self, entry):  # plot DRT residual analysis

        self._kk_hover_payload = None

        if entry.method == 'none':
            self.axes.text(0.5, 0.5, 'Run DRT fitting to view residuals.',
                           ha='center', va='center', color='#566479', transform=self.axes.transAxes)
            self.axes.set_axis_off()
            return

        freq = np.asarray(entry.freq, dtype=float)
        z_abs = np.asarray(np.abs(entry.Z_exp), dtype=float)
        if z_abs.size != freq.size:
            z_abs = np.ones_like(freq, dtype=float)
        z_abs_safe = np.where(np.isfinite(z_abs) & (z_abs > 0), z_abs, np.nan)

        if entry.method == 'BHT':
            res_re = np.asarray(entry.res_H_re, dtype=float)
            res_im = np.asarray(entry.res_H_im, dtype=float)
        else:
            res_re = np.asarray(entry.res_re, dtype=float)
            res_im = np.asarray(entry.res_im, dtype=float)

        res_re_pct = 100.0 * res_re / z_abs_safe
        res_im_pct = 100.0 * res_im / z_abs_safe

        self.axes.semilogx(freq, res_re_pct, '-o', linewidth=1.6, markersize=4,
                           label='Δ Real')
        self.axes.semilogx(freq, res_im_pct, '-o', linewidth=1.6, markersize=4,
                           label='Δ Imaginary')

        y_max = float(np.nanmax(np.abs(np.concatenate([res_re_pct, res_im_pct]))))
        if (not np.isfinite(y_max)) or y_max <= 0:
            y_max = 1.0

        self.axes.set_xlim([float(np.max(freq)), float(np.min(freq))])
        self.axes.set_ylim([-1.15 * y_max, 1.15 * y_max])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('Δ / %')
        self.axes.axhline(0.0, color='#8494A9', linewidth=0.8)
        self._legend()

        self._kk_hover_payload = [
            ('Real Residual', freq, res_re_pct),
            ('Imag Residual', freq, res_im_pct),
        ]

    def Re_residual(self, entry):
        self.DRT_residual(entry)

    def Im_residual(self, entry):
        self.DRT_residual(entry)

    def KK_residual(self, entry):  # plot K-K residual analysis

        self._kk_hover_payload = None

        if not getattr(entry, 'kk_valid', False) or not hasattr(entry, 'kk_res_re_pct'):
            self.axes.text(0.5, 0.5, 'Run K-K analysis to view residuals.',
                           ha='center', va='center', color='#566479', transform=self.axes.transAxes)
            self.axes.set_axis_off()
            return

        freq = np.asarray(entry.freq, dtype=float)
        res_re = np.asarray(entry.kk_res_re_pct, dtype=float)
        res_im = np.asarray(entry.kk_res_im_pct, dtype=float)

        self.axes.semilogx(freq, res_re, '-o', linewidth=1.6, markersize=4,
                           label='Δ Real')
        self.axes.semilogx(freq, res_im, '-o', linewidth=1.6, markersize=4,
                           label='Δ Imaginary')

        y_max = float(np.nanmax(np.abs(np.concatenate([res_re, res_im]))))
        if (not np.isfinite(y_max)) or y_max <= 0:
            y_max = 1.0

        self.axes.set_xlim([float(np.max(freq)), float(np.min(freq))])
        self.axes.set_ylim([-1.15 * y_max, 1.15 * y_max])
        self.axes.set_xlabel('f / Hz')
        self.axes.set_ylabel('Δ / %')
        self.axes.axhline(0.0, color='#8494A9', linewidth=0.8)
        self._legend()

        self._kk_hover_payload = [
            ('Real Residual', freq, res_re),
            ('Imag Residual', freq, res_im),
        ]

    def DRT_data(self, entry):  # plot the DRT

        if entry.method == 'none':
            self.axes.text(0.5, 0.5, 'Run DRT fitting to view the distribution.',
                           ha='center', va='center', color='#566479', transform=self.axes.transAxes)
            self.axes.set_axis_off()
            return

        elif entry.method == 'simple':
            self.axes.semilogx(entry.out_tau_vec, entry.gamma, color=chart.FIT, linewidth=2.2)
            y_min = 0
            y_max = max(entry.gamma)

        elif entry.method == 'credit':
            self.axes.fill_between(entry.out_tau_vec, entry.lower_bound, entry.upper_bound, facecolor='#DFEBF9')
            self.axes.semilogx(entry.out_tau_vec, entry.gamma, color=chart.FIT, label='MAP', linewidth=2.2)
            self.axes.semilogx(entry.out_tau_vec, entry.mean, color=chart.ORANGE, label='Mean', linewidth=2.2)
            self.axes.semilogx(entry.out_tau_vec, entry.lower_bound, color='#88AACC', linewidth=1)
            self.axes.semilogx(entry.out_tau_vec, entry.upper_bound, color='#88AACC', linewidth=1)
            self._legend()
            y_min = 0
            y_max = max(entry.upper_bound)

        elif entry.method == 'BHT':
            self.axes.semilogx(entry.out_tau_vec, entry.mu_gamma_fine_re, color=chart.BLUE, linewidth=2.2, label='Mean Re')
            self.axes.semilogx(entry.out_tau_vec, entry.mu_gamma_fine_im, color=chart.ORANGE, linewidth=2.2, label='Mean Im')
            self._legend()
            y_min = min(np.concatenate((entry.mu_gamma_fine_re, entry.mu_gamma_fine_im)))
            y_max = max(np.concatenate((entry.mu_gamma_fine_re, entry.mu_gamma_fine_im)))

        elif entry.method == 'peak':

            self.axes.semilogx(
                entry.out_tau_vec, entry.gamma, color=chart.FIT, linewidth=2.2, label='DRT'
            )
            components = list(getattr(entry, 'peak_components', []) or [])
            results = list(getattr(entry, 'peak_results', []) or [])
            self._peak_component_lines = []
            if components:
                colors = chart.peak_colors(len(components))
                for index, component in enumerate(components):
                    name = (
                        str(results[index].get('name', f'Peak {index + 1}'))
                        if index < len(results) else f'Peak {index + 1}'
                    )
                    line, = self.axes.semilogx(
                        entry.out_tau_vec,
                        component,
                        color=colors[index],
                        linewidth=2,
                        label=name,
                        picker=5,
                    )
                    line.set_gid(f'peak-result:{index}')
                    self._peak_component_lines.append(line)
                total_fit = np.asarray(getattr(entry, 'gamma_fit_tot', []), dtype=float).reshape(-1)
                if total_fit.size == np.asarray(entry.out_tau_vec).size:
                    self.axes.semilogx(
                        entry.out_tau_vec,
                        total_fit,
                        color=chart.ORANGE,
                        linestyle='--',
                        linewidth=1.8,
                        label='Total peak fit',
                        zorder=9,
                    )
                self._legend()
            else:
                # Backward-compatible rendering for projects created before
                # structured peak results were introduced.
                fitted = getattr(entry, 'out_gamma_fit', [])
                if (
                    isinstance(fitted, (list, tuple))
                    and len(fitted) > 0
                    and len(fitted) == entry.N_peaks
                ):
                    colors = chart.peak_colors(entry.N_peaks)
                    for index in range(entry.N_peaks):
                        self.axes.semilogx(
                            entry.out_tau_vec, fitted[index], color=colors[index], linewidth=2
                        )
                    legacy_total = np.sum(np.vstack(fitted), axis=0)
                    self.axes.semilogx(
                        entry.out_tau_vec,
                        legacy_total,
                        color=chart.ORANGE,
                        linestyle='--',
                        linewidth=1.8,
                        label='Total peak fit',
                        zorder=9,
                    )
                elif np.asarray(fitted).size == np.asarray(entry.out_tau_vec).size:
                    self.axes.semilogx(
                        entry.out_tau_vec,
                        fitted,
                        color=chart.ORANGE,
                        linestyle='--',
                        linewidth=1.8,
                        label='Total peak fit',
                    )
                if len(self.axes.lines) > 1:
                    self._legend()
            y_min = 0
            total_fit = np.asarray(getattr(entry, 'gamma_fit_tot', []), dtype=float).reshape(-1)
            finite_total = total_fit[np.isfinite(total_fit)]
            y_max = max(
                float(np.nanmax(np.asarray(entry.gamma, dtype=float))),
                float(np.max(finite_total)) if finite_total.size else 0.0,
            )

        preview_ymax = self._add_manual_peak_previews(entry)
        if np.isfinite(preview_ymax):
            y_max = max(float(y_max), float(preview_ymax))
        self.axes.set_xlabel('τ / s')
        self.axes.set_ylabel('γ(τ) / Ω')
        self.axes.set_ylim([y_min, 1.1 * y_max])
        self.axes.set_xlim([min(entry.out_tau_vec), max(entry.out_tau_vec)])
        if entry.method == 'peak':
            self._add_peak_annotations(entry, float(y_max))
            self._add_peak_fit_summary(entry)

    def _add_peak_fit_summary(self, entry):
        """Show an unambiguous summary of the total peak-model fit."""
        try:
            count = int(getattr(entry, 'N_peaks', 0) or 0)
            rmse = float(getattr(entry, 'peak_fit_rmse_ohm'))
            r_squared = float(getattr(entry, 'peak_fit_r_squared'))
        except (AttributeError, TypeError, ValueError):
            return
        try:
            gamma = np.asarray(getattr(entry, 'gamma', []), dtype=float)
            peak_height = float(np.nanmax(np.abs(gamma)))
            relative_rmse = 100.0 * rmse / peak_height if peak_height > 0 else float('nan')
        except Exception:
            relative_rmse = float('nan')
        total_resistance = getattr(entry, 'peak_total_resistance_ohm', None)
        if total_resistance is None:
            total_resistance = sum(float(peak.get('resistance_ohm', 0.0))
                                   for peak in getattr(entry, 'peak_results', []) or [])
        fields = [f'Peaks: {count}', f'Total peak resistance: {float(total_resistance):.4g} Ω',
                  f'RMSE: {rmse:.3g} Ω']
        if np.isfinite(relative_rmse):
            fields[-1] += f' ({relative_rmse:.2f}% of max γ)'
        if np.isfinite(r_squared):
            fields.append(f'R²: {r_squared:.4f}')
        self._summary_fields = fields
        self._peak_summary_artist = self.axes.text(
            0.5, 0.98, '      '.join(fields), transform=self.figure.transFigure,
            ha='center', va='top', fontsize=9.5, color='#364E69', linespacing=1.45,
            bbox={'boxstyle': 'round,pad=0.5', 'facecolor': '#F1F5FB',
                  'edgecolor': 'none', 'alpha': 1.0}, zorder=20,
        )

    def _add_manual_peak_previews(self, entry):
        """Draw pending user-defined peaks before the next constrained fit."""
        specs = [
            dict(item) for item in list(getattr(entry, 'manual_peak_specs', []) or [])
            if bool(item.get('enabled', True)) and bool(item.get('pending', False))
        ]
        self._manual_peak_preview_lines = []
        self._manual_peak_annotations = []
        if not specs:
            return float('-inf')
        tau = np.asarray(getattr(entry, 'out_tau_vec', []), dtype=float).reshape(-1)
        if tau.size == 0 or not np.all(np.isfinite(tau)) or np.any(tau <= 0):
            return float('-inf')

        colors = chart.peak_colors(len(specs))
        ymax = float('-inf')
        for index, spec in enumerate(specs):
            try:
                tau_s = float(spec.get('tau_s'))
                height = float(spec.get('height_ohm'))
                fwhm = float(spec.get('fwhm_decades', 0.35))
                component = gaussian_component(tau, height, np.log10(tau_s), fwhm)
            except Exception:
                continue
            name = str(spec.get('name') or f'Manual Peak {index + 1}')
            line, = self.axes.semilogx(
                tau,
                component,
                linestyle='--',
                linewidth=1.8,
                alpha=0.78,
                color=colors[index],
                label=f'{name} (preview)',
                picker=5,
                zorder=8,
            )
            line.set_gid(f"manual-peak:{spec.get('peak_id', index)}")
            self._manual_peak_preview_lines.append(line)
            annotation = self.axes.annotate(
                f'{name}\nτ  {tau_s:.3e} s', xy=(tau_s, height),
                xytext=(0, 14), textcoords='offset points', ha='center',
                va='bottom', fontsize=9, color=chart.INK,
                bbox=self._peak_card_style(),
                arrowprops={'arrowstyle': '-', 'color': colors[index]},
                picker=True, zorder=30)
            annotation.set_gid(f"manual-peak:{spec.get('peak_id', index)}")
            self._manual_peak_annotations.append(annotation)
            ymax = max(ymax, float(np.nanmax(component)))
        if self._manual_peak_preview_lines:
            self._legend()
        return ymax

    def _add_peak_annotations(self, entry, y_max):
        """Place compact, pickable result labels beside fitted peak maxima."""
        results = list(getattr(entry, 'peak_results', []) or [])
        if not results:
            self._peak_annotations = []
            return

        colors = chart.peak_colors(len(results))
        annotations = []
        for index, result in enumerate(results):
            tau = float(result.get('tau_s', np.nan))
            height = float(result.get('height_ohm', np.nan))
            if not np.isfinite(tau) or tau <= 0 or not np.isfinite(height):
                continue
            name = str(result.get('name', f'Peak {index + 1}'))
            resistance = float(result.get('resistance_ohm', np.nan))
            fraction = float(result.get('fraction_percent', np.nan))
            text = (
                f'{name}\n'
                f'τ  {tau:.3e} s\n'
                f'{resistance:.3g} Ω · {fraction:.1f}%'
            )
            # Initial offset for standalone canvases. fit_to_view measures each card.
            offset_y = -54 if y_max > 0 and height > 0.78 * y_max else 14
            annotation = self.axes.annotate(
                text,
                xy=(tau, height),
                xytext=(0, offset_y),
                textcoords='offset points',
                ha='center',
                va='top' if offset_y < 0 else 'bottom',
                fontsize=9,
                color=chart.INK,
                bbox=self._peak_card_style(),
                arrowprops={'arrowstyle': '-', 'color': colors[index], 'linewidth': 0.9},
                annotation_clip=True,
                picker=True,
                zorder=30,
            )
            annotation.set_gid(f'peak-result:{index}')
            annotations.append(annotation)
        self._peak_annotations = annotations

    @staticmethod
    def _peak_card_style():
        return {'boxstyle': 'round,pad=0.48', 'facecolor': '#EFF4FB',
                'edgecolor': 'none', 'linewidth': 0, 'alpha': 1.0}

    def _peak_cards(self):
        return list(getattr(self, '_peak_annotations', []) or []) + list(
            getattr(self, '_manual_peak_annotations', []) or [])

    def set_curve_focus(self, enabled):
        """Temporarily lift data curves and fade annotations, preserving styles."""
        state = getattr(self, '_curve_focus_state', None)
        if not enabled:
            if state is not None:
                for artist, zorder in state['lines']:
                    artist.set_zorder(zorder)
                for artist, alpha in state['information']:
                    artist.set_alpha(alpha)
                self._curve_focus_state = None
                app = QtWidgets.QApplication.instance()
                if app is not None:
                    app.removeEventFilter(self)
                self.draw_idle()
            return
        if state is not None:
            return
        information = list(self.axes.texts)
        for text in self.axes.texts:
            patch = text.get_bbox_patch()
            if patch is not None:
                information.append(patch)
            arrow = getattr(text, 'arrow_patch', None)
            if arrow is not None:
                information.append(arrow)
        legend = self.axes.get_legend()
        if legend is not None:
            information.extend(legend.findobj())
        information = list(dict.fromkeys(information))
        lines = [line for line in self.axes.lines if line.get_visible()]
        state = {'lines': [(line, line.get_zorder()) for line in lines],
                 'information': [(artist, artist.get_alpha()) for artist in information]}
        self._curve_focus_state = state
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        top = max((artist.get_zorder() for artist in self.axes.get_children()), default=30) + 10
        for line, zorder in state['lines']:
            line.set_zorder(top + zorder)
        for artist, alpha in state['information']:
            artist.set_alpha(0.3 * (1.0 if alpha is None else alpha))
        self.draw_idle()

    def eventFilter(self, watched, event):
        if (getattr(self, '_curve_focus_state', None) is not None
                and event.type() == QtCore.QEvent.MouseButtonPress
                and hasattr(event, 'globalPos')
                and not self.rect().contains(self.mapFromGlobal(event.globalPos()))):
            self.set_curve_focus(False)
        return super().eventFilter(watched, event)

    def handle_curve_focus_click(self, event):
        """Return True when a left click targets a visible data curve."""
        if getattr(getattr(self, 'toolbar', None), 'mode', ''):
            self.set_curve_focus(False)
            return False
        focused = getattr(self, '_curve_focus_state', None) is not None
        if (getattr(event, 'button', None) == 1 and event.inaxes is self.axes
                and (focused or self.peak_card_at_event(event) is None)):
            for line in self.axes.lines:
                if line.get_visible() and line.contains(event)[0]:
                    self.set_curve_focus(True)
                    return True
        self.set_curve_focus(False)
        return False

    def peak_card_at_event(self, event, cycle=False):
        """Hit-test card backgrounds (not arrows) in visual stacking order."""
        if event.x is None or event.y is None:
            return None
        renderer = self.get_renderer()
        hits = []
        for card in sorted(self._peak_cards(), key=lambda item: item.get_zorder(), reverse=True):
            card.update_positions(renderer)
            card.update_bbox_position_size(renderer)
            if card.get_bbox_patch().get_window_extent(renderer).contains(event.x, event.y):
                hits.append(card)
        if not hits:
            return None
        selected = hits[0]
        previous = getattr(self, '_last_peak_card_click', None)
        if cycle and previous and len(hits) > 1:
            x, y, last = previous
            if abs(event.x - x) <= 4 and abs(event.y - y) <= 4 and last in hits:
                selected = hits[(hits.index(last) + 1) % len(hits)]
        if cycle:
            self._last_peak_card_click = (event.x, event.y, selected)
        return selected

    def raise_peak_card(self, card):
        cards = sorted(self._peak_cards(), key=lambda item: item.get_zorder())
        for index, item in enumerate([item for item in cards if item is not card] + [card]):
            item.set_zorder(30 + index)
        self.draw_idle()

    def Peak_comparison(self, labels, series, y_lim=None):
        """Plot resistance contributions for named peaks across files."""
        labels = list(labels or [])
        if not labels or not series:
            return

        x_values = np.arange(len(labels), dtype=float)
        colors = chart.peak_colors(len(series))
        lines = []
        for index, (name, values) in enumerate(series.items()):
            values = np.asarray(values, dtype=float)
            line, = self.axes.plot(
                x_values,
                values,
                marker='o',
                markersize=6,
                linewidth=2,
                color=colors[index],
                label=str(name),
            )
            line.set_gid(str(name))
            lines.append(line)

        self.axes.set_xticks(x_values)
        self.axes.set_xticklabels(labels, rotation=35, ha='right')
        self.axes.set_xlim(-0.35, max(0.35, len(labels) - 0.65))
        self.axes.set_xlabel('File')
        self.axes.set_ylabel('Peak resistance / Ω')
        if y_lim is not None:
            ymin, ymax = y_lim
            auto_ymin, auto_ymax = self.axes.get_ylim()
            self.axes.set_ylim(
                auto_ymin if ymin is None else float(ymin),
                auto_ymax if ymax is None else float(ymax),
            )
        self._legend()
        self._peak_comparison_lines = lines
        self._peak_comparison_labels = labels
        self.figure.subplots_adjust(bottom=0.22)

    def DRT_comparison(self, entries, colors, y_lim=None, keys=None):
        """Overlay multiple DRT curves in the same axes (log-x)."""
        if not entries:
            return

        # expose plotted lines for GUI interactions (pick/highlight)
        self._drt_comp_lines = []

        if keys is None:
            keys = [None] * len(entries)

        xs_min = None
        xs_max = None
        ymins = []
        ymaxs = []

        for entry, color, key in zip(entries, colors, keys):
            if getattr(entry, 'method', 'none') == 'none':
                continue
            if not hasattr(entry, 'out_tau_vec'):
                continue

            x = entry.out_tau_vec

            # Choose a single representative curve per file (matching DRT plot intent)
            y = None
            if entry.method in ('simple', 'peak'):
                y = getattr(entry, 'gamma', None)
            elif entry.method == 'credit':
                y = getattr(entry, 'gamma', None)  # MAP curve
            elif entry.method == 'BHT':
                y = getattr(entry, 'mu_gamma_fine_re', None)
            else:
                y = getattr(entry, 'gamma', None)

            if y is None:
                continue

            line, = self.axes.semilogx(x, y, color=color, linewidth=2, picker=5)
            line._drt_original_color = color
            line._drt_original_linewidth = 2.0
            self._drt_comp_lines.append(line)
            if key is not None:
                try:
                    line.set_gid(key)
                except Exception:
                    pass

            xs_min = float(np.min(x)) if xs_min is None else min(xs_min, float(np.min(x)))
            xs_max = float(np.max(x)) if xs_max is None else max(xs_max, float(np.max(x)))
            ymins.append(float(np.min(y)))
            ymaxs.append(float(np.max(y)))

        if xs_min is None or xs_max is None or not ymins or not ymaxs:
            return

        self.axes.set_xlabel('τ / s')
        self.axes.set_ylabel('γ(τ) / Ω')
        self.axes.set_xlim([xs_min, xs_max])

        auto_ymin = min(ymins)
        auto_ymax = max(ymaxs)
        # mimic single DRT plot: start at 0 if all positive
        if auto_ymin > 0:
            auto_ymin = 0.0

        if y_lim is not None:
            ymin, ymax = y_lim
            if ymin is None:
                ymin = auto_ymin
            if ymax is None:
                ymax = auto_ymax * 1.1
            self.axes.set_ylim([ymin, ymax])
        else:
            self.axes.set_ylim([auto_ymin, auto_ymax * 1.1])

    def Score(self, entry):  # plot the EIS score

        if entry.method != 'BHT':
            self.axes.text(0.5, 0.5, 'Run Hilbert Transform to view EIS scores.',
                           ha='center', va='center', color='#566479', transform=self.axes.transAxes)
            self.axes.set_axis_off()
            return

        else:  # for BHT method
            Re_part = np.array(
                [entry.out_scores['s_res_re'][0], entry.out_scores['s_res_re'][1], entry.out_scores['s_res_re'][2],
                 entry.out_scores['s_mu_re'], entry.out_scores['s_HD_re'], entry.out_scores['s_JSD_re']])
            Im_part = np.array(
                [entry.out_scores['s_res_im'][0], entry.out_scores['s_res_im'][1], entry.out_scores['s_res_im'][2],
                 entry.out_scores['s_mu_im'], entry.out_scores['s_HD_im'], entry.out_scores['s_JSD_im']])
            x = np.arange(6)  # the label locations
            width = 0.35  # the width of the bars

            self.axes.bar(x - width / 2, Re_part * 100, width, label='Re part', color=chart.BLUE)
            self.axes.bar(x + width / 2, Im_part * 100, width, label='Im part', color=chart.ORANGE)
            self.axes.plot([-0.5, 5.5], [100, 100], '--', color='#8494A9', linewidth=1)

            self._legend()
            self.axes.set_ylim([0, 125])
            self.axes.set_xlim([-0.5, 5.5])
            self.axes.set_xticks(x)
            self.axes.set_xticklabels(
                (r'$s_{1\sigma}$', r'$s_{2\sigma}$', r'$s_{3\sigma}$', r'$s_{\mu}$', r'$s_{\rm HD}$', r'$s_{\rm JSD}$'))
            self.axes.set_yticks([0, 50, 100])
            self.axes.set_ylabel('Scores / %')
