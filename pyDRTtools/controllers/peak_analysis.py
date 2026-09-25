# -*- coding: utf-8 -*-
"""Peak One/All execution, result presentation, and peak naming."""

from __future__ import annotations

import copy
import math
import os
import uuid

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui.canvas import Figure_Canvas


class PeakSettingsDialog(QtWidgets.QDialog):
    """A compact Avantage-style editor for one user-defined DRT peak."""

    def __init__(self, parent, spec, editing=False):
        super().__init__(parent)
        self.setWindowTitle('Peak Settings' if editing else 'Add Peak')
        self.setModal(True)
        self._spec = dict(spec or {})

        layout = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel(
            'Unlocked parameters are refined during Peak Analysis. Locked parameters remain fixed.',
            self,
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        form = QtWidgets.QFormLayout()
        self.name_edit = QtWidgets.QLineEdit(str(self._spec.get('name', 'Peak')), self)
        form.addRow('Peak name', self.name_edit)

        center_row = QtWidgets.QWidget(self)
        center_layout = QtWidgets.QHBoxLayout(center_row)
        center_layout.setContentsMargins(0, 0, 0, 0)
        self.tau_edit = QtWidgets.QLineEdit(self)
        tau_validator = QtGui.QDoubleValidator(1e-300, 1e300, 12, self.tau_edit)
        tau_validator.setNotation(QtGui.QDoubleValidator.ScientificNotation)
        self.tau_edit.setValidator(tau_validator)
        self.tau_edit.setText(f"{float(self._spec.get('tau_s', 1e-3)):.8g}")
        self.lock_center_check = QtWidgets.QCheckBox('Fix position', center_row)
        self.lock_center_check.setChecked(bool(self._spec.get('lock_center', False)))
        center_layout.addWidget(self.tau_edit, 1)
        center_layout.addWidget(self.lock_center_check)
        form.addRow('Center tau / s', center_row)

        width_row = QtWidgets.QWidget(self)
        width_layout = QtWidgets.QHBoxLayout(width_row)
        width_layout.setContentsMargins(0, 0, 0, 0)
        self.fwhm_spin = QtWidgets.QDoubleSpinBox(width_row)
        self.fwhm_spin.setDecimals(4)
        self.fwhm_spin.setRange(0.03, 6.0)
        self.fwhm_spin.setSingleStep(0.05)
        self.fwhm_spin.setValue(float(self._spec.get('fwhm_decades', 0.35)))
        self.lock_fwhm_check = QtWidgets.QCheckBox('Fix FWHM', width_row)
        self.lock_fwhm_check.setChecked(bool(self._spec.get('lock_fwhm', False)))
        width_layout.addWidget(self.fwhm_spin, 1)
        width_layout.addWidget(self.lock_fwhm_check)
        form.addRow('FWHM / decades', width_row)

        height_row = QtWidgets.QWidget(self)
        height_layout = QtWidgets.QHBoxLayout(height_row)
        height_layout.setContentsMargins(0, 0, 0, 0)
        self.height_edit = QtWidgets.QLineEdit(self)
        height_validator = QtGui.QDoubleValidator(0.0, 1e300, 12, self.height_edit)
        height_validator.setNotation(QtGui.QDoubleValidator.ScientificNotation)
        self.height_edit.setValidator(height_validator)
        self.height_edit.setText(f"{float(self._spec.get('height_ohm', 1.0)):.8g}")
        self.lock_height_check = QtWidgets.QCheckBox('Fix height', height_row)
        self.lock_height_check.setChecked(bool(self._spec.get('lock_height', False)))
        height_layout.addWidget(self.height_edit, 1)
        height_layout.addWidget(self.lock_height_check)
        form.addRow('Initial height / ohm', height_row)

        self.enabled_check = QtWidgets.QCheckBox('Include this peak in the next Peak Analysis', self)
        self.enabled_check.setChecked(bool(self._spec.get('enabled', True)))
        form.addRow('', self.enabled_check)
        self.shared_reference_check = QtWidgets.QCheckBox('Cross-file reference peak', self)
        self.shared_reference_check.setChecked(bool(self._spec.get('shared_reference', True)))
        self.shared_reference_check.setToolTip(
            'Use this peak as a starting point in other files. Position, width and height '
            'are refined independently; fixed parameters apply only to this file.'
        )
        form.addRow('', self.shared_reference_check)
        layout.addLayout(form)

        buttons_row = QtWidgets.QHBoxLayout()
        buttons_row.addStretch(1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, parent=self
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        buttons_row.addWidget(buttons)
        layout.addLayout(buttons_row)

        # Track actual user edits instead of comparing rounded display text.
        # The line edits show a finite number of digits and the FWHM spin box
        # shows four decimals, so value comparison alone can falsely classify
        # a name-only rename as a numerical parameter change.
        self._fit_settings_edited = False
        self.tau_edit.textEdited.connect(self._mark_fit_settings_edited)
        self.height_edit.textEdited.connect(self._mark_fit_settings_edited)
        self.fwhm_spin.valueChanged.connect(self._mark_fit_settings_edited)
        self.lock_center_check.toggled.connect(self._mark_fit_settings_edited)
        self.lock_fwhm_check.toggled.connect(self._mark_fit_settings_edited)
        self.lock_height_check.toggled.connect(self._mark_fit_settings_edited)
        self.enabled_check.toggled.connect(self._mark_fit_settings_edited)

    def _mark_fit_settings_edited(self, *_args):
        self._fit_settings_edited = True

    def fit_settings_edited(self):
        return bool(self._fit_settings_edited)

    def _validate_and_accept(self):
        try:
            name = str(self.name_edit.text() or '').strip()
            tau_s = float(self.tau_edit.text())
            height = float(self.height_edit.text())
            if not name:
                raise ValueError('Peak name cannot be empty.')
            if not math.isfinite(tau_s) or tau_s <= 0:
                raise ValueError('Center tau must be a positive finite number.')
            if not math.isfinite(height) or height < 0:
                raise ValueError('Peak height must be a non-negative finite number.')
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, 'Invalid Peak Settings', str(exc))
            return
        self.accept()

    def peak_spec(self):
        from ..algorithms.peak_analysis import is_custom_peak_name
        result = dict(self._spec)
        result.update({
            'name': str(self.name_edit.text()).strip(),
            'name_custom': is_custom_peak_name(self._spec) or
                           str(self.name_edit.text()).strip() != str(self._spec.get('name', '')),
            'shared_reference': bool(self.shared_reference_check.isChecked()),
            'tau_s': float(self.tau_edit.text()),
            'fwhm_decades': float(self.fwhm_spin.value()),
            'height_ohm': float(self.height_edit.text()),
            'lock_center': bool(self.lock_center_check.isChecked()),
            'lock_fwhm': bool(self.lock_fwhm_check.isChecked()),
            'lock_height': bool(self.lock_height_check.isChecked()),
            'enabled': bool(self.enabled_check.isChecked()),
            'pending': True,
        })
        return result


class PeakAnalysisControllerMixin:
    """Own asynchronous peak deconvolution and its user-facing results."""

    _PEAK_UNDO_ATTRIBUTES = (
        'manual_peak_specs', 'peak_results', 'peak_components', 'gamma_fit_tot',
        'out_gamma_fit', 'N_peaks', 'peak_total_resistance_ohm',
        'peak_analysis_complete', 'peak_method', 'peak_count_mode',
        'peak_fit_rmse_ohm', 'peak_fit_r_squared', 'Gaussian', 'num_vectors',
        'column_headings', 'df',
    )

    def _push_peak_undo(self, description, keys=None):
        """Save the lightweight peak state needed by Ctrl+Z."""
        keys = list(keys or [getattr(self, 'current_file_key', None)])
        snapshots = {}
        for key in keys:
            entry = self.data_store.get(key)
            if entry is None:
                continue
            values = {}
            missing = []
            for name in self._PEAK_UNDO_ATTRIBUTES:
                if hasattr(entry, name):
                    values[name] = copy.deepcopy(getattr(entry, name))
                else:
                    missing.append(name)
            snapshots[key] = {
                'values': values,
                'missing': missing,
                'meta': copy.deepcopy(self.file_meta.get(key)),
            }
        if not snapshots:
            return
        stack = getattr(self, '_peak_undo_stack', None)
        if stack is None:
            stack = []
            self._peak_undo_stack = stack
        stack.append({
            'description': str(description),
            'snapshots': snapshots,
            'peak_count': str(self.ui.peak_count_choice.currentText()),
        })
        del stack[:-30]

    def undo_peak_operation(self):
        """Restore the most recent manual peak edit in this window."""
        self._cancel_peak_label_drag()
        if getattr(self, '_peak_active', False):
            self.statusBar().showMessage('Wait for Peak Analysis to finish before undoing.', 2500)
            return
        stack = getattr(self, '_peak_undo_stack', [])
        if not stack:
            self.statusBar().showMessage('No peak operation to undo.', 2000)
            return
        operation = stack.pop()
        for key, snapshot in operation['snapshots'].items():
            entry = self.data_store.get(key)
            if entry is None:
                continue
            for name in snapshot['missing']:
                if hasattr(entry, name):
                    delattr(entry, name)
            for name, value in snapshot['values'].items():
                setattr(entry, name, copy.deepcopy(value))
            if snapshot['meta'] is None:
                self.file_meta.pop(key, None)
            else:
                self.file_meta[key] = copy.deepcopy(snapshot['meta'])
        choice = self.ui.peak_count_choice
        count_text = operation.get('peak_count', 'Auto')
        blocker = QtCore.QSignalBlocker(choice)
        try:
            if choice.findText(count_text) < 0:
                choice.addItem(count_text)
            choice.setCurrentText(count_text)
        finally:
            del blocker
        current_key = getattr(self, 'current_file_key', None)
        if current_key in self.data_store:
            self.data = self.data_store[current_key]
        self._mark_project_dirty()
        self._refresh_peak_results_panel()
        self._update_peak_comparison_availability()
        if self.data is not None:
            self.plotting_callback('DRT_data')
        self.statusBar().showMessage(
            f'Undid peak operation: {operation["description"]}',
            2500,
        )

    def _build_peak_params(self):
        return {
            'native_threads': 1,
            'rbf_type': str(self.ui.discre_choice.currentText()),
            'data_used': str(self.ui.data_used_choice.currentText()),
            'induct_used': int(self.ui.induct_choice.currentIndex()),
            'der_used': str(self.ui.der_choice.currentText()),
            'cv_type': str(self.ui.lambda_choice.currentText()),
            'reg_param': float(self.ui.reg_param_entry.text()),
            'shape_control': str(self.ui.shape_control_choice.currentText()),
            'coeff': float(self.ui.FWHM_entry.text()),
            'peak_method': str(self.ui.peak_method_choice.currentText()),
            'peak_count': str(self.ui.peak_count_choice.currentText()),
            'max_auto_peaks': 12,
        }


    @staticmethod
    def _peak_signature(params):
        return tuple((key, params[key]) for key in sorted(params) if key != 'native_threads')

    @staticmethod
    def _enabled_manual_peak_count(entry):
        return sum(
            1 for spec in list(getattr(entry, 'manual_peak_specs', []) or [])
            if isinstance(spec, dict) and bool(spec.get('enabled', True))
        )

    @staticmethod
    def _clean_peak_error_message(message):
        """Remove multiprocessing traceback text from a user-facing error."""
        text = str(message or '').replace('\r\n', '\n').strip()
        for marker in ('\n"""', '\nTraceback (most recent call last):', 'Traceback (most recent call last):'):
            if marker in text:
                text = text.split(marker, 1)[0].strip()
        if ' | ' in text:
            text = text.split(' | ', 1)[0].strip()
        return text.strip('"\' \n') or 'Unknown peak-analysis error.'

    def _resolve_peak_count_conflicts(self, keys, params):
        """Resolve fixed-count/manual-constraint conflicts before spawning workers."""
        count_text = str(params.get('peak_count', 'Auto'))
        if count_text.lower() == 'auto':
            return params
        requested = max(1, int(count_text))
        conflicts = []
        for key in keys:
            entry = self.data_store.get(key)
            manual_count = self._enabled_manual_peak_count(entry) if entry is not None else 0
            if manual_count > requested:
                conflicts.append((key, manual_count))
        if not conflicts:
            return params

        maximum_manual = max(count for _, count in conflicts)
        names = ', '.join(
            f'{self._display_name_for_key(key)} ({count})'
            for key, count in conflicts[:5]
        )
        if len(conflicts) > 5:
            names += f', ... and {len(conflicts) - 5} more'

        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle('Peak Count Conflict')
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setText(
            f'Peak count is set to {requested}, but these files contain more enabled '
            f'manual peak constraints: {names}.'
        )
        box.setInformativeText(
            'Manual constraints are peaks created or edited with Add Peak / Peak Settings. '
            'You can preserve them by increasing the total peak count, or remove those '
            f'constraints and fit exactly {requested} peaks automatically.'
        )
        preserve_button = box.addButton(
            f'Use {maximum_manual} Peaks',
            QtWidgets.QMessageBox.AcceptRole,
        )
        automatic_button = box.addButton(
            f'Remove Manual Constraints and Fit {requested}',
            QtWidgets.QMessageBox.DestructiveRole,
        )
        cancel_button = box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(preserve_button)
        box.exec_()

        clicked = box.clickedButton()
        if clicked is cancel_button:
            return None
        if clicked is preserve_button:
            choice = self.ui.peak_count_choice
            value = str(maximum_manual)
            if choice.findText(value) < 0:
                choice.addItem(value)
            choice.setCurrentText(value)
            updated = dict(params)
            updated['peak_count'] = value
            return updated

        if clicked is automatic_button:
            self._push_peak_undo(
                f'Remove manual constraints and fit {requested} peaks',
                keys=[key for key, _manual_count in conflicts],
            )
            for key, _manual_count in conflicts:
                entry = self.data_store.get(key)
                if entry is None:
                    continue
                entry.manual_peak_specs = []
                entry.peak_analysis_complete = False
                meta = dict(self.file_meta.get(key) or {})
                meta['peak_analyzed'] = False
                meta.pop('peak_signature', None)
                self.file_meta[key] = meta
            self._mark_project_dirty()
            return params
        return None

    @staticmethod
    def _peak_curve_height_at_tau(entry, tau_s):
        try:
            tau = np.asarray(getattr(entry, 'out_tau_vec', []), dtype=float).reshape(-1)
            gamma = np.asarray(getattr(entry, 'gamma', []), dtype=float).reshape(-1)
            valid = np.isfinite(tau) & (tau > 0) & np.isfinite(gamma)
            if np.count_nonzero(valid) < 2:
                return 1.0
            order = np.argsort(tau[valid])
            tau_valid = tau[valid][order]
            gamma_valid = gamma[valid][order]
            value = float(np.interp(np.log10(tau_s), np.log10(tau_valid), gamma_valid))
            ymax = max(float(np.nanmax(gamma_valid)), 1.0)
            return max(value, 0.01 * ymax)
        except Exception:
            return 1.0

    def _manual_peak_specs_for_entry(self, entry=None):
        entry = self.data if entry is None else entry
        if entry is None:
            return []
        specs = [dict(item) for item in list(getattr(entry, 'manual_peak_specs', []) or [])]
        entry.manual_peak_specs = specs
        return specs

    def _next_manual_peak_name(self):
        occupied = set()
        for spec in self._manual_peak_specs_for_entry():
            occupied.add(str(spec.get('name', '')).strip())
        for result in list(getattr(self.data, 'peak_results', []) or []):
            occupied.add(str(result.get('name', '')).strip())
        index = 1
        while f'Peak {index}' in occupied:
            index += 1
        return f'Peak {index}'

    def _find_peak_reference_at_event(self, event):
        """Resolve a peak only when its curve or information card is hit."""
        if self.data is None or getattr(event, 'x', None) is None:
            return None
        canvas = getattr(self, '_current_canvas', None)
        if canvas is None:
            return None

        # Cards have priority: they are the most explicit interaction target
        # and remain easy to hit even when fitted curves overlap.
        results = list(getattr(self.data, 'peak_results', []) or [])
        for annotation in sorted(list(getattr(canvas, '_peak_annotations', []) or []) +
                                 list(getattr(canvas, '_manual_peak_annotations', []) or []),
                                 key=lambda item: item.get_zorder(), reverse=True):
            try:
                hit, _details = annotation.contains(event)
            except Exception:
                hit = False
            if not hit:
                continue
            gid = str(annotation.get_gid() or '')
            if gid.startswith('manual-peak:'):
                spec = next((item for item in self._manual_peak_specs_for_entry()
                             if str(item.get('peak_id')) == gid.split(':', 1)[1]), None)
                if spec is not None:
                    return {'kind': 'manual', 'payload': spec}
            if gid.startswith('peak-result:'):
                try:
                    index = int(gid.split(':', 1)[1])
                except ValueError:
                    continue
                if 0 <= index < len(results):
                    return {'kind': 'result', 'payload': results[index]}

        specs = self._manual_peak_specs_for_entry()
        specs_by_id = {str(spec.get('peak_id') or ''): spec for spec in specs}
        artists = (
            list(getattr(canvas, '_manual_peak_preview_lines', []) or [])
            + list(getattr(canvas, '_peak_component_lines', []) or [])
        )
        for artist in reversed(artists):
            try:
                hit, _details = artist.contains(event)
            except Exception:
                hit = False
            if not hit:
                continue
            gid = str(artist.get_gid() or '')
            if gid.startswith('manual-peak:'):
                peak_id = gid.split(':', 1)[1]
                if peak_id in specs_by_id:
                    return {'kind': 'manual', 'payload': specs_by_id[peak_id]}
            elif gid.startswith('peak-result:'):
                try:
                    index = int(gid.split(':', 1)[1])
                except ValueError:
                    continue
                if 0 <= index < len(results):
                    return {'kind': 'result', 'payload': results[index]}
        return None

    def _on_drt_peak_button_press(self, event):
        """Show Add Peak / Peak Settings from a right-click in the DRT plot."""
        canvas = getattr(self, '_current_canvas', None)
        if canvas is not None and canvas.handle_curve_focus_click(event):
            return
        if getattr(event, 'button', None) == 1:
            self._start_peak_label_drag(event)
            return
        if getattr(event, 'button', None) != 3:
            return
        canvas = getattr(self, '_current_canvas', None)
        if canvas is None:
            return
        if self.data is None:
            return

        reference = self._find_peak_reference_at_event(event)
        if reference is None:
            if getattr(event, 'inaxes', None) is not canvas.axes:
                return
            try:
                tau_s = float(event.xdata)
            except (TypeError, ValueError):
                return
            if not np.isfinite(tau_s) or tau_s <= 0:
                return
        else:
            try:
                tau_s = float((reference.get('payload') or {}).get('tau_s'))
            except (TypeError, ValueError):
                tau_s = float('nan')

        menu = QtWidgets.QMenu(self)
        add_action = None
        settings_action = None
        delete_action = None
        if reference is not None:
            settings_action = menu.addAction('Peak Settings...')
            delete_action = menu.addAction('Delete Peak')
        else:
            add_action = menu.addAction('Add Peak...')
        selected = menu.exec_(QtGui.QCursor.pos())

        if add_action is not None and selected is add_action:
            self._open_peak_settings_dialog(tau_s=tau_s)
        elif settings_action is not None and selected is settings_action:
            self._open_peak_settings_dialog(reference=reference)
        elif delete_action is not None and selected is delete_action:
            self._delete_peak_reference(reference)

    def _start_peak_label_drag(self, event):
        if getattr(event, 'dblclick', False) or getattr(self, '_peak_active', False) or getattr(self, '_fit_all_active', False):
            return
        canvas = getattr(self, '_current_canvas', None)
        if canvas is None or self.data is None or getattr(getattr(canvas, 'toolbar', None), 'mode', ''):
            return
        selected = canvas.peak_card_at_event(event, cycle=True)
        for artist in [selected] if selected is not None else []:
            canvas.raise_peak_card(artist)
            gid = str(artist.get_gid() or '')
            if gid.startswith('peak-result:'):
                payload = self.data.peak_results[int(gid.split(':')[1])]
                kind = 'result'
            elif gid.startswith('manual-peak:'):
                payload = next((item for item in self.data.manual_peak_specs
                                if str(item.get('peak_id')) == gid.split(':', 1)[1]), None)
                kind = 'manual'
            else:
                continue
            if payload is None:
                return
            self._cancel_peak_label_drag()
            center = float(payload['tau_s'])
            guide = canvas.axes.axvline(center, color='#007AFF', linewidth=1.2, zorder=29)
            self._peak_label_drag = dict(canvas=canvas, key=self.current_file_key,
                entry=self.data, artist=artist, xy=artist.xy, start_x=event.x,
                tau=center, original_tau=center, guide=guide, moved=False,
                reference={'kind': kind, 'payload': dict(payload)})
            canvas.draw_idle()
            return

    def _on_peak_label_motion(self, event):
        state = getattr(self, '_peak_label_drag', None)
        if not state:
            return
        canvas = state['canvas']
        if canvas is not getattr(self, '_current_canvas', None) or self.data is not state['entry']:
            self._cancel_peak_label_drag()
            return
        if event.x is None or abs(event.x - state['start_x']) < 3 and not state['moved']:
            return
        # Horizontal pixel displacement maps to a multiplicative change on log tau.
        axes = canvas.axes
        original_pixel = axes.transData.transform((state['original_tau'], state['xy'][1]))[0]
        pixel = np.clip(original_pixel + event.x - state['start_x'], axes.bbox.xmin, axes.bbox.xmax)
        tau = float(axes.transData.inverted().transform((pixel, axes.bbox.ymin))[0])
        if not np.isfinite(tau) or tau <= 0:
            return
        state.update(tau=tau, moved=True)
        state['guide'].set_xdata([tau, tau])
        state['artist'].xy = (tau, state['xy'][1])
        canvas.draw_idle()

    def _cancel_peak_label_drag(self):
        state = getattr(self, '_peak_label_drag', None)
        self._peak_label_drag = None
        if state:
            state['artist'].xy = state['xy']
            state['guide'].remove()
            state['canvas'].draw_idle()

    def _on_peak_label_release(self, event):
        state = getattr(self, '_peak_label_drag', None)
        if not state:
            return
        self._cancel_peak_label_drag()
        if (state['moved'] and state['entry'] is self.data and
                state['key'] == self.current_file_key and
                not np.isclose(state['tau'], state['original_tau'], rtol=1e-8, atol=0)):
            self._move_peak_center(state['reference'], state['tau'])

    def _on_peak_drag_key(self, event):
        if getattr(event, 'key', None) == 'escape':
            self._cancel_peak_label_drag()

    def _move_peak_center(self, reference, tau_s):
        """Commit a label drag as one undoable local peak edit."""
        from ..algorithms.peak_analysis import gaussian_component
        from ..services.peak_results import attach_peak_results
        payload = reference['payload']
        specs = copy.deepcopy(list(getattr(self.data, 'manual_peak_specs', []) or []))
        index = self._manual_spec_index_for_result(specs, payload)
        self._push_peak_undo(f'Move {payload.get("name", "peak")}')
        if reference['kind'] == 'manual':
            if index is None:
                return
            specs[index]['tau_s'] = float(tau_s)
            specs[index]['pending'] = True
        else:
            results = copy.deepcopy(self.data.peak_results)
            components = list(self.data.peak_components)
            row = int(payload['component_index'])
            result = results[row]
            result['tau_s'] = float(tau_s)
            components[row] = gaussian_component(self.data.out_tau_vec,
                result['height_ohm'], math.log10(tau_s), result['fwhm_decades'])
            spec = self._peak_spec_from_result(result)
            spec.pop('replaces_component_index', None)
            spec['pending'] = False
            if index is None:
                specs.append(spec)
            else:
                specs[index].update(spec)
            self.data.gamma_fit_tot = np.sum(components, axis=0)
            attach_peak_results(self.data, components,
                peak_method=getattr(self.data, 'peak_method', 'separate'),
                count_mode=getattr(self.data, 'peak_count_mode', 'Auto'), descriptors=results)
            # Preserve pending edits and constraints on every other peak.
            by_id = {item['peak_id']: item for item in self.data.peak_results}
            for spec in specs:
                if spec.get('peak_id') in by_id:
                    spec['name'] = by_id[spec['peak_id']]['name']
            self.data.Gaussian = np.asarray(self.data.peak_components)
            self.data.num_vectors = len(components)
            self.data.column_headings = [f'Gaussian_{i + 1}' for i in range(len(components))]
            import pandas as pd
            self.data.df = pd.DataFrame(self.data.Gaussian.T, columns=self.data.column_headings)
            self._update_peak_fit_quality(self.data)
        self.data.manual_peak_specs = specs
        self.data.peak_analysis_complete = False
        meta = self.file_meta.get(self.current_file_key)
        if meta is not None:
            meta['peak_analyzed'] = False
            meta.pop('peak_signature', None)
        self._mark_project_dirty()
        self._refresh_peak_results_panel()
        self.plotting_callback('DRT_data')

    def _peak_spec_from_result(self, result):
        from ..algorithms.peak_analysis import is_custom_peak_name
        return {
            'peak_id': str(result.get('peak_id') or uuid.uuid4().hex),
            'name': str(result.get('name') or self._next_manual_peak_name()),
            'name_custom': is_custom_peak_name(result),
            'shared_reference': bool(result.get('shared_reference', True)),
            'tau_s': float(result.get('tau_s')),
            'fwhm_decades': float(result.get('fwhm_decades', 0.35)),
            'height_ohm': float(result.get('height_ohm', 1.0)),
            'lock_center': bool(result.get('lock_center', False)),
            'lock_fwhm': bool(result.get('lock_fwhm', False)),
            'lock_height': bool(result.get('lock_height', False)),
            'enabled': True,
            'pending': True,
            # While this manual replacement is being edited, hide the old
            # fitted component so the preview is not drawn on top of it.
            'replaces_component_index': int(result.get('component_index', -1)),
        }

    @staticmethod
    def _manual_spec_index_for_result(specs, result):
        """Find the manual constraint that owns an existing fitted result."""
        result_id = str(result.get('peak_id') or '')
        if result_id:
            for index, spec in enumerate(specs):
                if str(spec.get('peak_id') or '') == result_id:
                    return index

        # Compatibility for older projects whose fitted results had no ID.
        result_name = str(result.get('name') or '').strip()
        try:
            result_tau = float(result.get('tau_s'))
        except (TypeError, ValueError):
            result_tau = float('nan')
        for index, spec in enumerate(specs):
            if str(spec.get('name') or '').strip() != result_name:
                continue
            try:
                spec_tau = float(spec.get('tau_s'))
            except (TypeError, ValueError):
                continue
            if np.isfinite(result_tau) and np.isclose(
                spec_tau, result_tau, rtol=1e-6, atol=0.0
            ):
                return index
        return None

    @staticmethod
    def _peak_fit_settings_changed(original, updated):
        """Return True only when a numerical/constraint setting changed."""
        for key in ('tau_s', 'fwhm_decades', 'height_ohm'):
            try:
                left = float(original.get(key))
                right = float(updated.get(key))
            except (TypeError, ValueError):
                return True
            if not np.isclose(left, right, rtol=1e-10, atol=1e-14, equal_nan=True):
                return True
        for key in ('lock_center', 'lock_fwhm', 'lock_height', 'enabled'):
            if bool(original.get(key, key == 'enabled')) != bool(
                updated.get(key, key == 'enabled')
            ):
                return True
        return False

    def _apply_peak_name_only_edit(self, reference, specs, original_index, new_name):
        """Rename a peak without touching its fitted component or parameters."""
        payload = reference.get('payload') or {}
        if payload.get('shared_reference', True):
            if self._rename_shared_peak(payload, new_name):
                self._refresh_peak_results_panel()
                self._update_peak_comparison_availability()
                self.plotting_callback('DRT_data')
            return
        peak_id = str(payload.get('peak_id') or '')
        results = list(getattr(self.data, 'peak_results', []) or [])
        result_index = None
        if reference.get('kind') == 'result':
            try:
                candidate = int(payload.get('component_index', -1))
            except (TypeError, ValueError):
                candidate = -1
            if 0 <= candidate < len(results):
                result_index = candidate
        if result_index is None and peak_id:
            result_index = next(
                (
                    index for index, result in enumerate(results)
                    if str(result.get('peak_id') or '') == peak_id
                ),
                None,
            )

        self._push_peak_undo(f'Rename {payload.get("name", "peak")}')
        if result_index is not None:
            results[result_index]['name'] = str(new_name)
            results[result_index]['name_custom'] = True
            self.data.peak_results = results
        if original_index is not None:
            specs[original_index]['name'] = str(new_name)
            specs[original_index]['name_custom'] = True
            # Name-only edits must preserve pending=False on an already fitted
            # manual constraint; otherwise the fitted peak becomes a preview.
            self.data.manual_peak_specs = specs
        elif peak_id:
            self._rename_manual_peak_spec(
                self.data,
                peak_id,
                new_name,
                old_name=payload.get('name'),
                tau_s=payload.get('tau_s'),
            )

        self._mark_project_dirty()
        self._refresh_peak_results_panel()
        self._update_peak_comparison_availability()
        self.plotting_callback('DRT_data')

    def _open_peak_settings_dialog(self, tau_s=None, reference=None):
        if self.data is None:
            return
        specs = self._manual_peak_specs_for_entry()
        original_spec = None
        original_index = None
        if reference is not None and reference.get('kind') == 'manual':
            payload = reference.get('payload') or {}
            peak_id = str(payload.get('peak_id') or '')
            for index, spec in enumerate(specs):
                if str(spec.get('peak_id') or '') == peak_id:
                    original_index = index
                    original_spec = dict(spec)
                    break
        elif reference is not None and reference.get('kind') == 'result':
            result = reference.get('payload') or {}
            original_index = self._manual_spec_index_for_result(specs, result)
            if original_index is None:
                original_spec = self._peak_spec_from_result(result)
            else:
                # This is an edit of the constraint that produced the fitted
                # component, not a request to add a second peak with its name.
                original_spec = dict(specs[original_index])
                original_spec.update({
                    'tau_s': float(result.get('tau_s', original_spec.get('tau_s'))),
                    'fwhm_decades': float(
                        result.get('fwhm_decades', original_spec.get('fwhm_decades', 0.35))
                    ),
                    'height_ohm': float(
                        result.get('height_ohm', original_spec.get('height_ohm', 1.0))
                    ),
                    'pending': True,
                    'replaces_component_index': int(result.get('component_index', -1)),
                })
        else:
            tau_s = float(tau_s)
            original_spec = {
                'peak_id': uuid.uuid4().hex,
                'name': self._next_manual_peak_name(),
                'tau_s': tau_s,
                'fwhm_decades': 0.35,
                'height_ohm': self._peak_curve_height_at_tau(self.data, tau_s),
                'lock_center': False,
                'lock_fwhm': False,
                'lock_height': False,
                'enabled': True,
                'pending': True,
            }

        dialog = PeakSettingsDialog(self, original_spec, editing=(reference is not None))
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        updated = dialog.peak_spec()
        updated.setdefault('peak_id', str(original_spec.get('peak_id') or uuid.uuid4().hex))
        new_name = str(updated.get('name', '')).strip()
        target_component = int(updated.get('replaces_component_index', -1))
        duplicate_spec = any(
            index != original_index
            and str(spec.get('name', '')).strip() == new_name
            for index, spec in enumerate(specs)
        )
        duplicate_result = any(
            index != target_component
            and str(result.get('name', '')).strip() == new_name
            for index, result in enumerate(list(getattr(self.data, 'peak_results', []) or []))
        )
        if duplicate_spec or duplicate_result:
            QtWidgets.QMessageBox.warning(
                self, 'Peak Settings', 'Peak names must be unique within a file.'
            )
            return

        settings_changed = (
            bool(dialog.fit_settings_edited())
            if hasattr(dialog, 'fit_settings_edited')
            else self._peak_fit_settings_changed(original_spec, updated)
        )
        name_changed = str(original_spec.get('name', '')).strip() != new_name
        rename_targets = {}
        if name_changed and updated.get('shared_reference', True) and reference is not None:
            rename_targets = self._shared_rename_targets(original_spec, new_name)
            if rename_targets is None:
                return
        if reference is not None and not settings_changed:
            sharing_changed = bool(original_spec.get('shared_reference', True)) != bool(updated.get('shared_reference', True))
            if sharing_changed or name_changed:
                self._push_peak_undo('Edit peak settings', keys=list(set(rename_targets) | {self.current_file_key}))
                if original_index is not None:
                    specs[original_index]['shared_reference'] = updated.get('shared_reference', True)
                    if name_changed:
                        specs[original_index].update(name=new_name, name_custom=True)
                for result in getattr(self.data, 'peak_results', []) or []:
                    if str(result.get('peak_id')) == str(updated.get('peak_id')):
                        result['shared_reference'] = updated.get('shared_reference', True)
                        if name_changed:
                            result.update(name=new_name, name_custom=True)
                for items in rename_targets.values():
                    for item in items:
                        item.update(name=new_name, name_custom=True)
                self._mark_project_dirty()
                self._refresh_peak_results_panel()
                self._update_peak_comparison_availability()
                self.plotting_callback('DRT_data')
            return

        action_name = 'Add peak' if reference is None else 'Edit peak'
        self._push_peak_undo(action_name, keys=list(set(rename_targets) | {self.current_file_key}))
        for items in rename_targets.values():
            for item in items:
                item.update(name=new_name, name_custom=True)
        if original_index is None:
            specs.append(updated)
            if reference is not None and reference.get('kind') == 'result':
                self._remove_fitted_peak_by_index(
                    self.data,
                    updated.get('replaces_component_index', -1),
                )
        else:
            specs[original_index] = updated
            # Remove the exact component being edited. Index matching also
            # works for legacy projects created before stable peak IDs.
            self._remove_fitted_peak_by_index(
                self.data,
                updated.get('replaces_component_index', -1),
            )

        self.data.manual_peak_specs = specs
        self.data.peak_analysis_complete = False
        key = getattr(self, 'current_file_key', None)
        if key in self.file_meta:
            meta = dict(self.file_meta.get(key) or {})
            meta['peak_analyzed'] = False
            meta.pop('peak_signature', None)
            self.file_meta[key] = meta
        self._mark_project_dirty()
        self.plotting_callback('DRT_data')

    def _delete_peak_reference(self, reference):
        """Delete the peak targeted by its card/curve; Ctrl+Z restores it."""
        if self.data is None or reference is None:
            return
        payload = reference.get('payload') or {}
        name = str(payload.get('name') or 'Peak')
        self._push_peak_undo(f'Delete {name}')

        peak_id = str(payload.get('peak_id') or '')
        specs = self._manual_peak_specs_for_entry()
        if peak_id:
            specs = [
                spec for spec in specs
                if str(spec.get('peak_id') or '') != peak_id
            ]
        elif reference.get('kind') == 'manual':
            payload_name = str(payload.get('name') or '')
            try:
                payload_tau = float(payload.get('tau_s'))
            except (TypeError, ValueError):
                payload_tau = float('nan')
            specs = [
                spec for spec in specs
                if not (
                    str(spec.get('name') or '') == payload_name
                    and np.isclose(
                        float(spec.get('tau_s', np.nan)),
                        payload_tau,
                        rtol=1e-10,
                        atol=0.0,
                        equal_nan=False,
                    )
                )
            ]
        self.data.manual_peak_specs = specs

        if reference.get('kind') == 'result':
            self._remove_fitted_peak_by_index(
                self.data,
                payload.get('component_index', -1),
            )
        elif peak_id:
            self._remove_fitted_peak_by_id(self.data, peak_id)

        remaining_results = list(getattr(self.data, 'peak_results', []) or [])
        result_ids = {str(item.get('peak_id') or '') for item in remaining_results}
        pending_count = sum(
            1 for spec in specs
            if bool(spec.get('enabled', True))
            and str(spec.get('peak_id') or '') not in result_ids
        )
        remaining_count = len(remaining_results) + pending_count
        if remaining_count > 0:
            value = str(remaining_count)
            choice = self.ui.peak_count_choice
            blocker = QtCore.QSignalBlocker(choice)
            try:
                if choice.findText(value) < 0:
                    choice.addItem(value)
                choice.setCurrentText(value)
            finally:
                del blocker
            self.data.peak_count_mode = value

        self.data.peak_analysis_complete = bool(remaining_results)
        key = getattr(self, 'current_file_key', None)
        if key in self.file_meta:
            meta = dict(self.file_meta.get(key) or {})
            meta['peak_analyzed'] = bool(remaining_results)
            meta.pop('peak_signature', None)
            self.file_meta[key] = meta
        self._mark_project_dirty()
        self._refresh_peak_results_panel()
        self._update_peak_comparison_availability()
        self.plotting_callback('DRT_data')
        self.statusBar().showMessage(
            f'Deleted {name}. Press Ctrl+Z to undo.',
            3500,
        )

    @staticmethod
    def _update_peak_fit_quality(entry):
        gamma = np.asarray(getattr(entry, 'gamma', []), dtype=float).reshape(-1)
        total = np.asarray(getattr(entry, 'gamma_fit_tot', []), dtype=float).reshape(-1)
        if gamma.size == 0 or total.size != gamma.size:
            return
        residual = gamma - total
        entry.peak_fit_rmse_ohm = float(np.sqrt(np.mean(np.square(residual))))
        centered = gamma - float(np.mean(gamma))
        denominator = float(np.sum(np.square(centered)))
        entry.peak_fit_r_squared = (
            float(1.0 - np.sum(np.square(residual)) / denominator)
            if denominator > np.finfo(float).eps else float('nan')
        )

    @classmethod
    def _remove_fitted_peak_by_id(cls, entry, peak_id):
        if entry is None or not peak_id:
            return
        results = list(getattr(entry, 'peak_results', []) or [])
        components = list(getattr(entry, 'peak_components', []) or [])
        remove_indices = [
            index for index, result in enumerate(results)
            if str(result.get('peak_id') or '') == str(peak_id)
        ]
        if not remove_indices:
            return
        remove = set(remove_indices)
        results = [result for index, result in enumerate(results) if index not in remove]
        components = [component for index, component in enumerate(components) if index not in remove]
        total_resistance = float(sum(max(0.0, float(item.get('resistance_ohm', 0.0))) for item in results))
        for index, result in enumerate(results):
            result['component_index'] = index
            result['fraction_percent'] = (
                100.0 * max(0.0, float(result.get('resistance_ohm', 0.0))) / total_resistance
                if total_resistance > 0 else 0.0
            )
        entry.peak_results = results
        entry.peak_components = components
        entry.N_peaks = len(results)
        entry.peak_total_resistance_ohm = total_resistance
        if components:
            entry.gamma_fit_tot = np.sum(np.vstack(components), axis=0)
            entry.out_gamma_fit = (
                np.asarray(entry.gamma_fit_tot, dtype=float)
                if str(getattr(entry, 'peak_method', 'separate')).lower() == 'combine'
                else components
            )
        else:
            entry.gamma_fit_tot = np.zeros_like(np.asarray(getattr(entry, 'gamma', []), dtype=float))
            entry.out_gamma_fit = []
        cls._update_peak_fit_quality(entry)

    @classmethod
    def _remove_fitted_peak_by_index(cls, entry, component_index):
        """Remove one fitted component before showing its edited preview."""
        try:
            index = int(component_index)
        except (TypeError, ValueError):
            return
        results = list(getattr(entry, 'peak_results', []) or []) if entry is not None else []
        if index < 0 or index >= len(results):
            return
        peak_id = str(results[index].get('peak_id') or '')
        if peak_id:
            cls._remove_fitted_peak_by_id(entry, peak_id)
            return

        components = list(getattr(entry, 'peak_components', []) or [])
        del results[index]
        if index < len(components):
            del components[index]
        total_resistance = float(sum(
            max(0.0, float(item.get('resistance_ohm', 0.0))) for item in results
        ))
        for result_index, result in enumerate(results):
            result['component_index'] = result_index
            result['fraction_percent'] = (
                100.0 * max(0.0, float(result.get('resistance_ohm', 0.0))) / total_resistance
                if total_resistance > 0 else 0.0
            )
        entry.peak_results = results
        entry.peak_components = components
        entry.N_peaks = len(results)
        entry.peak_total_resistance_ohm = total_resistance
        if components:
            entry.gamma_fit_tot = np.sum(np.vstack(components), axis=0)
            entry.out_gamma_fit = (
                np.asarray(entry.gamma_fit_tot, dtype=float)
                if str(getattr(entry, 'peak_method', 'separate')).lower() == 'combine'
                else components
            )
        else:
            entry.gamma_fit_tot = np.zeros_like(
                np.asarray(getattr(entry, 'gamma', []), dtype=float)
            )
            entry.out_gamma_fit = []
        cls._update_peak_fit_quality(entry)

    @staticmethod
    def _rename_manual_peak_spec(entry, peak_id, new_name, old_name=None, tau_s=None):
        if entry is None:
            return
        specs = [dict(item) for item in list(getattr(entry, 'manual_peak_specs', []) or [])]
        changed = False
        for spec in specs:
            id_match = bool(peak_id) and str(spec.get('peak_id') or '') == str(peak_id)
            legacy_match = False
            if not id_match and old_name is not None and tau_s is not None:
                try:
                    legacy_match = (
                        str(spec.get('name') or '') == str(old_name)
                        and np.isclose(
                            float(spec.get('tau_s')),
                            float(tau_s),
                            rtol=1e-6,
                            atol=0.0,
                        )
                    )
                except (TypeError, ValueError):
                    legacy_match = False
            if id_match or legacy_match:
                spec['name'] = str(new_name)
                spec['name_custom'] = True
                changed = True
        if changed:
            entry.manual_peak_specs = specs

    def peak_analysis_run_callback(self):
        """Backward-compatible alias for Peak One."""
        self.peak_selected_callback()

    def peak_selected_callback(self):
        key = getattr(self, 'current_file_key', None)
        if key is None or key not in self.data_store:
            QtWidgets.QMessageBox.information(self, 'Peak Analysis', 'Select an EIS file first.')
            return
        self._start_peak_tasks([key], skip_completed=False)

    def peak_all_callback(self):
        keys = self._get_file_keys_in_ui_order()
        if not keys:
            QtWidgets.QMessageBox.information(self, 'Peak Analysis', 'Import EIS data first.')
            return
        self._start_peak_tasks(keys, skip_completed=True)

    def _start_peak_tasks(self, keys, skip_completed):
        if getattr(self, '_peak_active', False):
            self.statusBar().showMessage('Peak Analysis is already running.', 2000)
            return
        if getattr(self, '_fit_all_active', False):
            QtWidgets.QMessageBox.information(
                self, 'Peak Analysis', 'Wait for Fit All to finish before running Peak Analysis.'
            )
            return

        try:
            params = self._build_peak_params()
            from ..services.peak_results import collect_reference_peaks
            ordered_keys = [self.current_file_key] + [key for key in self.data_store if key != self.current_file_key]
            params['reference_peaks'] = collect_reference_peaks(
                [self.data_store[key] for key in ordered_keys if key in self.data_store]
            )
            params = self._resolve_peak_count_conflicts(keys, params)
            if params is None:
                return
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Peak Analysis', str(exc))
            return
        signature = self._peak_signature(params)

        tasks = []
        skipped = 0
        for key in keys:
            if key not in self.data_store:
                continue
            meta = dict(self.file_meta.get(key) or {})
            if skip_completed and meta.get('peak_analyzed') and meta.get('peak_signature') == signature:
                skipped += 1
                continue
            tasks.append((key, self.data_store[key]))

        if not tasks:
            self.statusBar().showMessage(f'Peak Analysis complete: 0 analyzed, {skipped} skipped', 2500)
            return

        self._peak_active = True
        self._peak_total = len(tasks)
        self._peak_pending = len(tasks)
        self._peak_done = 0
        self._peak_errors = 0
        self._peak_error_messages = []
        self._peak_skipped = skipped
        self._peak_process_note = ''
        self._set_peak_controls_enabled(False)

        try:
            info = self._peak_process_manager.start(tasks, params, signature)
            self._peak_worker_count = int(info.get('worker_count', 1) or 1)
            planned = int(info.get('initial_worker_count', self._peak_worker_count) or 1)
            if info.get('memory_limited_initial'):
                available = info.get('initial_available_commit_gib')
                suffix = f', {float(available):.1f} GiB commit available' if available is not None else ''
                self._peak_process_note = f'memory-safe start {planned}→{self._peak_worker_count}{suffix}'
            self._peak_poll_timer.start()
            self._update_peak_progress_status()
        except Exception as exc:
            self._peak_active = False
            self._peak_pending = 0
            self._set_peak_controls_enabled(True)
            self._shutdown_peak_process_pool(cancel=True, terminate=True)
            QtWidgets.QMessageBox.warning(self, 'Peak Analysis failed to start', str(exc))

    def _set_peak_controls_enabled(self, enabled):
        for name in (
            'peak_decon_button', 'peak_all_button', 'peak_method_choice', 'peak_count_choice',
            'fit_one_button', 'fit_all_button',
        ):
            widget = getattr(self.ui, name, None)
            if widget is not None:
                widget.setEnabled(bool(enabled))

    def _update_peak_progress_status(self):
        total = int(getattr(self, '_peak_total', 0) or 0)
        done = int(getattr(self, '_peak_done', 0) or 0)
        errors = int(getattr(self, '_peak_errors', 0) or 0)
        completed = min(total, done + errors)
        remaining = max(0, total - completed)
        percent = int(round(100.0 * completed / total)) if total else 100
        note = str(getattr(self, '_peak_process_note', '') or '')
        suffix = f' | {note}' if note else ''
        self.statusBar().showMessage(
            f'Peak Analysis: {completed}/{total} completed ({percent}%) | '
            f'{remaining} remaining | {int(getattr(self, "_peak_worker_count", 0) or 0)} processes | '
            f'{errors} errors | {int(getattr(self, "_peak_skipped", 0) or 0)} skipped{suffix}'
        )

    def _poll_peak_processes(self):
        if not getattr(self, '_peak_active', False):
            self._peak_poll_timer.stop()
            return
        try:
            batch = self._peak_process_manager.poll()
        except Exception as exc:
            self._finish_peak_batch_with_error(str(exc))
            return

        retry = batch.get('retry')
        scale = batch.get('scale')
        if retry:
            self._peak_worker_count = int(retry.get('to_workers', 1) or 1)
            self._peak_process_note = (
                f'resource fallback {retry.get("from_workers", "?")}→{retry.get("to_workers", "?")}'
            )
        elif scale:
            self._peak_worker_count = int(scale.get('to_workers', self._peak_worker_count) or 1)
            cpu = scale.get('cpu_percent')
            cpu_text = f', CPU {float(cpu):.0f}%' if cpu is not None else ''
            self._peak_process_note = (
                f'auto scale {scale.get("from_workers", "?")}→{scale.get("to_workers", "?")}{cpu_text}'
            )
        else:
            self._peak_worker_count = int(batch.get('worker_count', self._peak_worker_count) or 1)

        # Normalize replacement characters left by earlier Windows code-page
        # conversions in status-only text.
        self._peak_process_note = str(self._peak_process_note).replace(chr(0xfffd) * 2, '->')

        for key, entry, signature in batch.get('results', []):
            self._store_peak_result(key, entry, signature)
        for key, message in batch.get('errors', []):
            clean_message = self._clean_peak_error_message(message)
            self._peak_errors += 1
            self._peak_pending = max(0, self._peak_pending - 1)
            self._peak_error_messages.append((key, clean_message))
            self.statusBar().showMessage(
                f'Peak Analysis failed: {self._display_name_for_key(key)} - {clean_message}'
            )

        self._update_peak_progress_status()
        if batch.get('done') and self._peak_pending <= 0:
            self._finish_peak_batch()

    def _store_peak_result(self, key, entry, signature):
        self.data_store[key] = entry
        if key == self.current_file_key:
            self.data = entry
        meta = dict(self.file_meta.get(key) or {})
        meta.update({
            'fitted': True,
            'peak_analyzed': True,
            'peak_signature': signature,
        })
        meta.setdefault('display_name', os.path.basename(key))
        self.file_meta[key] = meta
        self._update_file_status(key, fitted=True)
        self._peak_done += 1
        self._peak_pending = max(0, self._peak_pending - 1)
        self._mark_project_dirty()
        if key == self.current_file_key:
            self._refresh_peak_results_panel()

    def _finish_peak_batch(self):
        self._peak_poll_timer.stop()
        self._peak_active = False
        self._set_peak_controls_enabled(True)
        self._shutdown_peak_process_pool(cancel=False, terminate=False)
        self._update_peak_comparison_availability()
        if self.current_file_key in self.data_store:
            self._refresh_peak_results_panel()
            self.plotting_callback('DRT_data')
        self.statusBar().showMessage(
            f'Peak Analysis complete: {self._peak_done}/{self._peak_total} analyzed, '
            f'{self._peak_errors} errors, {self._peak_skipped} skipped',
            4000,
        )
        if self._peak_error_messages:
            details = '\n'.join(
                f'{self._display_name_for_key(key)}: {message}'
                for key, message in self._peak_error_messages[:6]
            )
            remaining = len(self._peak_error_messages) - 6
            if remaining > 0:
                details += f'\n... and {remaining} more error(s).'
            QtWidgets.QMessageBox.warning(
                self,
                'Peak Analysis completed with errors',
                details,
            )

    def _finish_peak_batch_with_error(self, message):
        remaining = int(getattr(self, '_peak_pending', 0) or 0)
        self._peak_errors += remaining
        self._peak_pending = 0
        self._shutdown_peak_process_pool(cancel=True, terminate=True)
        self._peak_active = False
        self._set_peak_controls_enabled(True)
        QtWidgets.QMessageBox.warning(
            self,
            'Peak Analysis failed',
            self._clean_peak_error_message(message),
        )

    def _shutdown_peak_process_pool(self, cancel=False, terminate=False):
        try:
            self._peak_poll_timer.stop()
        except Exception:
            pass
        try:
            self._peak_process_manager.shutdown(cancel=cancel, terminate=terminate)
        except Exception:
            pass
        self._peak_worker_count = 0

    def _refresh_peak_results_panel(self):
        table = getattr(self.ui, 'peak_results_table', None)
        frame = getattr(self.ui, 'peak_results_frame', None)
        if table is None or frame is None:
            return
        results = list(getattr(self.data, 'peak_results', []) or []) if self.data is not None else []
        self._updating_peak_table = True
        table.blockSignals(True)
        try:
            table.setRowCount(len(results))
            for row, result in enumerate(results):
                values = (
                    str(result.get('name', f'Peak {row + 1}')),
                    f'{float(result.get("tau_s", np.nan)):.6g}',
                    f'{float(result.get("frequency_hz", np.nan)):.6g}',
                    f'{float(result.get("resistance_ohm", np.nan)):.6g}',
                    f'{float(result.get("fraction_percent", np.nan)):.3f}',
                    f'{float(result.get("fwhm_decades", np.nan)):.4g}',
                )
                for column, value in enumerate(values):
                    item = QtWidgets.QTableWidgetItem(value)
                    if column == 0:
                        item.setData(QtCore.Qt.UserRole, values[0])
                    else:
                        item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                        item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    table.setItem(row, column, item)
        finally:
            table.blockSignals(False)
            self._updating_peak_table = False
        # Results are presented as annotations beside the fitted peaks. Keep
        # this compatibility table populated for project/test compatibility,
        # but never occupy space in the settings sidebar.
        frame.hide()
        table.setToolTip('Double-click a peak name to rename it.')
        frame.updateGeometry()

    def _shared_rename_targets(self, payload, new_name):
        """Resolve one corresponding peak per file and validate before writing."""
        targets = {}
        peak_id = str(payload.get('peak_id') or '')
        center = float(payload['tau_s'])
        for key, entry in self.data_store.items():
            items = list(getattr(entry, 'peak_results', []) or []) + list(
                getattr(entry, 'manual_peak_specs', []) or [])
            eligible = [item for item in items if item.get('shared_reference', True)]
            matches = [item for item in eligible if peak_id and item.get('peak_id') == peak_id]
            if not matches:
                nearby = [item for item in eligible if float(item.get('tau_s', 0)) > 0
                          and abs(math.log10(float(item['tau_s']) / center)) <= .5]
                if nearby:
                    nearest = min(nearby, key=lambda item: abs(math.log10(float(item['tau_s']) / center)))
                    local_id = nearest.get('peak_id')
                    matches = [item for item in eligible if
                               (local_id and item.get('peak_id') == local_id) or
                               (item.get('name') == nearest.get('name') and
                                np.isclose(float(item.get('tau_s', 0)), float(nearest['tau_s']), rtol=1e-6, atol=0))]
            if not matches:
                continue
            if any(item.get('name') == new_name and all(item is not match for match in matches)
                   for item in items):
                QtWidgets.QMessageBox.warning(self, 'Rename Peak',
                    f'Cannot rename: another peak in {os.path.basename(str(key))} is already named "{new_name}".')
                return None
            targets[key] = matches
        return targets

    def _rename_shared_peak(self, payload, new_name):
        targets = self._shared_rename_targets(payload, new_name)
        if targets is None:
            return False
        self._push_peak_undo(f'Rename {payload.get("name", "peak")}', keys=list(targets))
        for items in targets.values():
            for item in items:
                item.update(name=new_name, name_custom=True)
        self._mark_project_dirty()
        return True

    def _peak_name_scope(self, old_name, new_name):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle('Rename Peak')
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setText(f'Rename “{old_name}” to “{new_name}”?')
        box.setText(f'Rename "{old_name}" to "{new_name}"?')
        one = box.addButton('This Peak', QtWidgets.QMessageBox.AcceptRole)
        all_matching = box.addButton('All Matching Peaks', QtWidgets.QMessageBox.ActionRole)
        cancel = box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(one)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is one:
            return 'one'
        if clicked is all_matching:
            return 'all'
        if clicked is cancel:
            return 'cancel'
        return 'cancel'

    def _on_peak_result_item_changed(self, item):
        if self._updating_peak_table or item is None or item.column() != 0 or self.data is None:
            return
        results = list(getattr(self.data, 'peak_results', []) or [])
        row = item.row()
        if row < 0 or row >= len(results):
            return
        old_name = str(item.data(QtCore.Qt.UserRole) or results[row].get('name', '')).strip()
        peak_id = str(results[row].get('peak_id') or '')
        new_name = str(item.text() or '').strip()
        if not new_name or new_name == old_name:
            table = self.ui.peak_results_table
            table.blockSignals(True)
            item.setText(old_name)
            table.blockSignals(False)
            return
        if any(index != row and str(result.get('name', '')) == new_name for index, result in enumerate(results)):
            QtWidgets.QMessageBox.warning(self, 'Rename Peak', 'Peak names must be unique within a file.')
            table = self.ui.peak_results_table
            table.blockSignals(True)
            item.setText(old_name)
            table.blockSignals(False)
            return

        if results[row].get('shared_reference', True):
            accepted = self._rename_shared_peak(results[row], new_name)
            table = self.ui.peak_results_table
            table.blockSignals(True)
            item.setText(new_name if accepted else old_name)
            item.setData(QtCore.Qt.UserRole, new_name if accepted else old_name)
            table.blockSignals(False)
            if accepted:
                self._update_peak_comparison_availability()
                QtCore.QTimer.singleShot(0, lambda: self._rename_peak_in_current_plot(old_name, new_name))
            return
        scope = self._peak_name_scope(old_name, new_name)
        if scope == 'cancel':
            table = self.ui.peak_results_table
            table.blockSignals(True)
            item.setText(old_name)
            table.blockSignals(False)
            return
        self._push_peak_undo(
            f'Rename {old_name}',
            keys=list(self.data_store) if scope == 'all' else None,
        )
        if scope == 'all':
            for entry in self.data_store.values():
                for result in list(getattr(entry, 'peak_results', []) or []):
                    if str(result.get('name', '')) == old_name:
                        result['name'] = new_name
                        result['name_custom'] = True
                for spec in list(getattr(entry, 'manual_peak_specs', []) or []):
                    if str(spec.get('name', '')) == old_name:
                        spec['name'] = new_name
                        spec['name_custom'] = True
        else:
            results[row]['name'] = new_name
            results[row]['name_custom'] = True
            self.data.peak_results = results
            self._rename_manual_peak_spec(
                self.data,
                peak_id,
                new_name,
                old_name=old_name,
                tau_s=results[row].get('tau_s'),
            )

        self._mark_project_dirty()
        self._update_peak_comparison_availability()

        def _finish_item_rename():
            table = self.ui.peak_results_table
            table.blockSignals(True)
            try:
                item.setData(QtCore.Qt.UserRole, new_name)
            finally:
                table.blockSignals(False)
            self._rename_peak_in_current_plot(old_name, new_name)

        # Changing another item role while handling ``itemChanged`` recursively
        # re-enters Qt's model signal. Finish the bookkeeping after it returns.
        QtCore.QTimer.singleShot(0, _finish_item_rename)

    def _rename_peak_in_current_plot(self, old_name, new_name):
        """Redraw from the data model so artist IDs and cards stay synchronized."""
        canvas = getattr(self, '_current_canvas', None)
        if canvas is None or self.current_plot_option not in ('DRT_data', 'Peak_comparison'):
            return
        self.plotting_callback(self.current_plot_option)

    def _on_peak_annotation_pick(self, event):
        """Rename a peak by double-clicking its annotation in the DRT plot."""
        mouse_event = getattr(event, 'mouseevent', None)
        if mouse_event is None or not bool(getattr(mouse_event, 'dblclick', False)):
            return
        self._cancel_peak_label_drag()
        artist = getattr(event, 'artist', None)
        canvas = getattr(self, '_current_canvas', None)
        if canvas is not None and hasattr(mouse_event, 'x') and hasattr(canvas, 'peak_card_at_event'):
            if artist not in canvas._peak_cards():
                return
            top_card = canvas.peak_card_at_event(mouse_event)
            if top_card is not None and artist is not top_card:
                return
        gid = str(getattr(artist, 'get_gid', lambda: '')() or '')
        prefix = 'peak-result:'
        if not gid.startswith(prefix) or self.data is None:
            return
        try:
            row = int(gid[len(prefix):])
        except ValueError:
            return

        results = list(getattr(self.data, 'peak_results', []) or [])
        if row < 0 or row >= len(results):
            return
        old_name = str(results[row].get('name', f'Peak {row + 1}'))
        peak_id = str(results[row].get('peak_id') or '')
        new_name, accepted = QtWidgets.QInputDialog.getText(
            self,
            'Rename Peak',
            'Peak name:',
            QtWidgets.QLineEdit.Normal,
            old_name,
        )
        if not accepted:
            return
        new_name = str(new_name or '').strip()
        if not new_name or new_name == old_name:
            return
        if any(
            index != row and str(result.get('name', '')) == new_name
            for index, result in enumerate(results)
        ):
            QtWidgets.QMessageBox.warning(
                self, 'Rename Peak', 'Peak names must be unique within a file.'
            )
            return

        if results[row].get('shared_reference', True):
            if self._rename_shared_peak(results[row], new_name):
                self._refresh_peak_results_panel()
                self._rename_peak_in_current_plot(old_name, new_name)
            return
        scope = self._peak_name_scope(old_name, new_name)
        if scope == 'cancel':
            return
        self._push_peak_undo(
            f'Rename {old_name}',
            keys=list(self.data_store) if scope == 'all' else None,
        )
        if scope == 'all':
            for entry in self.data_store.values():
                for result in list(getattr(entry, 'peak_results', []) or []):
                    if str(result.get('name', '')) == old_name:
                        result['name'] = new_name
                        result['name_custom'] = True
                for spec in list(getattr(entry, 'manual_peak_specs', []) or []):
                    if str(spec.get('name', '')) == old_name:
                        spec['name'] = new_name
                        spec['name_custom'] = True
        else:
            results[row]['name'] = new_name
            results[row]['name_custom'] = True
            self.data.peak_results = results
            self._rename_manual_peak_spec(
                self.data,
                peak_id,
                new_name,
                old_name=old_name,
                tau_s=results[row].get('tau_s'),
            )

        self._mark_project_dirty()
        self._refresh_peak_results_panel()
        self._rename_peak_in_current_plot(old_name, new_name)

    def _peak_analyzed_keys(self):
        return [
            key for key in self._get_file_keys_in_ui_order()
            if key in self.data_store and list(getattr(self.data_store[key], 'peak_results', []) or [])
        ]

    def _update_peak_comparison_availability(self):
        available = len(self._peak_analyzed_keys()) >= 2
        button = getattr(self, '_top_tab_buttons_by_name', {}).get('Peak Comparison')
        if button is not None:
            button.setVisible(available)
        if not available and self.current_plot_option == 'Peak_comparison':
            self.plotting_callback('DRT_data')

    def _on_peak_comparison_button_press(self, event):
        """Open display settings from the Peak Comparison plot."""
        if getattr(event, 'button', None) == 3:
            self._show_peak_comparison_context_menu()

    def _show_peak_comparison_context_menu(self):
        menu = QtWidgets.QMenu(self)
        settings_action = menu.addAction('Setting')
        settings_action.triggered.connect(self._open_peak_comparison_settings)
        menu.exec_(QtGui.QCursor.pos())

    def _open_peak_comparison_settings(self):
        """Configure an optional manual y-axis range for Peak Comparison."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Peak Comparison settings')
        form = QtWidgets.QFormLayout(dialog)
        ymin_edit = QtWidgets.QLineEdit(dialog)
        ymax_edit = QtWidgets.QLineEdit(dialog)
        settings = getattr(self, 'peak_comp_settings', {}) or {}
        if settings.get('ymin') is not None:
            ymin_edit.setText(str(settings['ymin']))
        if settings.get('ymax') is not None:
            ymax_edit.setText(str(settings['ymax']))
        ymin_edit.setPlaceholderText('Auto')
        ymax_edit.setPlaceholderText('Auto')
        form.addRow('Y min', ymin_edit)
        form.addRow('Y max', ymax_edit)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        form.addRow(buttons)

        def _apply():
            try:
                ymin = float(ymin_edit.text()) if ymin_edit.text().strip() else None
                ymax = float(ymax_edit.text()) if ymax_edit.text().strip() else None
                if ymin is not None and ymax is not None and ymin >= ymax:
                    raise ValueError('Y min must be smaller than Y max.')
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, 'Invalid settings', str(exc))
                return
            self.peak_comp_settings = {'ymin': ymin, 'ymax': ymax}
            self._mark_project_dirty()
            dialog.accept()

        buttons.accepted.connect(_apply)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.plotting_callback('Peak_comparison')

    def _on_peak_comparison_motion(self, event):
        """Show file, peak name, and resistance for the nearest plotted point."""
        canvas = getattr(self, '_peak_comp_canvas', None)
        if canvas is None or getattr(event, 'inaxes', None) is not canvas.axes:
            self._peak_comp_hover_last = None
            QtWidgets.QToolTip.hideText()
            return
        ex, ey = getattr(event, 'x', None), getattr(event, 'y', None)
        if ex is None or ey is None:
            return

        best = None
        for line in list(getattr(canvas, '_peak_comparison_lines', []) or []):
            xdata = np.asarray(line.get_xdata(), dtype=float)
            ydata = np.asarray(line.get_ydata(), dtype=float)
            valid = np.isfinite(xdata) & np.isfinite(ydata)
            if not np.any(valid):
                continue
            valid_indices = np.flatnonzero(valid)
            points = canvas.axes.transData.transform(
                np.column_stack([xdata[valid], ydata[valid]])
            )
            distances = np.square(points[:, 0] - ex) + np.square(points[:, 1] - ey)
            local_index = int(np.argmin(distances))
            candidate = (float(distances[local_index]), line, int(valid_indices[local_index]))
            if best is None or candidate[0] < best[0]:
                best = candidate

        if best is None or best[0] > 10.0 ** 2:
            if self._peak_comp_hover_last is not None:
                self._peak_comp_hover_last = None
                QtWidgets.QToolTip.hideText()
            return

        _, line, index = best
        peak_name = str(line.get_gid() or line.get_label())
        labels = list(getattr(canvas, '_peak_comparison_labels', []) or [])
        file_name = labels[index] if index < len(labels) else f'File {index + 1}'
        resistance = float(line.get_ydata()[index])
        tag = (peak_name, index)
        if self._peak_comp_hover_last == tag:
            return
        self._peak_comp_hover_last = tag
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(),
            f'File: {file_name}\nPeak: {peak_name}\nResistance: {resistance:.6g} ohm',
            self,
        )

    def _plot_peak_comparison(self):
        keys = self._peak_analyzed_keys()
        if len(keys) < 2:
            self._update_peak_comparison_availability()
            return

        names = []
        for key in keys:
            for result in self.data_store[key].peak_results:
                name = str(result.get('name', ''))
                if name and name not in names:
                    names.append(name)

        series = {}
        for name in names:
            values = []
            for key in keys:
                match = next(
                    (result for result in self.data_store[key].peak_results if result.get('name') == name),
                    None,
                )
                values.append(float(match['resistance_ohm']) if match is not None else np.nan)
            series[name] = values

        labels = [self._display_name_for_key(key) for key in keys]
        fig = Figure_Canvas()
        settings = getattr(self, 'peak_comp_settings', {}) or {}
        y_lim = (settings.get('ymin'), settings.get('ymax'))
        fig.Peak_comparison(labels, series, y_lim=y_lim)
        self._peak_comp_canvas = fig
        self._peak_comp_hover_last = None
        fig.mpl_connect('motion_notify_event', self._on_peak_comparison_motion)
        fig.mpl_connect('button_press_event', self._on_peak_comparison_button_press)
        self._show_canvas_in_plot_panel(fig)
        self.ui.plot_panel.show()
