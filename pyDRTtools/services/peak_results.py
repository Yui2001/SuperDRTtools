# -*- coding: utf-8 -*-
"""Peak-analysis orchestration and user-facing result extraction."""

from __future__ import annotations

import copy
import math
import uuid

import numpy as np
from scipy.signal import find_peaks, savgol_filter


DEFAULT_MAX_AUTO_PEAKS = 12


def collect_reference_peaks(entries):
    """Snapshot references, preferring the first (current) file and local edits."""
    references = []
    for entry in entries:
        previous_references = list(references)
        specs = list(getattr(entry, 'manual_peak_specs', []) or [])
        replaced = {str(item.get('peak_id')) for item in specs}
        candidates = specs + [item for item in getattr(entry, 'peak_results', []) or []
                              if str(item.get('peak_id')) not in replaced]
        for item in candidates:
            if not item.get('enabled', True) or not item.get('shared_reference', True):
                continue
            tau = float(item.get('tau_s', 0))
            if not np.isfinite(tau) or tau <= 0:
                continue
            if any(abs(math.log10(tau / other['tau_s'])) < 0.5 for other in previous_references):
                continue
            references.append({key: item[key] for key in (
                'peak_id', 'name', 'name_custom', 'tau_s', 'fwhm_decades'
            ) if key in item})
    return references


def reference_specs_for_entry(entry, references, target_total=None):
    """Use nearby reference seeds without copying source locks or amplitudes."""
    specs = copy.deepcopy(list(getattr(entry, 'manual_peak_specs', []) or []))
    tau = np.asarray(entry.out_tau_vec, dtype=float)
    gamma = np.asarray(entry.gamma, dtype=float)
    valid = np.isfinite(tau) & (tau > 0) & np.isfinite(gamma)
    if not np.any(valid):
        return specs
    order = np.argsort(tau[valid])
    x, y = np.log10(tau[valid][order]), gamma[valid][order]
    local_specs = list(specs)
    for reference in references:
        center = math.log10(float(reference['tau_s']))
        if center < x[0] or center > x[-1]:
            continue
        # Disabled local specs also override an incoming reference.
        if any(abs(math.log10(float(item['tau_s'])) - center) < 0.5 for item in local_specs):
            continue
        if target_total is not None and sum(item.get('enabled', True) for item in specs) >= target_total:
            break
        spec = dict(reference)
        spec.update(source='reference', shared_reference=True, enabled=True,
                    lock_center=False, lock_fwhm=False, lock_height=False,
                    height_ohm=max(0.0, float(np.interp(center, x, y))))
        specs.append(spec)
    return specs


def estimate_peak_count(entry, max_peaks=DEFAULT_MAX_AUTO_PEAKS):
    """Estimate a stable peak count from an existing DRT curve."""
    gamma = np.asarray(getattr(entry, 'gamma', []), dtype=float).reshape(-1)
    if gamma.size < 3 or not np.any(np.isfinite(gamma)):
        return max(1, int(max_peaks))

    gamma = np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)
    window = max(5, (gamma.size // 25) | 1)
    window = min(window, gamma.size if gamma.size % 2 else gamma.size - 1)
    if window >= 5:
        smooth = savgol_filter(gamma, window_length=window, polyorder=2, mode='interp')
    else:
        smooth = gamma

    amplitude = max(0.0, float(np.max(smooth) - np.min(smooth)))
    noise = 1.4826 * float(np.median(np.abs(gamma - smooth)))
    prominence = max(0.012 * amplitude, 2.0 * noise, np.finfo(float).eps)
    height = max(0.0, float(np.min(smooth) + 0.005 * amplitude))
    distance = max(2, gamma.size // 80)
    indices, _ = find_peaks(smooth, height=height, prominence=prominence, distance=distance)
    return max(1, min(int(max_peaks), int(indices.size or 1)))


def _component_metrics(tau, component):
    tau = np.asarray(tau, dtype=float).reshape(-1)
    component = np.asarray(component, dtype=float).reshape(-1)
    if tau.size != component.size or tau.size == 0:
        raise ValueError('Peak component and relaxation-time vectors do not match.')

    valid = np.isfinite(tau) & (tau > 0) & np.isfinite(component)
    if not np.any(valid):
        raise ValueError('Peak component contains no finite data.')
    tau = tau[valid]
    component = component[valid]
    order = np.argsort(tau)
    tau = tau[order]
    component = component[order]

    peak_index = int(np.argmax(component))
    tau_peak = float(tau[peak_index])
    height = float(component[peak_index])
    resistance = float(np.trapz(component, x=np.log(tau)))

    half = 0.5 * height
    above = np.flatnonzero(component >= half)
    if above.size >= 2:
        fwhm_decades = float(np.log10(tau[above[-1]] / tau[above[0]]))
    else:
        fwhm_decades = float('nan')

    return {
        'tau_s': tau_peak,
        'frequency_hz': float(1.0 / (2.0 * math.pi * tau_peak)),
        'height_ohm': height,
        'resistance_ohm': resistance,
        'fwhm_decades': fwhm_decades,
    }


def attach_peak_results(
    entry,
    components,
    peak_method='separate',
    count_mode='Auto',
    descriptors=None,
):
    """Sort fitted components and attach serializable peak information."""
    tau = np.asarray(entry.out_tau_vec, dtype=float).reshape(-1)
    component_arrays = [np.asarray(component, dtype=float).reshape(-1) for component in components]
    descriptors = [dict(item) for item in list(descriptors or [{} for _ in component_arrays])]
    if len(descriptors) < len(component_arrays):
        descriptors.extend({} for _ in range(len(component_arrays) - len(descriptors)))

    metrics = [_component_metrics(tau, component) for component in component_arrays]
    order = sorted(range(len(metrics)), key=lambda index: metrics[index]['tau_s'])
    component_arrays = [component_arrays[index] for index in order]
    metrics = [metrics[index] for index in order]
    descriptors = [descriptors[index] for index in order]

    total_resistance = float(sum(max(0.0, item['resistance_ohm']) for item in metrics))
    from ..algorithms.peak_analysis import is_custom_peak_name
    results = []
    used_names = set()
    reserved_names = {str(item.get('name')) for item in descriptors if is_custom_peak_name(item)}
    for index, (item, descriptor) in enumerate(zip(metrics, descriptors)):
        result = dict(item)
        if descriptor.get('tau_s') is not None:
            result['tau_s'] = float(descriptor['tau_s'])
            result['frequency_hz'] = float(1.0 / (2.0 * math.pi * result['tau_s']))
        if descriptor.get('height_ohm') is not None:
            result['height_ohm'] = float(descriptor['height_ohm'])
        if descriptor.get('fwhm_decades') is not None:
            result['fwhm_decades'] = float(descriptor['fwhm_decades'])
        custom = is_custom_peak_name(descriptor)
        name = str(descriptor.get('name')) if custom else f'Peak {index + 1}'
        if not custom and (name in reserved_names or name in used_names):
            number = index + 1
            while f'Peak {number}' in reserved_names or f'Peak {number}' in used_names:
                number += 1
            name = f'Peak {number}'
        if name in used_names:
            base = name
            suffix = 2
            while f'{base} ({suffix})' in used_names:
                suffix += 1
            name = f'{base} ({suffix})'
        used_names.add(name)
        peak_id = str(descriptor.get('peak_id') or uuid.uuid4().hex)
        descriptor['peak_id'] = peak_id
        result.update({
            'name': name,
            'name_custom': custom,
            'shared_reference': bool(descriptor.get('shared_reference', True)),
            'component_index': index,
            'peak_id': peak_id,
            'source': str(descriptor.get('source') or 'auto'),
            'lock_center': bool(descriptor.get('lock_center', False)),
            'lock_fwhm': bool(descriptor.get('lock_fwhm', False)),
            'lock_height': bool(descriptor.get('lock_height', False)),
            'fraction_percent': (
                100.0 * max(0.0, item['resistance_ohm']) / total_resistance
                if total_resistance > 0 else 0.0
            ),
        })
        results.append(result)

    manual_specs = [dict(item) for item in getattr(entry, 'manual_peak_specs', []) or []
                    if not item.get('enabled', True)]
    for result, descriptor in zip(results, descriptors):
        if str(descriptor.get('source')) != 'manual':
            continue
        manual_specs.append({
            'peak_id': str(descriptor.get('peak_id') or result.get('peak_id') or ''),
            'name': str(result['name']),
            'name_custom': result['name_custom'],
            'shared_reference': result['shared_reference'],
            'tau_s': float(result['tau_s']),
            'fwhm_decades': float(result['fwhm_decades']),
            'height_ohm': float(result['height_ohm']),
            'lock_center': bool(descriptor.get('lock_center', False)),
            'lock_fwhm': bool(descriptor.get('lock_fwhm', False)),
            'lock_height': bool(descriptor.get('lock_height', False)),
            'enabled': True,
            'pending': False,
        })

    entry.N_peaks = len(results)
    entry.peak_components = component_arrays
    entry.peak_results = results
    entry.manual_peak_specs = manual_specs
    entry.peak_method = str(peak_method)
    entry.peak_count_mode = str(count_mode)
    entry.peak_analysis_complete = True
    entry.peak_total_resistance_ohm = total_resistance
    if str(peak_method).lower() == 'combine':
        entry.out_gamma_fit = np.asarray(entry.gamma_fit_tot, dtype=float)
    else:
        entry.out_gamma_fit = component_arrays
    return entry


def analyze_peak_entry(entry, params):
    """Run joint automatic/manual constrained peak fitting and attach results."""
    from ..algorithms.runs import simple_run
    from ..algorithms.peak_analysis import fit_constrained_gaussian_peaks

    params = dict(params or {})
    working = copy.deepcopy(entry)
    count_mode = str(params.get('peak_count', 'Auto'))

    simple_run(
        working,
        rbf_type=params['rbf_type'],
        data_used=params['data_used'],
        induct_used=params['induct_used'],
        der_used=params['der_used'],
        cv_type=params['cv_type'],
        reg_param=params['reg_param'],
        shape_control=params['shape_control'],
        coeff=params['coeff'],
    )

    manual_specs = list(getattr(working, 'manual_peak_specs', []) or [])
    if count_mode.lower() == 'auto':
        target_total = None
    else:
        # A numeric selection is an exact total count. Do not silently raise it
        # to accommodate stale/manual peaks; the fitting layer reports a clear
        # actionable error when too many enabled manual peaks exist.
        target_total = max(1, int(count_mode))

    manual_specs = reference_specs_for_entry(working, params.get('reference_peaks', []), target_total)
    tau, components, descriptors, total = fit_constrained_gaussian_peaks(
        working.out_tau_vec,
        working.gamma,
        manual_specs=manual_specs,
        target_total_peaks=target_total,
        max_auto_peaks=int(params.get('max_auto_peaks', DEFAULT_MAX_AUTO_PEAKS)),
        previous_results=list(getattr(working, 'peak_results', []) or []),
    )
    if not components:
        raise ValueError('No DRT peaks were identified.')
    if target_total is not None and len(components) != target_total:
        raise RuntimeError(
            f'Peak fitting returned {len(components)} components, but {target_total} were requested.'
        )

    working.out_tau_vec = np.asarray(tau, dtype=float)
    working.peak_components = [np.asarray(component, dtype=float) for component in components]
    working.gamma_fit_tot = np.asarray(total, dtype=float)
    fit_residual = np.asarray(working.gamma, dtype=float) - working.gamma_fit_tot
    working.peak_fit_rmse_ohm = float(np.sqrt(np.mean(np.square(fit_residual))))
    centered = np.asarray(working.gamma, dtype=float) - float(np.mean(working.gamma))
    denominator = float(np.sum(np.square(centered)))
    working.peak_fit_r_squared = (
        float(1.0 - np.sum(np.square(fit_residual)) / denominator)
        if denominator > np.finfo(float).eps else float('nan')
    )
    working.Gaussian = np.asarray(working.peak_components, dtype=float)
    working.num_vectors = int(len(working.peak_components))
    working.column_headings = [f'Gaussian_{index + 1}' for index in range(working.num_vectors)]
    try:
        import pandas as pd
        working.df = pd.DataFrame(working.Gaussian.T, columns=working.column_headings)
    except Exception:
        working.df = None
    working.method = 'peak'

    return attach_peak_results(
        working,
        working.peak_components,
        peak_method=params.get('peak_method', 'separate'),
        count_mode=count_mode,
        descriptors=descriptors,
    )
