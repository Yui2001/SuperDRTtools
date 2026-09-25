# -*- coding: utf-8 -*-
"""Peak-shape functions and constrained Gaussian deconvolution."""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.signal import find_peaks, peak_widths, savgol_filter

__authors__ = 'Francesco Ciucci, Adeleke Maradesa, Baptiste Py, Ting Hei Wan'
__date__ = '11th April 2024'

_FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def is_custom_peak_name(item):
    """Recognize legacy generated names while honoring explicit renames."""
    return bool(item.get('name_custom', bool(item.get('name')) and not
                         re.fullmatch(r'(?:Manual )?Peak \d+', str(item['name']))))


def peak_fct(p, tau_vec, N_peaks, fit='Gaussian'):
    """Return the sum of Gaussian, HN, or ZARC DRT peak functions."""
    if fit == 'Gaussian':
        gamma_out = np.zeros_like(tau_vec)
        for k in range(N_peaks):
            sigma_f, mu_log_tau, inv_sigma = p[3 * k:3 * k + 3]
            gaussian_out = sigma_f ** 2 * np.exp(
                -inv_sigma ** 2 / 2 * ((np.log(tau_vec) - mu_log_tau) ** 2)
            )
            gamma_out += gaussian_out
    elif fit == 'Havriliak-Negami':
        gamma_out = np.zeros_like(tau_vec)
        for k in range(N_peaks):
            R_ct, log_tau_0, phi, psi = p[4 * k:4 * k + 4]
            x = np.exp(phi * (np.log(tau_vec) - log_tau_0))
            theta = np.arctan(np.abs(np.sin(np.pi * phi) / (x + np.cos(np.pi * phi))))
            num = R_ct * x ** psi * np.sin(psi * theta)
            denom = np.pi * (1 + np.cos(np.pi * phi) * x + x ** 2) ** (psi / 2)
            gamma_out += num / denom
    else:
        gamma_out = np.zeros_like(tau_vec)
        for k in range(N_peaks):
            R_ct, log_tau_0, phi = p[3 * k:3 * k + 3]
            x = np.exp(phi * (np.log(tau_vec) - log_tau_0))
            gamma_out += R_ct * np.sin(np.pi * phi) * x / (
                1 + 2 * np.cos(np.pi * phi) * x + x ** 2
            )
    return gamma_out


def gaussian_component(tau_vec, height_ohm, center_log10_tau, fwhm_decades):
    """Return one Gaussian DRT component parameterized in log10(tau)."""
    tau = np.asarray(tau_vec, dtype=float)
    sigma_decades = max(float(fwhm_decades), 1e-6) / _FWHM_TO_SIGMA
    return max(0.0, float(height_ohm)) * np.exp(
        -0.5 * ((np.log10(tau) - float(center_log10_tau)) / sigma_decades) ** 2
    )


def _smooth_gamma(gamma):
    gamma = np.asarray(gamma, dtype=float).reshape(-1)
    if gamma.size < 5:
        return gamma.copy()
    window = max(5, (gamma.size // 30) | 1)
    window = min(window, gamma.size if gamma.size % 2 else gamma.size - 1)
    if window < 5:
        return gamma.copy()
    return savgol_filter(gamma, window_length=window, polyorder=2, mode='interp')


def _normalize_manual_specs(manual_specs, tau, gamma):
    x = np.log10(tau)
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymax = max(float(np.nanmax(gamma)), np.finfo(float).eps)
    normalized = []
    seen_ids = set()
    for index, raw in enumerate(list(manual_specs or [])):
        if not isinstance(raw, dict) or not bool(raw.get('enabled', True)):
            continue
        try:
            tau_s = float(raw.get('tau_s'))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(tau_s) or tau_s <= 0:
            continue
        center = float(np.clip(np.log10(tau_s), xmin, xmax))
        try:
            width = float(raw.get('fwhm_decades', 0.35))
        except (TypeError, ValueError):
            width = 0.35
        width = float(np.clip(width, 0.03, max(0.03, xmax - xmin)))
        try:
            height = float(raw.get('height_ohm', np.nan))
        except (TypeError, ValueError):
            height = float('nan')
        if not np.isfinite(height) or height <= 0:
            height = float(np.interp(center, x, gamma))
        height = max(height, 0.01 * ymax)
        peak_id = str(raw.get('peak_id') or f'manual-{index + 1}')
        if peak_id in seen_ids:
            peak_id = f'{peak_id}-{index + 1}'
        seen_ids.add(peak_id)
        normalized.append({
            'peak_id': peak_id,
            'name': str(raw.get('name') or f'Manual Peak {index + 1}'),
            'source': str(raw.get('source') or 'manual'),
            'name_custom': is_custom_peak_name(raw),
            'shared_reference': bool(raw.get('shared_reference', True)),
            'center_log10': center,
            'initial_center_log10': center,
            'fwhm_decades': width,
            'initial_fwhm_decades': width,
            'height_ohm': height,
            'initial_height_ohm': height,
            'lock_center': bool(raw.get('lock_center', False)),
            'lock_fwhm': bool(raw.get('lock_fwhm', False)),
            'lock_height': bool(raw.get('lock_height', False)),
            'enabled': True,
            'pending': bool(raw.get('pending', True)),
        })
    return normalized


def _candidate_descriptor(x, smooth, index, prominence=0.0, fallback_width=0.35):
    """Build a numerically safe initial Gaussian from one sampled maximum."""
    index = int(np.clip(int(index), 0, x.size - 1))
    width = float(fallback_width)
    try:
        is_local_maximum = (
            0 < index < x.size - 1
            and smooth[index] >= smooth[index - 1]
            and smooth[index] >= smooth[index + 1]
        )
        if is_local_maximum:
            width_result = peak_widths(smooth, [index], rel_height=0.5)
            sample_axis = np.arange(x.size, dtype=float)
            left_x = float(np.interp(float(width_result[2][0]), sample_axis, x))
            right_x = float(np.interp(float(width_result[3][0]), sample_axis, x))
            measured = abs(right_x - left_x)
            if np.isfinite(measured) and measured > 0:
                width = measured
    except Exception:
        pass

    span = max(float(x[-1] - x[0]), 0.05)
    return {
        'peak_id': None,
        'name': None,
        'source': 'auto',
        'center_log10': float(x[index]),
        'initial_center_log10': float(x[index]),
        'fwhm_decades': float(np.clip(width, 0.05, span)),
        'initial_fwhm_decades': float(np.clip(width, 0.05, span)),
        'height_ohm': max(float(smooth[index]), 0.0),
        'initial_height_ohm': max(float(smooth[index]), 0.0),
        'lock_center': False,
        'lock_fwhm': False,
        'lock_height': False,
        'enabled': True,
        'pending': False,
        'prominence': max(0.0, float(prominence)),
    }


def _auto_candidates(tau, gamma, manual_descriptors, max_candidates):
    x = np.log10(tau)
    smooth = _smooth_gamma(gamma)
    amplitude = max(float(np.max(smooth) - np.min(smooth)), np.finfo(float).eps)
    noise = 1.4826 * float(np.median(np.abs(gamma - smooth)))
    distance = max(2, gamma.size // 90)

    candidate_map = {}
    for factor, noise_factor in ((0.020, 3.0), (0.008, 2.0)):
        prominence = max(factor * amplitude, noise_factor * noise, np.finfo(float).eps)
        indices, props = find_peaks(smooth, prominence=prominence, distance=distance)
        prominences = props.get('prominences', np.zeros(indices.size, dtype=float))
        for idx, prom in zip(indices, prominences):
            idx = int(idx)
            candidate_map[idx] = max(float(prom), candidate_map.get(idx, 0.0))

    # Relative curvature reveals weak shoulders on the tails of taller peaks.
    # Positive downward curvature excludes valleys and baseline crossings.
    floor = max(0.02 * float(np.max(smooth)), np.finfo(float).eps)
    curvature = -np.gradient(np.gradient(smooth, x), x)
    relative = curvature / np.maximum(smooth, floor)
    shoulders, _ = find_peaks(relative, prominence=0.5, distance=distance)
    for idx in shoulders:
        if curvature[idx] <= 0 or smooth[idx] < max(0.015 * amplitude, 3 * noise):
            continue
        if any(abs(float(x[idx] - x[other])) < 0.22 for other in candidate_map):
            continue
        candidate_map[int(idx)] = max(0.01 * amplitude, float(smooth[idx]) * 0.1)

    if not candidate_map:
        candidate_map[int(np.argmax(smooth))] = amplitude

    manual_centers = [float(item['center_log10']) for item in manual_descriptors]
    ranked = sorted(candidate_map.items(), key=lambda pair: pair[1], reverse=True)
    selected = []
    for idx, prominence in ranked:
        center = float(x[idx])
        if float(smooth[idx]) < max(0.012 * float(np.max(smooth)), 2.0 * noise):
            continue
        if any(abs(center - manual) < 0.10 for manual in manual_centers):
            continue
        if any(abs(center - existing['center_log10']) < 0.08 for existing in selected):
            continue
        selected.append(_candidate_descriptor(x, smooth, idx, prominence=prominence))
        if len(selected) >= max(0, int(max_candidates)):
            break
    return selected


def _supplement_candidates(tau, gamma, descriptors, required_count):
    """Add stable initial peaks until an explicitly requested count is met.

    A fixed count is a hard user constraint, not merely a maximum number of
    detected local maxima. Missing seeds are placed at the strongest uncovered
    parts of the smoothed DRT curve. If the curve is too flat, evenly spaced
    log-time positions provide deterministic fallbacks.
    """
    required_count = max(0, int(required_count))
    if required_count == 0:
        return []

    tau = np.asarray(tau, dtype=float).reshape(-1)
    gamma = np.asarray(gamma, dtype=float).reshape(-1)
    x = np.log10(tau)
    smooth = np.maximum(_smooth_gamma(gamma), 0.0)
    span = max(float(x[-1] - x[0]), 0.1)
    minimum_separation = max(0.035, min(0.18, span / max(3.0, 2.5 * required_count)))
    selected = []
    occupied = [float(item['center_log10']) for item in descriptors]

    # Prefer measured data locations that are both high and not already
    # represented by an existing manual/automatic component.
    while len(selected) < required_count:
        centers = occupied + [float(item['center_log10']) for item in selected]
        if centers:
            distance = np.min(np.abs(x[:, None] - np.asarray(centers)[None, :]), axis=1)
        else:
            distance = np.full(x.size, span, dtype=float)
        eligible = distance >= minimum_separation
        if not np.any(eligible):
            break
        height_scale = max(float(np.max(smooth)), np.finfo(float).eps)
        basis = [gaussian_component(tau, 1.0, item['center_log10'], item['fwhm_decades'])
                 for item in list(descriptors) + selected]
        if basis:
            matrix = np.column_stack(basis)
            weights, _ = nnls(matrix, smooth)
            unexplained = np.maximum(smooth - matrix @ weights, 0.0)
        else:
            unexplained = smooth
        score = unexplained / np.sqrt(np.maximum(smooth, 0.03 * height_scale))
        score *= np.minimum(distance / minimum_separation, 1.5)
        score[~eligible] = -np.inf
        index = int(np.argmax(score))
        if not np.isfinite(score[index]):
            break
        selected.append(
            _candidate_descriptor(
                x,
                smooth,
                index,
                fallback_width=max(0.08, span / max(3.0, 1.8 * required_count)),
            )
        )

    # Degenerate or very short curves may not provide enough separated sample
    # locations. Fill deterministically from log-spaced centers in that case.
    if len(selected) < required_count:
        grid = np.linspace(float(x[0]), float(x[-1]), required_count + 2)[1:-1]
        for center in grid:
            if len(selected) >= required_count:
                break
            centers = occupied + [float(item['center_log10']) for item in selected]
            if centers and min(abs(float(center) - value) for value in centers) < 1e-8:
                continue
            index = int(np.argmin(np.abs(x - float(center))))
            selected.append(
                _candidate_descriptor(
                    x,
                    smooth,
                    index,
                    fallback_width=max(0.08, span / max(3.0, 1.8 * required_count)),
                )
            )
    return selected[:required_count]


def _match_previous_names(descriptors, previous_results):
    available = [dict(item) for item in list(previous_results or [])]
    used = set()
    for descriptor in descriptors:
        if (descriptor.get('source') == 'manual' and descriptor.get('name')) or (
            descriptor.get('source') == 'reference' and is_custom_peak_name(descriptor)
        ):
            continue
        best = None
        for idx, result in enumerate(available):
            if idx in used:
                continue
            try:
                center = math.log10(float(result.get('tau_s')))
            except (TypeError, ValueError):
                continue
            distance = abs(center - float(descriptor['center_log10']))
            if best is None or distance < best[0]:
                best = (distance, idx, result)
        if best is not None and best[0] <= 0.25:
            used.add(best[1])
            descriptor['name'] = str(best[2].get('name') or '') or None
            descriptor['name_custom'] = is_custom_peak_name(best[2])
            descriptor['shared_reference'] = bool(best[2].get('shared_reference', True))
            # Preserve UI identity across refits. This does not affect any
            # numerical parameter or the fitted component ordering.
            previous_id = str(best[2].get('peak_id') or '')
            if previous_id:
                descriptor['peak_id'] = previous_id


def _fit_peak_model(
    tau_vec,
    gamma,
    manual_specs: Iterable[dict] | None = None,
    target_total_peaks: int | None = None,
    max_auto_peaks: int = 12,
    previous_results: Iterable[dict] | None = None,
):
    """Fit one requested Gaussian-component model.

    Manual peaks may independently lock their center, FWHM, and height. Unlocked
    centers are allowed to move only near their initial marker, which prevents
    peak swapping and large center drift while still allowing refinement.
    """
    tau = np.asarray(tau_vec, dtype=float).reshape(-1)
    y = np.asarray(gamma, dtype=float).reshape(-1)
    valid = np.isfinite(tau) & (tau > 0) & np.isfinite(y)
    if np.count_nonzero(valid) < 3:
        raise ValueError('The DRT curve does not contain enough finite points for peak fitting.')
    tau = tau[valid]
    y = np.maximum(y[valid], 0.0)
    order = np.argsort(tau)
    tau = tau[order]
    y = y[order]
    x = np.log10(tau)
    xmin, xmax = float(x[0]), float(x[-1])
    span = max(xmax - xmin, 0.1)
    ymax = max(float(np.max(y)), np.finfo(float).eps)

    descriptors = _normalize_manual_specs(manual_specs, tau, y)
    if target_total_peaks is not None and len(descriptors) > int(target_total_peaks):
        raise ValueError(
            f'The selected peak count ({int(target_total_peaks)}) is smaller than the '
            f'number of enabled manual peaks ({len(descriptors)}). Delete or disable '
            'manual peaks, or choose a larger peak count.'
        )
    if target_total_peaks is None:
        auto_slots = max(0, int(max_auto_peaks) - len(descriptors))
    else:
        auto_slots = max(0, int(target_total_peaks) - len(descriptors))
    automatic = _auto_candidates(tau, y, descriptors, auto_slots)
    if target_total_peaks is not None and len(automatic) < auto_slots:
        automatic.extend(
            _supplement_candidates(
                tau,
                y,
                descriptors + automatic,
                auto_slots - len(automatic),
            )
        )
    descriptors.extend(automatic[:auto_slots])
    if not descriptors:
        descriptors = _auto_candidates(tau, y, [], 1)

    _match_previous_names(descriptors, previous_results)
    for index, descriptor in enumerate(descriptors):
        if not descriptor.get('name'):
            descriptor['name'] = f'Peak {index + 1}'

    free_map = []
    initial = []
    lower = []
    upper = []
    for index, descriptor in enumerate(descriptors):
        if not descriptor['lock_height']:
            free_map.append((index, 'height_ohm'))
            initial.append(float(descriptor['height_ohm']))
            lower.append(0.0)
            upper.append(max(5.0 * ymax, descriptor['height_ohm'] * 3.0, 1.0))
        if not descriptor['lock_center']:
            radius = 0.50 if descriptor['source'] == 'manual' else 0.40
            free_map.append((index, 'center_log10'))
            initial.append(float(descriptor['center_log10']))
            lower.append(max(xmin, float(descriptor['center_log10']) - radius))
            upper.append(min(xmax, float(descriptor['center_log10']) + radius))
        if not descriptor['lock_fwhm']:
            free_map.append((index, 'fwhm_decades'))
            initial.append(float(descriptor['fwhm_decades']))
            lower.append(0.03)
            upper.append(max(0.05, min(3.0, span)))

    def unpack(vector):
        working = [dict(item) for item in descriptors]
        for value, (index, field) in zip(vector, free_map):
            working[index][field] = float(value)
        return working

    def model(working):
        total = np.zeros_like(y)
        for item in working:
            total += gaussian_component(
                tau,
                item['height_ohm'],
                item['center_log10'],
                item['fwhm_decades'],
            )
        return total

    if free_map:
        scale = max(ymax, 1.0)
        initial_array = np.asarray(initial, dtype=float)
        lower_array = np.asarray(lower, dtype=float)
        upper_array = np.asarray(upper, dtype=float)
        # Manual widths can originate from older projects with wider limits.
        # Keep every initial value strictly feasible for scipy.least_squares.
        margin = np.maximum(1e-10, 1e-8 * np.maximum(1.0, np.abs(upper_array - lower_array)))
        initial_array = np.minimum(np.maximum(initial_array, lower_array + margin), upper_array - margin)

        def residual(vector):
            working = unpack(vector)
            data_residual = (model(working) - y) / np.sqrt(scale * np.maximum(y, 0.03 * scale))
            regularization = []
            for item in working:
                if not item['lock_center']:
                    regularization.append(
                        0.02 * (item['center_log10'] - item['initial_center_log10']) / 0.40
                    )
                if not item['lock_fwhm']:
                    base = max(item['initial_fwhm_decades'], 0.03)
                    regularization.append(0.015 * math.log(max(item['fwhm_decades'], 0.03) / base))
            # Discourage components from collapsing onto the same center. This
            # is a soft constraint so close, genuinely overlapping peaks remain
            # possible while component identities stay stable.
            centers = sorted(float(item['center_log10']) for item in working)
            minimum_gap = max(0.025, min(0.10, span / max(4.0, 3.0 * len(working))))
            for left, right in zip(centers[:-1], centers[1:]):
                overlap = max(0.0, minimum_gap - (right - left))
                regularization.append(0.06 * overlap / minimum_gap)
            if regularization:
                return np.concatenate([data_residual, np.asarray(regularization, dtype=float)])
            return data_residual

        fitted = least_squares(
            residual,
            initial_array,
            bounds=(lower_array, upper_array),
            method='trf',
            loss='soft_l1',
            f_scale=0.03,
            max_nfev=5000,
        )
        if np.all(np.isfinite(fitted.x)):
            descriptors = unpack(fitted.x)

    components = [
        gaussian_component(tau, item['height_ohm'], item['center_log10'], item['fwhm_decades'])
        for item in descriptors
    ]
    order = sorted(range(len(descriptors)), key=lambda idx: descriptors[idx]['center_log10'])
    descriptors = [descriptors[idx] for idx in order]
    components = [components[idx] for idx in order]
    total = np.sum(np.vstack(components), axis=0) if components else np.zeros_like(y)

    for index, item in enumerate(descriptors):
        if not is_custom_peak_name(item):
            item['name'] = f'Peak {index + 1}'
            item['name_custom'] = False
        item['tau_s'] = float(10.0 ** item['center_log10'])
        item['pending'] = False
    return tau, components, descriptors, total


def _information_criterion(gamma, total, descriptors, components):
    """Return a BIC-like score for automatic peak-count selection."""
    observed = np.asarray(gamma, dtype=float).reshape(-1)
    fitted = np.asarray(total, dtype=float).reshape(-1)
    if observed.size != fitted.size or observed.size < 3:
        return float('inf')
    residual = observed - fitted
    rss = max(float(np.sum(np.square(residual))), np.finfo(float).tiny)
    parameter_count = 0
    for item in descriptors:
        parameter_count += int(not bool(item.get('lock_height', False)))
        parameter_count += int(not bool(item.get('lock_center', False)))
        parameter_count += int(not bool(item.get('lock_fwhm', False)))
    parameter_count = max(1, parameter_count)
    sample_count = observed.size
    score = sample_count * math.log(rss / sample_count) + parameter_count * math.log(sample_count)

    # Reject effectively empty automatically generated components. BIC already
    # penalizes complexity; this additional guard prevents zero-height peaks
    # from surviving merely to satisfy a larger candidate model.
    component_areas = [
        float(np.sum(np.maximum(np.asarray(component, dtype=float), 0.0)))
        for component in components
    ]
    total_area = sum(max(0.0, value) for value in component_areas)
    if total_area > 0:
        for item, area in zip(descriptors, component_areas):
            if item.get('source') == 'auto' and area / total_area < 0.003:
                score += 2.0 * math.log(sample_count) * parameter_count
    return float(score)


def fit_constrained_gaussian_peaks(
    tau_vec,
    gamma,
    manual_specs: Iterable[dict] | None = None,
    target_total_peaks: int | None = None,
    max_auto_peaks: int = 12,
    previous_results: Iterable[dict] | None = None,
):
    """Fit constrained peaks with exact manual count or automatic model choice.

    Numeric peak counts are hard constraints. Auto mode evaluates a compact
    family of candidate models and selects the best balance between residual
    error and model complexity instead of equating every detected shoulder with
    a final component.
    """
    if target_total_peaks is not None:
        return _fit_peak_model(
            tau_vec,
            gamma,
            manual_specs=manual_specs,
            target_total_peaks=max(1, int(target_total_peaks)),
            max_auto_peaks=max_auto_peaks,
            previous_results=previous_results,
        )

    tau = np.asarray(tau_vec, dtype=float).reshape(-1)
    observed = np.asarray(gamma, dtype=float).reshape(-1)
    valid = np.isfinite(tau) & (tau > 0) & np.isfinite(observed)
    if np.count_nonzero(valid) < 3:
        raise ValueError('The DRT curve does not contain enough finite points for peak fitting.')
    tau = tau[valid]
    observed = np.maximum(observed[valid], 0.0)
    order = np.argsort(tau)
    tau = tau[order]
    observed = observed[order]

    manual = _normalize_manual_specs(manual_specs, tau, observed)
    detected = _auto_candidates(tau, observed, manual, max_auto_peaks)
    minimum_count = max(1, len(manual))
    # Two extra candidates let BIC discover unresolved shoulders without
    # evaluating every count up to the global maximum on simple spectra.
    automatic_limit = max(minimum_count, max(1, int(max_auto_peaks)))
    maximum_count = min(
        automatic_limit,
        max(minimum_count, len(manual) + len(detected) + 2),
    )

    best = None
    failures = []
    for count in range(minimum_count, maximum_count + 1):
        try:
            result = _fit_peak_model(
                tau,
                observed,
                manual_specs=manual_specs,
                target_total_peaks=count,
                max_auto_peaks=max_auto_peaks,
                previous_results=previous_results,
            )
            fitted_tau, components, descriptors, total = result
            # Score against the sorted finite data returned by the model.
            score = _information_criterion(observed, total, descriptors, components)
            if best is None or score < best[0]:
                best = (score, result)
        except Exception as exc:
            failures.append(f'{count} peak(s): {exc}')

    if best is None:
        details = '; '.join(failures[:3])
        raise RuntimeError(f'Automatic peak-model selection failed. {details}')

    score, result = best
    for descriptor in result[2]:
        descriptor['selection_mode'] = 'BIC'
        descriptor['selection_score'] = float(score)
    return result
