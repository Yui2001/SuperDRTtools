"""Shared presentation and screen-space layout for the Qt chart panel."""

import math

import numpy as np
from matplotlib import ticker
from matplotlib.font_manager import FontProperties

INK = '#1D2D45'
FIT = '#154887'
BLUE = '#086BD7'
ORANGE = '#CB650B'
POINT = '#D64752'
POINT_STYLE = dict(color=POINT, markersize=4.5, markeredgewidth=0.5, markeredgecolor='white')
PEAKS = (BLUE, '#008578', '#8355C5', '#CF4374', '#397C42', '#1086A9',
         '#A34630', '#5563BF', '#956E14', '#596878')
SUPERSCRIPT = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def peak_colors(count):
    return [PEAKS[i % len(PEAKS)] for i in range(count)]


def decade(value, position):
    """Plain text powers avoid parsing a math expression for each tick."""
    if value <= 0:
        return ''
    power = math.log10(value)
    if abs(power - round(power)) < 1e-8:
        return '10' + str(round(power)).translate(SUPERSCRIPT)
    return f'{value:.4g}'


def style_axes(ax, heatmap=False):
    ax.set_axisbelow(True)
    ax.tick_params(colors='#566479', labelsize=11, length=3, width=0.7, pad=5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set(color=INK, fontsize=14)
        axis.labelpad = 8
        axis.offsetText.set(color='#566479', fontsize=10)
    for edge, spine in ax.spines.items():
        spine.set(visible=edge in ('left', 'bottom'), color='#B4C0D0', linewidth=0.8)
    if not heatmap:
        ax.grid(axis='y', color='#E8EDF3', linewidth=0.65)
    if ax.get_xscale() == 'log':
        # Draw just decades at full scale. Keep useful labels on deep wheel zoom.
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(decade))

        def update_ticks(axes):
            lo, hi = sorted(axes.get_xlim())
            span = math.log10(hi) - math.log10(lo)
            count = max(3, int(axes.bbox.width * 72 / axes.figure.dpi / 45))
            locator = (ticker.MaxNLocator(nbins=min(5, count)) if span < 1.5
                       else ticker.LogLocator(base=10, numticks=count))
            axes.xaxis.set_major_locator(locator)

        ax.callbacks.connect('xlim_changed', update_ticks)
        ax.figure.canvas.mpl_connect('resize_event', lambda event: update_ticks(ax))
        update_ticks(ax)


def header(canvas, renderer):
    """Measure the summary and legend before the first paint, in device pixels."""
    ax = canvas.axes
    fig = canvas.figure
    unit = renderer.points_to_pixels(1)
    width = fig.bbox.width
    usable = width - 32 * unit
    top = 15 * unit
    summary = getattr(canvas, '_peak_summary_artist', None)
    if summary is not None:
        summary.set_y(1 - top / fig.bbox.height)
        rows = ['']
        for field in canvas._summary_fields:
            line = (rows[-1] + '      ' + field).strip()
            if rows[-1] and renderer.get_text_width_height_descent(
                    line, summary.get_fontproperties(), False)[0] > usable:
                rows.append(field)
            else:
                rows[-1] = line
        summary.set_text('\n'.join(rows))
        top += summary.get_window_extent(renderer).height + 13 * unit

    handles, labels = getattr(canvas, '_legend_items', ([], []))
    if labels:
        font = FontProperties(size=9.5)
        widths = [renderer.get_text_width_height_descent(text, font, False)[0]
                  + 31 * unit for text in labels]
        columns = min(len(labels), max(1, int(usable / min(widths))))
        # Matplotlib fills legend columns top to bottom.
        while columns > 1 and sum(max(widths[i::columns]) for i in range(columns)) > usable:
            columns -= 1
        rows = math.ceil(len(labels) / columns)
        balanced = math.ceil(len(labels) / rows)
        if sum(max(widths[i::balanced]) for i in range(balanced)) <= usable:
            columns = balanced
        if getattr(canvas, '_legend_columns', None) != columns:
            order = [i for col in range(columns) for i in range(col, len(labels), columns)]
            ax.legend([handles[i] for i in order], [labels[i] for i in order],
                      ncol=columns, loc='upper center',
                      bbox_transform=fig.transFigure, frameon=False, prop=font,
                      labelcolor=INK, handlelength=1.8, handletextpad=0.5,
                      columnspacing=0.95, borderaxespad=0, borderpad=0)
            canvas._legend_columns = columns
        legend = ax.get_legend()
        legend.set_bbox_to_anchor((0.5, 1 - top / fig.bbox.height), fig.transFigure)
        top += legend.get_window_extent(renderer).height + 16 * unit
    return top + 6 * unit


def _crosses(x, y, end_x, end_y, cx, cy, w, h):
    """Does a leader segment intersect a label's padded rectangle?"""
    if (max(x, end_x) < cx - w or min(x, end_x) > cx + w or
            max(y, end_y) < cy - h or min(y, end_y) > cy + h):
        return False
    dx, dy = end_x - x, end_y - y
    return abs((cx - x) * dy - (cy - y) * dx) <= w * abs(dy) + h * abs(dx)


def place_cards(canvas, renderer):
    """Choose short leaders near the actual peaks, without changing data coordinates."""
    cards = canvas._peak_cards()
    if not cards:
        return
    ax = canvas.axes
    unit = renderer.points_to_pixels(1)
    left, bottom, right, top = ax.bbox.extents / unit
    occupied = []
    leaders = []
    # Limit work on dense fits. Sampling is only used to place the labels.
    lines = [line.get_xydata() for line in ax.lines if line.get_transform() == ax.transData]
    lines.append(np.asarray([card.xy for card in cards]))
    points = np.concatenate([data[::max(1, len(data) // 800)] for data in lines])
    xs, ys = (ax.transData.transform(points) / unit).T
    for card in sorted(cards, key=lambda item: item.xy[1]):
        x, y = ax.transData.transform(card.xy) / unit
        if not (left <= x <= right and bottom <= y <= top):
            continue
        card.update_positions(renderer)
        card.update_bbox_position_size(renderer)
        bounds = card.get_bbox_patch().get_window_extent(renderer)
        w, h = bounds.width / unit / 2 + 3, bounds.height / unit / 2 + 3
        choices = []
        for step in range(5):
            for dx in (0, 0.55, -0.55, 1.2, -1.2, 2, -2):
                for dy in (1, -1):
                    cx = max(left + w, min(right - w, x + dx * (w + 9)))
                    cy = max(bottom + h, min(top - h, y + dy * (h + 11 + step * 2 * h)))
                    overlap = sum(1 for a, b, c, d in occupied
                                  if abs(a - cx) < c + w and abs(b - cy) < d + h)
                    hits = np.count_nonzero((abs(xs - cx) < w) & (abs(ys - cy) < h))
                    crosses = any(_crosses(x, y, cx, cy, *box) for box in occupied) or any(
                        _crosses(*line, cx, cy, w, h) for line in leaders)
                    reversed_order = any((x - a) * (cx - c) < 0 for a, _, c, _ in leaders)
                    distance = math.hypot(cx - x, cy - y)
                    cost = (overlap, crosses, hits > 0, hits, reversed_order, distance + abs(cx - x))
                    choices.append((cost, cx, cy))
            if any(cost[:5] == (0, False, False, 0, False) for cost, _, _ in choices):
                break
        _, cx, cy = min(choices, key=lambda choice: choice[0])
        occupied.append((cx, cy, w, h))
        leaders.append((x, y, cx, cy))
        card.set_verticalalignment('center')
        card.set_position((cx - x, cy - y))


def left_margin(ax, renderer):
    """Reserve the rendered y-axis width plus a small inset, independent of window width."""
    unit = renderer.points_to_pixels(1)
    bounds = ax.yaxis.get_tightbbox(renderer) if ax.axison else None
    extent = ax.bbox.x0 - bounds.x0 if bounds is not None else 0
    # Rotated file names can extend further left than the vertical axis.
    if hasattr(ax.figure.canvas, '_peak_comparison_labels'):
        labels = ax.get_xticklabels()
        if labels:
            extent = max(extent, ax.bbox.x0 - labels[0].get_window_extent(renderer).x0)
    return min(0.40, (max(0, extent) + 9 * unit) / ax.figure.bbox.width)


def layout_map(canvas, width, height, scale):
    """Align file names to the row centers and keep the color scale inside the panel."""
    ax, bar = canvas.figure.axes
    bar.tick_params(colors='#566479', labelsize=9, length=2)
    gutter = min(0.29, 104 * scale / width)
    bottom = min(0.31, 88 * scale / height)
    top = 1 - min(0.20, 42 * scale / height)
    bar.set_position([1 - gutter * 0.86, bottom, gutter * 0.12, top - bottom])

    names = canvas.map_labels
    rows = max(1, int((top - bottom) * height / (26 * scale)))
    indices = np.arange(0, len(names), math.ceil(len(names) / rows))
    renderer = canvas.get_renderer()
    font = FontProperties(size=9.5)
    labels = []
    for i in indices:
        name = names[i]
        if renderer.get_text_width_height_descent(name, font, False)[0] > 0.83 * gutter * canvas.figure.bbox.width:
            name = f'#{i + 1}'
        labels.append(name)
    ax.yaxis.set_major_locator(ticker.FixedLocator(indices + 0.5))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter(labels))
    ax.tick_params(axis='y', length=0, labelsize=9.5)
    left = left_margin(ax, renderer)
    ax.set_position([left, bottom, 1 - left - 1.03 * gutter, top - bottom])
