# -*- coding: utf-8 -*-
"""Helpers for preserving user labels when CSV files open in Excel/WPS."""

from __future__ import annotations

import re


_NUMBER_LIKE = re.compile(
    r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$'
)
_DATE_LIKE = re.compile(
    r'^\s*\d{1,4}\s*[-/.]\s*\d{1,2}(?:\s*[-/.]\s*\d{1,4})?\s*$'
)


def csv_text_cell(value):
    """Return a CSV cell that spreadsheet apps display as exact text.

    CSV has no cell type metadata. Excel and WPS therefore interpret labels
    such as ``5-2`` as dates. A string-constant formula is used only for labels
    at risk of automatic conversion; ordinary names remain plain CSV text.
    Embedded quotes are doubled inside the formula string, so user-provided
    names cannot escape into executable spreadsheet expressions.
    """
    text = str('' if value is None else value)
    if not text:
        return ''
    risky = bool(
        _NUMBER_LIKE.fullmatch(text.strip())
        or _DATE_LIKE.fullmatch(text)
        or text.startswith(('=', '+', '-', '@'))
        or text != text.strip()
    )
    if not risky:
        return text
    escaped = text.replace('"', '""')
    return f'="{escaped}"'
