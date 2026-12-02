"""Natural-language time expressions -> time-of-day windows.

Shared by the offline agent ("what happened between 11pm and 1am?") and
the natural-language rule compiler ("alert me if anyone is at the gate
after 10pm"). Windows may wrap midnight.
"""

from __future__ import annotations

import re
from datetime import time
from typing import Optional

_T = r"(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)"

NAMED_WINDOWS: list[tuple[str, tuple[time, time]]] = [
    (r"\bafter[- ]hours\b", (time(20, 0), time(6, 0))),
    (r"\b(?:at night|night ?time|overnight|tonight|night)\b", (time(22, 0), time(5, 0))),
    (r"\b(?:around|at|near) midnight\b|\bmidnight\b", (time(23, 30), time(0, 30))),
    (r"\bmorning\b", (time(5, 0), time(12, 0))),
    (r"\bafternoon\b", (time(12, 0), time(17, 0))),
    (r"\bevening\b", (time(17, 0), time(21, 0))),
    (r"\b(?:business|working|office) hours\b|\bdaytime\b|\bduring the day\b", (time(6, 0), time(20, 0))),
]


def parse_clock_token(token: str) -> Optional[time]:
    t = token.strip().lower().replace(" ", "")
    if t == "noon":
        return time(12, 0)
    if t == "midnight":
        return time(0, 0)
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(am|pm)?", t)
    if not m:
        return None
    h, mi, suffix = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if suffix == "pm" and h < 12:
        h += 12
    if suffix == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return None
    return time(h, mi)


def _looks_like_time(token: str) -> bool:
    t = token.strip().lower()
    return bool(re.search(r"(am|pm|:|noon|midnight)", t)) or t.isdigit()


def parse_time_window(text: str, open_end: Optional[time] = None) -> Optional[tuple[time, time]]:
    """Return (start, end) or None if the text has no time expression.

    `open_end` closes "after X" windows. By default an evening start
    (18:00 or later) runs overnight to 06:00 - "after 10pm" includes 00:30 -
    and any other start runs to the end of the day.
    """
    s = text.lower()
    m = re.search(rf"\b(?:between|from)\s+({_T})\s+(?:and|to|-|until|till)\s+({_T})", s)
    if m and _looks_like_time(m.group(1)) and _looks_like_time(m.group(2)):
        a, b = parse_clock_token(m.group(1)), parse_clock_token(m.group(2))
        if a and b is not None:
            return a, b
    m = re.search(rf"\b(?:after|since|past)\s+({_T})", s)
    if m and _looks_like_time(m.group(1)):
        a = parse_clock_token(m.group(1))
        if a is not None:
            if open_end is None:
                open_end = time(6, 0) if a >= time(18, 0) else time(23, 59, 59)
            return a, open_end
    m = re.search(rf"\b(?:before|until|till)\s+({_T})", s)
    if m and _looks_like_time(m.group(1)):
        b = parse_clock_token(m.group(1))
        if b is not None:
            return time(0, 0), b
    for pattern, window in NAMED_WINDOWS:
        if re.search(pattern, s):
            return window
    m = re.search(r"\b(?:at|around|about)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon)\b", s)
    if m and _looks_like_time(m.group(1)):
        t = parse_clock_token(m.group(1))
        if t is not None:
            start_min = max(t.hour * 60 + t.minute - 30, 0)
            end_min = min(t.hour * 60 + t.minute + 30, 23 * 60 + 59)
            return time(start_min // 60, start_min % 60), time(end_min // 60, end_min % 60)
    return None


def in_window(t: time, window: tuple[time, time]) -> bool:
    start, end = window
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end


def fmt_window(window: tuple[time, time]) -> str:
    return f"{window[0]:%H:%M}-{window[1]:%H:%M}"
