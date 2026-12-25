"""Five- and six-field local cron parsing and next-occurrence calculation.

The supported syntax matches the normal cron subset accepted by Goose's
Croner scheduler: wildcards, lists, ranges, steps, and month or weekday
names. Seconds are the optional first field; five-field expressions have
zero seconds. Day-of-month and day-of-week follow the standard cron rule
(when both are restricted, either may match).

Occurrences are local wall-clock times. A wall time skipped by a daylight
saving transition is skipped; an ambiguous wall time in a repeated hour
occurs only in its first fold.
"""

from calendar import monthrange
from datetime import date, datetime, timedelta, timezone, tzinfo
from bisect import bisect_left
import re


MONTH_NAMES = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
WEEKDAY_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}
NUMBER = re.compile(r"[0-9]+\Z")
NAME = re.compile(r"[A-Za-z]+\Z")
MAX_YEARS = 8


class _Field:
    __slots__ = ("values", "star")

    def __init__(self, values, star):
        self.values = tuple(sorted(values))
        self.star = star


def _parse_value(token, low, high, names):
    if not token:
        raise ValueError("Empty cron value.")
    if NUMBER.fullmatch(token):
        value = int(token)
    elif names is not None and NAME.fullmatch(token):
        key = token.upper()
        if key not in names:
            raise ValueError(f"Unknown cron name: {token!r}.")
        value = names[key]
    else:
        raise ValueError(f"Unsupported cron value: {token!r}.")
    if not low <= value <= high:
        raise ValueError(f"Cron value {value} is outside {low}-{high}.")
    return value


def _parse_item(item, low, high, names, weekday):
    if not item:
        raise ValueError("Empty cron list item.")
    pieces = item.split("/")
    if len(pieces) > 2:
        raise ValueError(f"Unsupported cron step: {item!r}.")
    base = pieces[0]
    step = 1
    if len(pieces) == 2:
        if not NUMBER.fullmatch(pieces[1]):
            raise ValueError(f"Invalid cron step: {item!r}.")
        step = int(pieces[1])
        if step < 1:
            raise ValueError("Cron step must be at least 1.")

    if base == "*":
        start, end = low, high
    elif "-" in base:
        bounds = base.split("-")
        if len(bounds) != 2 or not bounds[0] or not bounds[1]:
            raise ValueError(f"Invalid cron range: {item!r}.")
        start = _parse_value(bounds[0], low, high, names)
        end = _parse_value(bounds[1], low, high, names)
        if weekday and bounds[1].upper() == "SUN":
            # Croner expands a weekday range ending in SUN through day 7.
            end = 7
        if start > end:
            raise ValueError(f"Cron range start exceeds end: {item!r}.")
    else:
        value = _parse_value(base, low, high, names)
        if len(pieces) == 2:
            start, end = value, high
        else:
            start = end = value

    values = set(range(start, end + 1, step))
    if weekday:
        values = {value % 7 for value in values}
    return values


def _parse_field(text, low, high, names, weekday):
    if not text:
        raise ValueError("Empty cron field.")
    values = set()
    for item in text.split(","):
        values.update(_parse_item(item, low, high, names, weekday))
    if not values:
        raise ValueError(f"Empty cron field: {text!r}.")
    return _Field(values, text == "*")


def _coerce_zone(zone):
    if zone is None or isinstance(zone, tzinfo):
        return zone
    if isinstance(zone, str):
        if zone.upper() in {"UTC", "GMT", "Z"}:
            return timezone.utc
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(zone)
        except (ImportError, KeyError, OSError, ValueError) as error:
            raise ValueError(f"Unknown timezone: {zone!r}.") from error
    raise ValueError("zone must be a timezone or None.")


def _resolve_wall(wall, zone):
    """Resolve a naive wall time to its first local occurrence, or None in a gap."""
    if zone is None:
        aware = wall.replace(fold=0).astimezone()
        if aware.replace(tzinfo=None) != wall:
            return None
        return aware
    aware = wall.replace(tzinfo=zone, fold=0)
    try:
        back = aware.astimezone(timezone.utc).astimezone(zone)
    except (OverflowError, OSError, ValueError):
        return None
    if back.replace(tzinfo=None) != wall:
        return None
    return aware


class Cron:
    """A parsed five- or six-field local cron expression."""

    __slots__ = (
        "expression", "_seconds", "_minutes", "_hours", "_days",
        "_months_sorted", "_weekdays", "_dom_star", "_dow_star",
    )

    def __init__(self, expression):
        if not isinstance(expression, str) or len(expression) > 120:
            raise ValueError("Enter at most 120 characters for the cron expression.")
        fields = expression.split()
        if len(fields) == 5:
            fields = ["0", *fields]
        elif len(fields) != 6:
            raise ValueError("Enter a five- or six-field cron expression.")
        self.expression = " ".join(fields)
        seconds = _parse_field(fields[0], 0, 59, None, False)
        minutes = _parse_field(fields[1], 0, 59, None, False)
        hours = _parse_field(fields[2], 0, 23, None, False)
        days = _parse_field(fields[3], 1, 31, None, False)
        months = _parse_field(fields[4], 1, 12, MONTH_NAMES, False)
        weekdays = _parse_field(fields[5], 0, 7, WEEKDAY_NAMES, True)
        self._seconds = seconds.values
        self._minutes = minutes.values
        self._hours = hours.values
        self._days = frozenset(days.values)
        self._months_sorted = months.values
        self._weekdays = frozenset(weekdays.values)
        self._dom_star = days.star
        self._dow_star = weekdays.star

    def _matches_day(self, day, weekday):
        dom_match = day in self._days
        dow_match = ((weekday + 1) % 7) in self._weekdays
        if self._dom_star and self._dow_star:
            return True
        if self._dom_star:
            return dow_match
        if self._dow_star:
            return dom_match
        return dom_match or dow_match

    def _first_time(self, year, month, day, cutoff):
        cutoff_hour, cutoff_minute, cutoff_second = cutoff
        hour_index = bisect_left(self._hours, cutoff_hour)
        for hour_pos in range(hour_index, len(self._hours)):
            hour = self._hours[hour_pos]
            same_hour = hour == cutoff_hour
            minute_start = bisect_left(self._minutes, cutoff_minute) if same_hour else 0
            for minute_pos in range(minute_start, len(self._minutes)):
                minute = self._minutes[minute_pos]
                same_minute = same_hour and minute == cutoff_minute
                second_index = bisect_left(self._seconds, cutoff_second) if same_minute else 0
                if second_index < len(self._seconds):
                    return datetime(year, month, day, hour, minute, self._seconds[second_index])
        return None

    def next_after(self, now=None, zone=None):
        """Return the first occurrence strictly after an aware datetime."""
        if now is None:
            now = datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be an aware datetime.")
        target = _coerce_zone(zone)
        try:
            local_now = now.astimezone() if target is None else now.astimezone(target)
            now_utc = now.astimezone(timezone.utc)
            minimum = local_now.replace(tzinfo=None, microsecond=0) + timedelta(seconds=1)
        except (OverflowError, OSError, ValueError) as error:
            raise ValueError("now cannot be used in the target timezone.") from error
        start_day = minimum.date()
        first_cutoff = (minimum.hour, minimum.minute, minimum.second)
        last_year = min(start_day.year + MAX_YEARS, 9999)

        for year in range(start_day.year, last_year + 1):
            for month in self._months_sorted:
                if year == start_day.year and month < start_day.month:
                    continue
                last_day = monthrange(year, month)[1]
                first_day = start_day.day if (year == start_day.year and month == start_day.month) else 1
                for day in range(first_day, last_day + 1):
                    weekday = date(year, month, day).weekday()
                    if not self._matches_day(day, weekday):
                        continue
                    cutoff = (first_cutoff if (year == start_day.year and month == start_day.month
                                                and day == start_day.day) else (0, 0, 0))
                    while True:
                        try:
                            wall = self._first_time(year, month, day, cutoff)
                        except (OverflowError, ValueError):
                            wall = None
                        if wall is None:
                            break
                        resolved = _resolve_wall(wall, target)
                        if resolved is not None:
                            try:
                                if resolved.astimezone(timezone.utc) > now_utc:
                                    return resolved
                            except (OverflowError, OSError, ValueError):
                                pass
                        following = wall + timedelta(seconds=1)
                        if following.date() != wall.date():
                            break
                        cutoff = (following.hour, following.minute, following.second)
        raise ValueError(f"Cron expression has no occurrence within {MAX_YEARS} years.")
