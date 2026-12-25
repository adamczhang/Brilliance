"""Cron parsing and next-occurrence tests, including DST edge cases."""

import sys
import unittest
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from goose_cron import Cron


class USCentral(tzinfo):
    """A small US Central DST zone for deterministic tests without tzdata."""

    STD = timedelta(hours=-6)
    DST = timedelta(hours=-5)

    @staticmethod
    def _nth_sunday(year, month, nth):
        first = date(year, month, 1)
        offset = (6 - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (nth - 1))

    def _transitions(self, year):
        spring_day = self._nth_sunday(year, 3, 2)
        fall_day = self._nth_sunday(year, 11, 1)
        spring_utc = datetime.combine(spring_day, time(8, 0))
        fall_utc = datetime.combine(fall_day, time(7, 0))
        return spring_day, fall_day, spring_utc, fall_utc

    def utcoffset(self, dt):
        if dt is None:
            return self.STD
        naive = dt.replace(tzinfo=None)
        spring_day, fall_day, _, _ = self._transitions(naive.year)
        if naive.date() < spring_day:
            return self.STD
        if naive.date() == spring_day:
            if naive.time() < time(2, 0):
                return self.STD
            if naive.time() < time(3, 0):
                return self.STD if dt.fold == 0 else self.DST
            return self.DST
        if naive.date() < fall_day:
            return self.DST
        if naive.date() == fall_day:
            if naive.time() < time(1, 0):
                return self.DST
            if naive.time() < time(2, 0):
                return self.DST if dt.fold == 0 else self.STD
            return self.STD
        return self.STD

    def dst(self, dt):
        if dt is None:
            return timedelta(0)
        return self.utcoffset(dt) - self.STD

    def tzname(self, dt):
        if dt is None:
            return "CST"
        return "CDT" if self.utcoffset(dt) == self.DST else "CST"

    def fromutc(self, dt):
        naive_utc = dt.replace(tzinfo=None)
        spring_day, fall_day, spring_utc, fall_utc = self._transitions(naive_utc.year)
        offset = self.DST if spring_utc <= naive_utc < fall_utc else self.STD
        local = naive_utc + offset
        fold = 0
        if offset == self.STD and local.date() == fall_day and time(1, 0) <= local.time() < time(2, 0):
            fold = 1
        return local.replace(tzinfo=self, fold=fold)


ZONE = USCentral()


class CronTests(unittest.TestCase):
    def test_five_field_is_local_wall_time_and_strictly_later(self):
        cron = Cron("0 9 * * *")
        self.assertEqual(
            cron.next_after(datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc),
        )
        exact = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
        self.assertEqual(
            cron.next_after(exact, timezone.utc),
            datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            cron.next_after(datetime(2026, 1, 1, 8, 59, 59, 999999, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            cron.next_after(datetime(2026, 1, 1, 9, 0, 0, 1, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc),
        )

    def test_six_field_seconds_and_efficient_jumps(self):
        cron = Cron("*/15 * * * * *")
        now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(cron.next_after(now, timezone.utc), datetime(2026, 1, 1, 0, 0, 15, tzinfo=timezone.utc))
        now = datetime(2026, 1, 1, 0, 0, 15, tzinfo=timezone.utc)
        self.assertEqual(cron.next_after(now, timezone.utc), datetime(2026, 1, 1, 0, 0, 30, tzinfo=timezone.utc))
        now = datetime(2026, 1, 1, 0, 0, 59, tzinfo=timezone.utc)
        self.assertEqual(cron.next_after(now, timezone.utc), datetime(2026, 1, 1, 0, 1, 0, tzinfo=timezone.utc))

        specific = Cron("30 0 9 * * *")
        self.assertEqual(
            specific.next_after(datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 1, 9, 0, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(
            specific.next_after(datetime(2026, 1, 1, 9, 0, 30, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 2, 9, 0, 30, tzinfo=timezone.utc),
        )
        yearly = Cron("0 0 0 1 1 *")
        self.assertEqual(
            yearly.next_after(datetime(2026, 12, 24, 13, 32, 5, tzinfo=timezone.utc), timezone.utc),
            datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        )

    def test_lists_ranges_steps_and_names(self):
        every_ten = Cron("0-30/10 8 * * *")
        now = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
        self.assertEqual(every_ten.next_after(now, timezone.utc), datetime(2026, 1, 1, 8, 10, tzinfo=timezone.utc))
        now = datetime(2026, 1, 1, 8, 30, tzinfo=timezone.utc)
        self.assertEqual(every_ten.next_after(now, timezone.utc), datetime(2026, 1, 2, 8, 0, tzinfo=timezone.utc))

        weekdays = Cron("0 0 * * MON-FRI")
        friday = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)
        self.assertEqual(weekdays.next_after(friday, timezone.utc), datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc))

        sunday = Cron("0 0 * * SUN")
        monday = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(sunday.next_after(monday, timezone.utc), datetime(2026, 1, 11, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(
            Cron("0 0 * * 7").next_after(monday, timezone.utc),
            datetime(2026, 1, 11, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 * * 5-7").next_after(friday, timezone.utc),
            datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 * * FRI-SUN").next_after(friday, timezone.utc),
            datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 * * SUN-SUN").next_after(friday, timezone.utc),
            datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc),
        )

        january = Cron("0 0 1 JAN *")
        self.assertEqual(
            january.next_after(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc), timezone.utc),
            datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 1 jan *").next_after(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc), timezone.utc),
            datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        )

        days = Cron("0 0 1,15 * *")
        self.assertEqual(
            days.next_after(datetime(2026, 1, 2, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 15, tzinfo=timezone.utc),
        )
        self.assertEqual(
            days.next_after(datetime(2026, 1, 15, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 2, 1, tzinfo=timezone.utc),
        )

        stepped_days = Cron("0 0 */10 * *")
        self.assertEqual(
            stepped_days.next_after(datetime(2026, 1, 2, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 11, tzinfo=timezone.utc),
        )
        self.assertEqual(
            stepped_days.next_after(datetime(2026, 1, 22, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 31, tzinfo=timezone.utc),
        )
        self.assertEqual(
            stepped_days.next_after(datetime(2026, 1, 31, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 2, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(
            stepped_days.next_after(datetime(2026, 2, 2, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 2, 11, tzinfo=timezone.utc),
        )

        single_step = Cron("5/20 * * * *")
        self.assertEqual(
            single_step.next_after(datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 1, 0, 25, tzinfo=timezone.utc),
        )
        self.assertEqual(
            single_step.next_after(datetime(2026, 1, 1, 0, 45, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 1, 1, 5, tzinfo=timezone.utc),
        )

    def test_day_of_month_and_day_of_week_rule(self):
        either = Cron("0 0 1 * MON")
        new_year = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(either.next_after(new_year, timezone.utc), datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(
            either.next_after(datetime(2026, 1, 26, 0, 0, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 31 * *").next_after(datetime(2026, 4, 1, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 5, 31, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 * * TUE").next_after(datetime(2026, 1, 5, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 6, tzinfo=timezone.utc),
        )
        self.assertEqual(
            Cron("0 0 * * *").next_after(datetime(2026, 1, 1, 12, tzinfo=timezone.utc), timezone.utc),
            datetime(2026, 1, 2, tzinfo=timezone.utc),
        )

    def test_leap_day_and_impossible_dates(self):
        leap = Cron("0 0 29 2 *")
        self.assertEqual(
            leap.next_after(datetime(2026, 3, 1, tzinfo=timezone.utc), timezone.utc),
            datetime(2028, 2, 29, tzinfo=timezone.utc),
        )
        self.assertEqual(
            leap.next_after(datetime(2097, 3, 1, tzinfo=timezone.utc), timezone.utc),
            datetime(2104, 2, 29, tzinfo=timezone.utc),
        )
        for expression in ("0 0 31 2 *", "0 0 30 2 *", "0 0 31 4 *"):
            with self.assertRaises(ValueError):
                Cron(expression).next_after(datetime(2026, 1, 1, tzinfo=timezone.utc), timezone.utc)

    def test_invalid_and_unsupported_syntax(self):
        invalid = [
            "", "   ", "* * * *", "* * * * * * *", "60 * * * * *", "* 60 * * * *",
            "* * 24 * * *", "* * * 0 * *", "* * * 32 * *", "* * * * 0 *", "* * * * 13 *",
            "* * * * * 8", "*/0 * * * *", "* */0 * * * *", "1-5/0 * * * *", "5-1 * * * *",
            "1--5 * * * *", "1,,2 * * * *", ",1 * * * *", "1, * * * *", "/5 * * * *",
            "*/ * * * *", "*/5/2 * * * *", "FOO * * * * *", "* * * * FOO *", "* * * * * FOO",
            "? * * * * *", "0 0 L * * *", "0 0 * * 5#3", "@daily", "1.5 * * * * *",
            "-1 * * * * *", "* * * * * -1", "* * * * 1-5-6 *", "1- * * * * *", "-1 * * * * *",
            "SUN * * * * *",
        ]
        for expression in invalid:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    Cron(expression)
        for value in (None, 42, b"* * * * *"):
            with self.assertRaises(ValueError):
                Cron(value)

    def test_naive_now_is_rejected(self):
        with self.assertRaises(ValueError):
            Cron("* * * * *").next_after(datetime(2026, 1, 1, 0, 0))

    def test_system_local_spring_gap_is_skipped(self):
        # Exercise the same implicit system zone as Desktop without modifying TZ.
        before = datetime(2026, 3, 8, 1, 30).astimezone()
        after = datetime(2026, 3, 8, 3, 30).astimezone()
        if after.utcoffset() - before.utcoffset() != timedelta(hours=1):
            self.skipTest("System zone has no US spring-forward gap")
        result = Cron("30 2 * * *").next_after(before)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 3, 9, 2, 30))

    def test_dst_spring_gap_is_skipped(self):
        daily = Cron("30 2 * * *")
        now = datetime(2026, 3, 8, 1, 0, tzinfo=ZONE, fold=0)
        result = daily.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 3, 9, 2, 30))
        self.assertEqual(result.utcoffset(), timedelta(hours=-5))

        every_minute = Cron("0 * * * *")
        now = datetime(2026, 3, 8, 1, 59, tzinfo=ZONE, fold=0)
        result = every_minute.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 3, 8, 3, 0))
        self.assertEqual(result.utcoffset(), timedelta(hours=-5))
        self.assertEqual(result.astimezone(timezone.utc) - now.astimezone(timezone.utc), timedelta(minutes=1))

        every_second = Cron("* * * * * *")
        now = datetime(2026, 3, 8, 1, 59, 59, tzinfo=ZONE, fold=0)
        result = every_second.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 3, 8, 3, 0))
        self.assertEqual(result.astimezone(timezone.utc) - now.astimezone(timezone.utc), timedelta(seconds=1))

        two_hours = Cron("30 2,3 * * *")
        now = datetime(2026, 3, 8, 1, 0, tzinfo=ZONE, fold=0)
        result = two_hours.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 3, 8, 3, 30))

    def test_dst_repeated_hour_uses_first_fold_only(self):
        daily = Cron("30 1 * * *")
        before = datetime(2026, 11, 1, 0, 30, tzinfo=ZONE, fold=0)
        first = daily.next_after(before, ZONE)
        self.assertEqual(first.replace(tzinfo=None), datetime(2026, 11, 1, 1, 30))
        self.assertEqual(first.utcoffset(), timedelta(hours=-5))
        self.assertEqual(first.fold, 0)

        from_first = daily.next_after(first, ZONE)
        self.assertEqual(from_first.replace(tzinfo=None), datetime(2026, 11, 2, 1, 30))
        self.assertEqual(from_first.utcoffset(), timedelta(hours=-6))

        second_fold = datetime(2026, 11, 1, 1, 30, tzinfo=ZONE, fold=1)
        self.assertEqual(second_fold.utcoffset(), timedelta(hours=-6))
        from_second = daily.next_after(second_fold, ZONE)
        self.assertEqual(from_second.replace(tzinfo=None), datetime(2026, 11, 2, 1, 30))
        self.assertEqual(from_second.utcoffset(), timedelta(hours=-6))

        quarter = Cron("*/15 * * * *")
        now = datetime(2026, 11, 1, 1, 45, tzinfo=ZONE, fold=0)
        result = quarter.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 11, 1, 2, 0))
        self.assertEqual(result.utcoffset(), timedelta(hours=-6))
        self.assertEqual(result.astimezone(timezone.utc) - now.astimezone(timezone.utc), timedelta(minutes=75))

        every_second = Cron("* * * * * *")
        now = datetime(2026, 11, 1, 1, 59, 59, tzinfo=ZONE, fold=0)
        result = every_second.next_after(now, ZONE)
        self.assertEqual(result.replace(tzinfo=None), datetime(2026, 11, 1, 2, 0))
        self.assertEqual(result.astimezone(timezone.utc) - now.astimezone(timezone.utc),
                         timedelta(hours=1, seconds=1))

    def test_fixed_offset_and_none_zone(self):
        fixed = timezone(timedelta(hours=5, minutes=30))
        cron = Cron("0 0 * * *")
        now = datetime(2026, 1, 1, 23, 0, tzinfo=timezone.utc)
        self.assertEqual(
            cron.next_after(now, fixed),
            datetime(2026, 1, 3, 0, 0, tzinfo=fixed),
        )
        local = cron.next_after(now)
        self.assertIsNotNone(local.tzinfo)
        next_day = now.astimezone().date() + timedelta(days=1)
        self.assertEqual(local, datetime.combine(next_day, time(0, 0)).astimezone())
        self.assertGreater(local.astimezone(timezone.utc), now)


if __name__ == "__main__":
    unittest.main()
