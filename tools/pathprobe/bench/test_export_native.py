"""Check the representable path lengths used by the native comparators."""
import unittest

from export_native import validate_native_range


class NativeRangeTests(unittest.TestCase):
    def test_parallel_work_can_exceed_limit(self):
        limit = 2**63 - 1
        durations = {"a": limit - 1, "b": 1, "c": limit}
        validate_native_range(durations, [("a", "b")], [("a", limit - 1), ("c", limit)])

    def test_overflowing_baseline_even_when_edit_would_fit(self):
        with self.assertRaisesRegex(ValueError, "baseline path"):
            validate_native_range({"a": 2**63 - 1, "b": 1}, [("a", "b")], [("b", 0)])

    def test_edit_can_overflow_through_a_noncritical_task(self):
        limit = 2**63 - 1
        with self.assertRaisesRegex(ValueError, "edit to 'b'"):
            validate_native_range({"a": 2, "b": 1, "c": limit}, [("a", "b")], [("b", limit - 1)])
