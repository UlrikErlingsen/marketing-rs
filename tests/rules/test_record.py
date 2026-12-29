# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of the coverage check in record.py. Run from the repository root with
python3 -B -m unittest tests/rules/test_record.py"""

import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("record", Path(__file__).with_name("record.py"))
record = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(record)


class CoverageCheck(unittest.TestCase):
    api = {"a::one", "a::two", "b::three"}

    def refuses(self, message, covered, listed, complete=False):
        with self.assertRaisesRegex(ValueError, message):
            record.check_paths(self.api, covered, listed, complete)

    def test_each_path_in_a_rule_or_on_the_list(self):
        record.check_paths(self.api, {"a::one", "a::two"}, {"b::three"})
        record.check_paths(self.api, self.api, set(), complete=True)

    def test_path_in_neither(self):
        self.refuses(r"without a rule: \['b::three'\]", {"a::one", "a::two"}, set())

    def test_path_in_both(self):
        self.refuses(r"remove from the list: \['a::one'\]", {"a::one", "a::two"}, {"a::one", "b::three"})

    def test_listed_path_that_does_not_exist(self):
        self.refuses(r"but not public: \['b::gone'\]", self.api, {"b::gone"})

    def test_rule_for_a_path_that_does_not_exist(self):
        self.refuses(r"In a rule but not public: \['b::gone'\]", self.api | {"b::gone"}, set())

    def test_complete_refuses_a_list_with_a_path(self):
        self.refuses(r"1 public paths still have no rule: \['b::three'\]",
                     {"a::one", "a::two"}, {"b::three"}, complete=True)

    def test_list_file(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "list.txt"
            file.write_text("# note\n\na::one\nb::three\n", encoding="utf-8")
            self.assertEqual(record.not_covered(file), {"a::one", "b::three"})
            for text in ("b::three\na::one\n", "a::one\na::one\n"):
                file.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "once, in sorted order"):
                    record.not_covered(file)

    def test_section_disappears_with_an_empty_list(self):
        index = {"file::rule": ("Claim.", ["a::one"])}
        counts = {"file::rule": 1}
        self.assertIn("`b::three`", record.render(index, counts, {"b::three"}))
        self.assertNotIn("without a generated rule", record.render(index, counts, set()))


if __name__ == "__main__":
    unittest.main()
