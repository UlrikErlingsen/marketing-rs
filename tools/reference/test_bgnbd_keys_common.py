# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of `refresh` in bgnbd_keys_common.py, on copies of tests/fixtures/bgnbd_ordinary_repair.

usage: python3 tools/reference/test_bgnbd_keys_common.py
"""
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bgnbd_keys_common import REPOSITORY, refresh  # noqa: E402

FOLDER = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_ordinary_repair'


class Refresh(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name) / 'key'
        shutil.copytree(FOLDER, self.folder)
        self.previous = (self.folder / 'inputs.json').read_bytes()
        self.cases = json.loads(self.previous)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, cases):
        (self.folder / 'inputs.json').write_text(json.dumps(cases, indent=2) + '\n')

    def run_refresh(self):
        with redirect_stdout(StringIO()):
            refresh(self.folder, previous_inputs=self.previous)
        return json.loads((self.folder / 'manifest.json').read_text())

    def test_an_unchanged_folder_keeps_its_manifest(self):
        before = (self.folder / 'manifest.json').read_text()
        self.run_refresh()
        self.assertEqual((self.folder / 'manifest.json').read_text(), before)

    def test_a_changed_expectation_is_accepted(self):
        self.cases[0]['expect'] = 'refuse' if self.cases[0]['expect'] == 'answer' else 'answer'
        self.write(self.cases)
        manifest = self.run_refresh()
        self.assertNotEqual(manifest['files']['inputs.json']['sha256'],
                            json.loads((FOLDER / 'manifest.json').read_text())['files']['inputs.json']['sha256'])

    def test_a_changed_horizon_is_refused(self):
        self.cases[0]['horizon'] = self.cases[0]['horizon'] + 1.0
        self.write(self.cases)
        with self.assertRaises(SystemExit):
            self.run_refresh()

    def test_a_changed_parameter_in_a_later_case_is_refused(self):
        self.cases[-1]['parameters']['b'] *= 2
        self.write(self.cases)
        with self.assertRaises(SystemExit):
            self.run_refresh()

    def test_a_removed_or_added_case_is_refused(self):
        self.write(self.cases[:-1])
        with self.assertRaises(SystemExit):
            self.run_refresh()
        self.write(self.cases + [self.cases[0]])
        with self.assertRaises(SystemExit):
            self.run_refresh()

    def test_a_new_field_is_refused(self):
        self.cases[1]['note'] = 'x'
        self.write(self.cases)
        with self.assertRaises(SystemExit):
            self.run_refresh()

    def test_a_changed_key_is_refused(self):
        key = self.folder / 'expected.json'
        key.write_text(key.read_text() + ' ')
        with self.assertRaises(SystemExit):
            self.run_refresh()

    def test_an_unknown_earlier_inputs_file_is_refused(self):
        self.cases[0]['expect'] = 'refuse' if self.cases[0]['expect'] == 'answer' else 'answer'
        self.write(self.cases)
        self.previous = b'[]\n'
        with self.assertRaises(SystemExit):
            self.run_refresh()


if __name__ == '__main__':
    unittest.main()
