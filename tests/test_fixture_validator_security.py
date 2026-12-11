"""Regression checks for fixture validation under optimized Python."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPTIMIZATION_ERROR = 'validation requires assertions enabled; optimized Python is not supported'


def has_mpmath():
    return importlib.util.find_spec('mpmath') is not None


class FixtureValidatorSecurityTests(unittest.TestCase):
    def test_beta_binomial_tampering_fails_under_optimization(self):
        source = ROOT / 'tests/fixtures/beta_binomial/public'
        valid = subprocess.run(
            [sys.executable, '-O', str(source / 'verify.py')],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn('Verified', valid.stdout)
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            shutil.copytree(source, bundle)
            (bundle / 'README.md').write_bytes((bundle / 'README.md').read_bytes() + b'\n')
            result = subprocess.run(
                [sys.executable, '-O', str(bundle / 'verify.py')],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Verified', result.stdout)

    def test_assertion_based_validators_refuse_optimization(self):
        validators = [
            'tests/fixtures/ets/validate.py',
            'tests/fixtures/tsb/validate.py',
            'tests/fixtures/gamma_gamma/validate.py',
        ]
        for relative_path in validators:
            with self.subTest(validator=relative_path):
                result = subprocess.run(
                    [sys.executable, '-O', str(ROOT / relative_path), '--help'],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(OPTIMIZATION_ERROR, result.stderr)

    def test_gamma_gamma_generator_refuses_optimization(self):
        result = subprocess.run(
            [sys.executable, '-O', str(ROOT / 'tests/fixtures/gamma_gamma/generate.py'), '--help'],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Run without optimization', result.stderr)

    def test_pareto_nbd_tampering_fails_under_optimization(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            shutil.copytree(ROOT / 'tests/fixtures/pareto_nbd', bundle)
            target = bundle / 'fixed-expected.json'
            data = json.loads(target.read_text(encoding='utf-8'))
            data[0]['independent']['log_likelihood'] = '0.0'
            target.write_text(json.dumps(data), encoding='utf-8')
            for flags in ([], ['-O']):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [sys.executable, '-B', *flags, str(bundle / 'validate.py'), '--bundle', str(bundle)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn('"passed"', result.stdout)

    def test_manifest_mode_validators_reject_tampering_under_optimization(self):
        for rel_fixture, rel_validator, key_file in (
            ('tests/fixtures/pareto_nbd_det', 'tests/fixtures/pareto_nbd_det/validate.py', 'expected.json'),
            ('tests/fixtures/exponential_gamma', 'tests/fixtures/exponential_gamma/validate.py', 'expected.json'),
        ):
            if not has_mpmath():
                continue
            with self.subTest(validator=rel_validator), tempfile.TemporaryDirectory() as directory:
                tree = Path(directory)
                dst_fix = tree / rel_fixture
                dst_fix.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ROOT / rel_fixture, dst_fix)
                (dst_fix / key_file).write_bytes((dst_fix / key_file).read_bytes() + b' ')
                result = subprocess.run(
                    [sys.executable, '-B', '-O', str(dst_fix / 'validate.py'), '--manifest'],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('"passed"', result.stdout)

    @unittest.skipUnless(has_mpmath(), 'requires mpmath')
    def test_mpmath_validators_reject_tampered_answers_under_optimization(self):
        cases = (
            ('tests/fixtures/bgnbd_near_one', 'tests/fixtures/bgnbd_near_one/validate.py', 'expected.json',
             lambda d: d['cases'][0]['predictions'][0].__setitem__('expected_purchases', -999.0)),
            ('tests/fixtures/bgnbd_large_r', 'tests/fixtures/bgnbd_large_r/validate.py', 'expected.json',
             lambda d: d['cases'][0]['predictions'][0].__setitem__('expected_purchases', -999.0)),
            ('tests/fixtures/sbg_covariance', 'tools/reference/sbg_covariance/validate.py', 'key.json',
             lambda d: d['estimates'].__setitem__(0, '999.0')),
            ('tests/fixtures/bgnbd_synthetic_history', 'tools/reference/bgnbd_synthetic_history/validate.py', 'key.json',
             lambda d: d['predictions'][0].__setitem__('expected_purchases', '999.0')),
        )
        for rel_fix, rel_val, key_name, mutate in cases:
            with self.subTest(validator=rel_val), tempfile.TemporaryDirectory() as directory:
                tree = Path(directory)
                dst_fix = tree / rel_fix
                dst_fix.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ROOT / rel_fix, dst_fix)
                dst_val = tree / rel_val
                dst_val.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel_val, dst_val)
                key_path = dst_fix / key_name
                obj = json.loads(key_path.read_text(encoding='utf-8'))
                mutate(obj)
                key_path.write_text(json.dumps(obj), encoding='utf-8')
                result = subprocess.run(
                    [sys.executable, '-B', '-O', str(dst_val)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('"passed"', result.stdout)

    def test_bgbb_fit_budget_tampering_fails_with_and_without_optimization(self):
        source = ROOT / 'tests/fixtures/bgbb_fit_budget'
        validator = ROOT / 'tools/reference/bgbb_fit_budget/validate.py'
        for flags in ([], ['-O']):
            valid = subprocess.run(
                [sys.executable, *flags, str(validator), str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertIn('Verified', valid.stdout)
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bgbb_fit_budget'
            shutil.copytree(source, bundle)
            (bundle / 'expected.json').write_bytes(
                (bundle / 'expected.json').read_bytes().replace(b'1976', b'1977', 1)
            )
            for flags in ([], ['-O']):
                result = subprocess.run(
                    [sys.executable, *flags, str(validator), str(bundle)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Validation failed', result.stderr)


if __name__ == '__main__':
    unittest.main()
