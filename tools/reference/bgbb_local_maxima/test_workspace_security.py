# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regression tests for the BG/BB study's private workspace and recorder provenance.

usage: python3 tools/reference/bgbb_local_maxima/test_workspace_security.py
"""
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402


class WorkspaceSecurity(unittest.TestCase):
    def setUp(self):
        self.old_umask = os.umask(0o077)
        os.umask(self.old_umask)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = os.path.join(os.path.realpath(self.temporary.name), "workspace")
        self.old_root, self.old_data = check.ROOT, check.DATA
        check.ROOT = self.root
        check.DATA = os.path.join(self.root, "data")

    def tearDown(self):
        check.ROOT, check.DATA = self.old_root, self.old_data
        self.temporary.cleanup()
        os.umask(self.old_umask)

    def test_private_workspace_is_created_and_reused(self):
        check._prepare_workspace()
        self.assertEqual(stat.S_IMODE(os.lstat(self.root).st_mode), 0o700)
        check._prepare_workspace()
        check._private_makedirs(os.path.join(check.DATA, "bases"))
        self.assertTrue(os.path.isdir(os.path.join(check.DATA, "bases")))

    def test_workspace_owned_by_another_account_is_rejected(self):
        os.mkdir(self.root, 0o700)
        owner = os.lstat(self.root).st_uid
        with mock.patch.object(check, "_current_uid", return_value=owner + 1):
            with self.assertRaisesRegex(RuntimeError, "owned by another account"):
                check._prepare_workspace_root(self.root)

    def test_workspace_writable_by_another_account_is_rejected(self):
        os.mkdir(self.root, 0o777)
        os.chmod(self.root, 0o777)
        with self.assertRaisesRegex(RuntimeError, "writable by another account"):
            check._prepare_workspace_root(self.root)

    def test_symlinked_workspace_root_is_rejected(self):
        outside = os.path.join(self.temporary.name, "outside-root")
        os.mkdir(outside)
        os.symlink(outside, self.root)
        with self.assertRaisesRegex(RuntimeError, "not a real directory"):
            check._prepare_workspace_root(self.root)

    def test_symlinked_workspace_parent_is_rejected(self):
        victim = os.path.join(os.path.realpath(self.temporary.name), "victim")
        os.mkdir(victim, 0o700)
        attacker_link = os.path.join(os.path.realpath(self.temporary.name), "attacker-link")
        os.symlink(victim, attacker_link)
        target = os.path.join(attacker_link, "workspace")
        with self.assertRaisesRegex(RuntimeError, "symbolic link"):
            check._prepare_workspace_root(target)
        self.assertFalse(os.path.lexists(os.path.join(victim, "workspace")))

    def test_trusted_root_owned_system_parent_symlink_is_allowed(self):
        root_dir = os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        root_link = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        sticky_tmp = os.stat_result((stat.S_IFDIR | 0o1777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        user_link = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 1000, 1000, 0, 0, 0, 0))
        self.assertTrue(check._trusted_system_symlink(root_dir, root_link))
        self.assertFalse(check._trusted_system_symlink(sticky_tmp, root_link))
        self.assertFalse(check._trusted_system_symlink(root_dir, user_link))

    def test_symlinked_data_is_rejected(self):
        check._prepare_workspace()
        outside = os.path.join(self.temporary.name, "outside")
        os.mkdir(outside)
        os.symlink(outside, check.DATA)
        with self.assertRaisesRegex(RuntimeError, "symbolic link"):
            check._prepare_workspace()

    def test_symlinked_recorder_output_is_rejected_before_build(self):
        check._prepare_workspace()
        check._private_makedirs(check.DATA)
        inp = os.path.join(check.DATA, "input.txt")
        outp = os.path.join(check.DATA, "output.txt")
        Path(inp).write_text("input\n")
        os.symlink(os.path.join(self.temporary.name, "outside.txt"), outp)
        with mock.patch.object(check, "build") as build:
            with self.assertRaisesRegex(RuntimeError, "symbolic link"):
                check.rust("ll", inp, outp)
        build.assert_not_called()

    def test_existing_recorder_is_never_executed(self):
        check._prepare_workspace()
        check._private_makedirs(check.DATA)
        inp = os.path.join(check.DATA, "input.txt")
        outp = os.path.join(check.DATA, "output.txt")
        Path(inp).write_text("input\n")
        old = os.path.join(self.root, "target", "release", "bgbb_maxima")
        os.makedirs(os.path.dirname(old))
        Path(old).write_text("pre-placed\n")
        os.chmod(old, 0o700)

        def fresh_build(target):
            recorder = os.path.join(target, "release", "bgbb_maxima")
            os.makedirs(os.path.dirname(recorder))
            Path(recorder).write_text("fresh\n")
            os.chmod(recorder, 0o700)
            return recorder

        with mock.patch.object(check, "build", side_effect=fresh_build) as build:
            with mock.patch.object(check.subprocess, "run") as run:
                check.rust("ll", inp, outp)
        build.assert_called_once()
        command = run.call_args.args[0]
        self.assertNotEqual(command[0], old)
        self.assertEqual(command[1:], ["ll", inp, outp])


class RecorderBinaryAndPathSecurity(unittest.TestCase):
    def _check_module(self):
        try:
            from tools.reference.bgbb_local_maxima import check

            return check
        except ImportError:
            import check

            return check

    def test_canonical_workspace_root_rejects_control_or_newline(self):
        check = self._check_module()
        for bad in ("bad\npath", "bad\rpath", "bad\x00path"):
            with self.subTest(bad=bad):
                with self.assertRaises(RuntimeError):
                    check._canonical_workspace_root(bad)

    def test_verify_built_recorder_hard_links_and_permissions(self):
        import os
        import tempfile
        from pathlib import Path

        check = self._check_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            target = root / "target"
            rel = target / "release"
            deps = rel / "deps"
            deps.mkdir(parents=True)
            os.chmod(target, 0o700)
            os.chmod(rel, 0o700)
            os.chmod(deps, 0o700)
            exe = rel / "bgbb_maxima"
            exe.write_bytes(b"#!/bin/sh\n")
            os.chmod(exe, 0o755)

            check._verify_built_recorder(exe, target)

            link2 = deps / "bgbb_maxima-123"
            os.link(exe, link2)
            check._verify_built_recorder(exe, target)

            link3 = deps / "bgbb_maxima-456"
            os.link(exe, link3)
            with self.assertRaises(RuntimeError):
                check._verify_built_recorder(exe, target)
            link3.unlink()
            link2.unlink()

            outside = root / "outside"
            os.link(exe, outside)
            with self.assertRaises(RuntimeError):
                check._verify_built_recorder(exe, target)
            outside.unlink()

            os.chmod(exe, 0o775)
            with self.assertRaises(RuntimeError):
                check._verify_built_recorder(exe, target)


if __name__ == "__main__":
    unittest.main()
