"""Tests for shadow checkpoints: physical snapshot, exact rewind, symlinks.

Design covered here:
- snapshot: physical copy of the tree, excluding .git and the internal store
- rewind: restores the exact tree AND removes files created afterwards
- symlinks respected: copied as symlinks, never followed
- list(): names of the available checkpoints
"""

import os
from pathlib import Path

import pytest

from warden.core.checkpoints import (
    CheckpointExists,
    CheckpointInfo,
    CheckpointNotFound,
    ShadowCheckpointer,
)


@pytest.fixture
def tree(tmp_path):
    """Simple working tree with subdirectories and a file."""
    root = tmp_path / "work"
    (root / "src").mkdir(parents=True)
    (root / "src" / "main.py").write_text("print('v1')")
    (root / "README.md").write_text("hello")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("gitdir: /elsewhere")
    return root


@pytest.fixture
def ckpt(tree):
    return ShadowCheckpointer(tree)


class TestSnapshot:
    def test_snapshot_returns_info(self, ckpt, tree):
        info = ckpt.snapshot("base")
        assert isinstance(info, CheckpointInfo)
        assert info.name == "base"
        assert info.created_at > 0
        assert info.file_count >= 2

    def test_snapshot_copies_files_physically(self, ckpt, tree):
        ckpt.snapshot("base")
        stored = ckpt.store_dir / "base" / "src" / "main.py"
        assert stored.exists()
        assert stored.read_text() == "print('v1')"

    def test_snapshot_excludes_git(self, ckpt, tree):
        info = ckpt.snapshot("base")
        stored_git = ckpt.store_dir / "base" / ".git"
        assert not stored_git.exists()
        assert ".git" not in info.paths

    def test_snapshot_excludes_store_dir(self, ckpt, tree):
        ckpt.snapshot("first")
        info = ckpt.snapshot("second")
        # the second snapshot does not copy the store (nor the first one inside it)
        assert not (ckpt.store_dir / "second" / ckpt.store_dir.name).exists()
        assert not any(p.startswith(ckpt.store_dir.name) for p in info.paths)

    def test_snapshot_of_empty_tree(self, tmp_path):
        root = tmp_path / "empty"
        root.mkdir()
        ckpt = ShadowCheckpointer(root)
        info = ckpt.snapshot("empty")
        assert info.file_count == 0

    def test_duplicate_snapshot_raises(self, ckpt):
        ckpt.snapshot("base")
        with pytest.raises(CheckpointExists):
            ckpt.snapshot("base")

    def test_snapshot_captures_nested_dirs(self, ckpt, tree):
        (tree / "a" / "b" / "c").mkdir(parents=True)
        (tree / "a" / "b" / "c" / "deep.txt").write_text("deep")
        info = ckpt.snapshot("deep")
        assert "a/b/c/deep.txt" in info.paths
        assert (ckpt.store_dir / "deep" / "a" / "b" / "c" / "deep.txt").exists()


class TestRewind:
    def test_rewind_restores_modified_file(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "src" / "main.py").write_text("print('v2 - corrupted')")
        ckpt.rewind("base")
        assert (tree / "src" / "main.py").read_text() == "print('v1')"

    def test_rewind_restores_deleted_file(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "README.md").unlink()
        ckpt.rewind("base")
        assert (tree / "README.md").read_text() == "hello"

    def test_rewind_removes_files_created_after(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "src" / "new_file.py").write_text("surgery")
        (tree / "injected.txt").write_text("junk")
        ckpt.rewind("base")
        assert not (tree / "src" / "new_file.py").exists()
        assert not (tree / "injected.txt").exists()

    def test_rewind_removes_created_directories(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "junk_dir" / "sub").mkdir(parents=True)
        (tree / "junk_dir" / "sub" / "f.txt").write_text("x")
        ckpt.rewind("base")
        assert not (tree / "junk_dir").exists()

    def test_rewind_preserves_git_dir(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "src" / "extra.py").write_text("x")
        ckpt.rewind("base")
        # .git is never touched: neither copied nor deleted
        assert (tree / ".git" / "config").exists()

    def test_rewind_unknown_checkpoint_raises(self, ckpt):
        with pytest.raises(CheckpointNotFound):
            ckpt.rewind("nope")

    def test_rewind_twice_is_idempotent(self, ckpt, tree):
        ckpt.snapshot("base")
        (tree / "src" / "main.py").write_text("v2")
        ckpt.rewind("base")
        ckpt.rewind("base")
        assert (tree / "src" / "main.py").read_text() == "print('v1')"

    def test_rewind_to_older_checkpoint(self, ckpt, tree):
        ckpt.snapshot("v1")
        (tree / "src" / "main.py").write_text("v2")
        ckpt.snapshot("v2")
        (tree / "src" / "main.py").write_text("v3")
        ckpt.rewind("v1")
        assert (tree / "src" / "main.py").read_text() == "print('v1')"
        # checkpoint v2 is still available
        assert "v2" in ckpt.list()


class TestSymlinks:
    def test_symlink_copied_as_symlink_not_followed(self, ckpt, tree):
        outside = tree.parent / "outside.txt"
        outside.write_text("secret-outside")
        os.symlink(outside, tree / "link.txt")
        info = ckpt.snapshot("withlink")
        stored_link = ckpt.store_dir / "withlink" / "link.txt"
        assert stored_link.is_symlink()
        assert os.readlink(stored_link) == str(outside)
        # the outside content was NOT copied into the snapshot
        assert not (ckpt.store_dir / "withlink" / "outside.txt").exists()

    def test_symlink_survives_rewind(self, ckpt, tree):
        outside = tree.parent / "target.txt"
        outside.write_text("target-content")
        os.symlink(outside, tree / "link.txt")
        ckpt.snapshot("base")
        (tree / "link.txt").unlink()
        (tree / "link.txt").write_text("replaced-with-regular-file")
        ckpt.rewind("base")
        assert (tree / "link.txt").is_symlink()
        assert os.readlink(tree / "link.txt") == str(outside)

    def test_dangling_symlink_handled(self, ckpt, tree):
        os.symlink(tree.parent / "ghost.txt", tree / "dangling")
        info = ckpt.snapshot("dangling")
        assert "dangling" in info.paths
        stored = ckpt.store_dir / "dangling" / "dangling"
        assert stored.is_symlink()


class TestList:
    def test_list_empty_initially(self, ckpt):
        assert ckpt.list() == []

    def test_list_returns_sorted_names(self, ckpt):
        ckpt.snapshot("zebra")
        ckpt.snapshot("alpha")
        ckpt.snapshot("middle")
        assert ckpt.list() == ["alpha", "middle", "zebra"]

    def test_list_excludes_non_checkpoint_files(self, ckpt, tree):
        ckpt.snapshot("real")
        # junk inside the store must not show up as a checkpoint
        (ckpt.store_dir / "not-a-checkpoint.txt").write_text("x")
        assert ckpt.list() == ["real"]
