"""Shadow checkpoints: cheap physical snapshots of the working tree.

Distilled idea (not copied): a "shadow" checkpoint is a full physical copy
of the tree, not a delta. It is cheap to write, easy to verify by digest,
and rewind is deterministic: it restores the EXACT tree of the snapshot
and removes everything created afterwards. Governance operations need an
honest "undo" of the workspace, not a log of intentions.

Design rules:
- The checkpoint store lives inside the tree itself (`.warden-shadow/`)
  but is EXCLUDED from walks: a snapshot never copies itself.
- The root `.git` is excluded too: versioned history lives elsewhere and
  rewind never touches it.
- Symlinks are respected, not followed: they are copied as symlinks with
  their exact target. A symlink to a directory is NOT walked.
- Each snapshot stores a SHA-256 digest of the tree (type + path + content
  hash per file, target per symlink). rewind checks at the end that the
  restored tree reproduces that digest: either it is exact, or it fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

#: Default name of the internal checkpoint store.
DEFAULT_STORE_NAME = ".warden-shadow"

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_RESERVED_NAMES = {".", "..", ".git"}


class CheckpointError(Exception):
    """Base class for checkpoint errors."""


class CheckpointNotFound(CheckpointError):
    """The requested checkpoint does not exist."""


class CheckpointExists(CheckpointError):
    """A checkpoint with that name already exists (never silently overwritten)."""


@dataclass
class CheckpointInfo:
    """Checkpoint metadata: identity, counts and tree digest."""

    name: str
    path: Path
    created_at: float
    file_count: int
    paths: list[str] = field(default_factory=list)
    digest: str = ""


def _hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ShadowCheckpointer:
    """Physical snapshot/rewind of a working tree.

    Usage::

        ckpt = ShadowCheckpointer(Path("/my/project"))
        info = ckpt.snapshot("before-refactor")
        ...
        ckpt.rewind("before-refactor")  # exact tree, leftovers gone
    """

    def __init__(self, dir: Path | str, store_name: str = DEFAULT_STORE_NAME):
        self.root = Path(dir)
        if not self.root.exists():
            raise ValueError(f"Tree does not exist: {self.root}")
        self.store_dir = self.root / store_name
        self._store_name = store_name

    # -- public API ----------------------------------------------------------

    def snapshot(self, name: str) -> CheckpointInfo:
        """Physical copy of the tree (excludes .git and the store) + digest."""
        self._validate_name(name)
        dest = self.store_dir / name
        if dest.exists():
            raise CheckpointExists(f"Checkpoint '{name}' already exists")

        entries = self._walk_tree()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        dest.mkdir(parents=True)
        for kind, rel, extra in entries:
            target = dest / rel
            if kind == "dir":
                target.mkdir(parents=True, exist_ok=True)
            elif kind == "file":
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.root / rel, target)
            elif kind == "link":
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(extra, target)

        created_at = time.time()
        file_count = sum(1 for k, _, _ in entries if k == "file")
        paths = sorted(rel for k, rel, _ in entries if k in ("file", "link"))
        digest = self._digest(entries)
        meta = {
            "name": name,
            "created_at": created_at,
            "file_count": file_count,
            "paths": paths,
            "digest": digest,
        }
        self._meta_path(name).write_text(json.dumps(meta, sort_keys=True))
        return CheckpointInfo(
            name=name, path=dest, created_at=created_at,
            file_count=file_count, paths=paths, digest=digest,
        )

    def rewind(self, name: str) -> CheckpointInfo:
        """Restore the checkpoint's exact tree and remove what was created later.

        Fails (CheckpointError) if the restored tree does not reproduce the
        snapshot digest: a rewind is exact or it is nothing.
        """
        self._validate_name(name)
        snap_dir = self.store_dir / name
        meta_path = self._meta_path(name)
        if not snap_dir.is_dir() or not meta_path.exists():
            raise CheckpointNotFound(f"Checkpoint '{name}' not found")
        meta = json.loads(meta_path.read_text())

        snap_entries = self._walk(snap_dir, skip=frozenset())
        snap_map = {rel: (kind, extra) for kind, rel, extra in snap_entries}
        current_entries = self._walk_tree()
        current_map = {rel: (kind, extra) for kind, rel, extra in current_entries}

        # 1) Remove what was created later (whatever is not in the snapshot).
        #    Deepest first, so that directories end up empty.
        extras = sorted(
            (rel for rel in current_map if rel not in snap_map),
            key=lambda r: r.count(os.sep),
            reverse=True,
        )
        for rel in extras:
            p = self.root / rel
            kind = current_map[rel][0]
            if kind == "dir":
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass

        # 2) Restore what is missing, changed or switched type.
        for rel, (kind, extra) in snap_map.items():
            p = self.root / rel
            cur = current_map.get(rel)
            if cur is not None and cur[0] == kind:
                if kind == "file" and cur[1] != extra:
                    shutil.copy2(snap_dir / rel, p)
                elif kind == "link" and cur[1] != extra:
                    p.unlink()
                    os.symlink(extra, p)
                # identical file/link: leave it alone (rewind without mutations)
                continue
            # Different type or missing: clean up and recreate from the snapshot.
            if cur is not None:
                if cur[0] == "dir":
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        p.unlink()
                    except FileNotFoundError:
                        pass
            if kind == "dir":
                p.mkdir(parents=True, exist_ok=True)
            elif kind == "file":
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(snap_dir / rel, p)
            elif kind == "link":
                p.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(extra, p)

        # 3) Final check: the digest of the restored tree must match.
        final_entries = self._walk_tree()
        final_digest = self._digest(final_entries)
        if final_digest != meta["digest"]:
            raise CheckpointError(
                f"Rewind verification failed for '{name}': "
                f"tree digest {final_digest[:12]}... != snapshot {meta['digest'][:12]}..."
            )
        return CheckpointInfo(
            name=name, path=snap_dir, created_at=meta["created_at"],
            file_count=meta["file_count"], paths=meta["paths"], digest=final_digest,
        )

    def list(self) -> list[str]:
        """Names of the available checkpoints, sorted."""
        if not self.store_dir.is_dir():
            return []
        return sorted(p.name for p in self.store_dir.iterdir() if p.is_dir())

    # -- internos ---------------------------------------------------------------

    def _meta_path(self, name: str) -> Path:
        return self.store_dir / f"{name}.meta.json"

    def _validate_name(self, name: str) -> None:
        if not _NAME_PATTERN.match(name) or name in _RESERVED_NAMES or name == self._store_name:
            raise ValueError(f"Invalid checkpoint name: {name!r}")

    def _walk_tree(self) -> list[tuple[str, str, str]]:
        """Walk the governed tree: excludes the root .git and the store."""
        skip = frozenset({self.store_dir, self.root / ".git"})
        return self._walk(self.root, skip=skip)

    def _walk(self, root: Path, skip: frozenset[Path]) -> list[tuple[str, str, str]]:
        """Return (kind, relpath, extra) sorted by relpath.

        kind ∈ {dir, file, link}; extra = content hash (file) or symlink
        target (link). Symlinks are inspected BEFORE the type: they are
        never followed nor walked.
        """
        entries: list[tuple[str, str, str]] = []
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                it = os.scandir(current)
            except OSError:
                continue
            with it:
                for e in it:
                    p = Path(e.path)
                    if p in skip:
                        continue
                    rel = str(p.relative_to(root))
                    if e.is_symlink():
                        entries.append(("link", rel, os.readlink(e.path)))
                    elif e.is_file():
                        entries.append(("file", rel, _hash_file(p)))
                    elif e.is_dir():
                        entries.append(("dir", rel, ""))
                        stack.append(p)
        entries.sort(key=lambda t: t[1])
        return entries

    @staticmethod
    def _digest(entries: list[tuple[str, str, str]]) -> str:
        """Deterministic SHA-256 of the tree: type + path + content/target."""
        lines = sorted(f"{kind}:{rel}:{extra}" for kind, rel, extra in entries)
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
