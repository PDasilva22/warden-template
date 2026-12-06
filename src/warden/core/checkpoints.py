"""Shadow checkpoints: instantáneas físicas baratas del árbol de trabajo.

Idea destilada (no copiada): un checkpoint "shadow" es una copia física
completa del árbol, no un delta. Es barato de escribir, fácil de verificar
por digest, y el rewind es determinista: restaura el árbol EXACTO del
snapshot y elimina todo lo creado después. Las operaciones de gobernanza
necesitan un "undo" honesto del workspace, no un log de intenciones.

Reglas de diseño:
- El almacén de checkpoints vive dentro del propio árbol
  (`.warden-shadow/`) pero está EXCLUIDO de los walks: un snapshot nunca
  se copia a sí mismo.
- `.git` de la raíz se excluye igual: la historia versionada vive en otro
  sitio y rewind nunca la toca.
- Los symlinks se respetan, no se siguen: se copian como symlinks con su
  target exacto. Un symlink a un directorio NO se recorre.
- Cada snapshot guarda un digest SHA-256 del árbol (tipo + ruta + hash de
  contenido por archivo, target por symlink). rewind verifica al final que
  el árbol restaurado reproduce ese digest: o es exacto, o falla.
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

#: Nombre por defecto del almacén interno de checkpoints.
DEFAULT_STORE_NAME = ".warden-shadow"

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_RESERVED_NAMES = {".", "..", ".git"}


class CheckpointError(Exception):
    """Base de los errores de checkpoints."""


class CheckpointNotFound(CheckpointError):
    """El checkpoint pedido no existe."""


class CheckpointExists(CheckpointError):
    """Ya existe un checkpoint con ese nombre (no se pisca en silencio)."""


@dataclass
class CheckpointInfo:
    """Metadatos de un checkpoint: identidad, conteos y digest del árbol."""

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
    """Snapshot/rewind físico de un árbol de trabajo.

    Uso::

        ckpt = ShadowCheckpointer(Path("/mi/proyecto"))
        info = ckpt.snapshot("antes-del-refactor")
        ...
        ckpt.rewind("antes-del-refactor")  # árbol exacto, basura fuera
    """

    def __init__(self, dir: Path | str, store_name: str = DEFAULT_STORE_NAME):
        self.root = Path(dir)
        if not self.root.exists():
            raise ValueError(f"Tree does not exist: {self.root}")
        self.store_dir = self.root / store_name
        self._store_name = store_name

    # -- API pública ---------------------------------------------------------

    def snapshot(self, name: str) -> CheckpointInfo:
        """Copia física del árbol (excluye .git y el almacén) + digest."""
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
        """Restaura el árbol exacto del checkpoint y elimina lo creado después.

        Falla (CheckpointError) si el árbol restaurado no reproduce el digest
        del snapshot: el rewind es exacto o no es.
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

        # 1) Eliminar lo creado después (lo que no está en el snapshot).
        #    De más profundo a menos para que los dirs queden vacíos.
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

        # 2) Restaurar lo que falta, cambió o mudou de tipo.
        for rel, (kind, extra) in snap_map.items():
            p = self.root / rel
            cur = current_map.get(rel)
            if cur is not None and cur[0] == kind:
                if kind == "file" and cur[1] != extra:
                    shutil.copy2(snap_dir / rel, p)
                elif kind == "link" and cur[1] != extra:
                    p.unlink()
                    os.symlink(extra, p)
                # file/link idénticos: no se toca (rewind sin mutations)
                continue
            # Tipo distinto o ausente: limpiar y recrear desde el snapshot.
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

        # 3) Verificación final: el digest del árbol restaurado debe matchear.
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
        """Nombres de checkpoints disponibles, ordenados."""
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
        """Walk del árbol gobernado: excluye .git de la raíz y el almacén."""
        skip = frozenset({self.store_dir, self.root / ".git"})
        return self._walk(self.root, skip=skip)

    def _walk(self, root: Path, skip: frozenset[Path]) -> list[tuple[str, str, str]]:
        """Devuelve (kind, relpath, extra) ordenado por relpath.

        kind ∈ {dir, file, link}; extra = hash de contenido (file) o target
        del symlink (link). Los symlinks se inspeccionan ANTES de tipo:
        nunca se siguen ni se recorren.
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
        """SHA-256 determinista del árbol: tipo + ruta + contenido/target."""
        lines = sorted(f"{kind}:{rel}:{extra}" for kind, rel, extra in entries)
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
