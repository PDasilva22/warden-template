"""Inbox HOTL (human-over-the-loop) no bloqueante con efectos exactly-once.

Flujo: ``post`` → ``drain`` (marca EN_PROCESO) → procesar → ``confirm``
(marca APLICADO). Nada bloquea: ``drain`` devuelve lo que haya y sigue.

La durabilidad sigue la filosofía del bus: log JSONL append-only con fsync;
cada cambio de estado añade un registro y el replay se queda con el último
registro por id. El *exactly-once* de los efectos se achieved con un
``EffectLog`` aparte:

- El procesador ejecuta el efecto y lo registra en el EffectLog.
- Si el proceso crashea entre ejecutar y ``confirm``, ``recover()`` ve el
  efecto registrado y marca la señal APLICADO sin re-ejecutar.
- Si crashea antes de registrar, la señal queda IN_DOUBT: se desconoce si
  el efecto ocurrió, y se surfacea para decisión humana/agéntica.

Ideas destiladas de patrones industriales (transaccionalidad outbox, idempotency
keys de pasarelas de pago, two-phase commit) — código 100% original.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class SignalError(Exception):
    """Error genérico del inbox de señales."""


class InvalidTransitionError(SignalError):
    """La transición de estado solicitada no está permitida."""


class SignalState(str, Enum):
    """Estados del ciclo de vida de una señal HOTL."""

    PENDIENTE = "pendiente"
    EN_PROCESO = "en_proceso"
    APLICADO = "aplicado"
    IN_DOUBT = "in_doubt"


@dataclass
class Signal:
    """Una señal HOTL persistible.

    Attributes:
        id: identificador único (hex de uuid4).
        sender: quién emitió la señal (usuario, agente, herramienta).
        payload: datos libres de la señal.
        state: estado actual del ciclo de vida.
        timestamp: epoch del último cambio de estado registrado.
    """

    id: str
    sender: str
    payload: dict[str, Any]
    state: SignalState
    timestamp: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.id,
                "sender": self.sender,
                "payload": self.payload,
                "state": self.state.value,
                "timestamp": self.timestamp,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, line: str) -> "Signal":
        data = json.loads(line)
        return cls(
            id=data["id"],
            sender=data["sender"],
            payload=data.get("payload", {}),
            state=SignalState(data["state"]),
            timestamp=data.get("timestamp", 0.0),
        )


class EffectLog:
    """Log append-only de efectos ya ejecutados (idempotency keys).

    ``record(key)`` devuelve ``False`` si la key ya estaba registrada:
    así un reintento tras crash nunca duplica el efecto.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[str] = set()
        self._restore()

    def _restore(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._keys.add(rec["key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # línea corrupta: el log es append-only, se ignora

    def has(self, key: str) -> bool:
        """``True`` si el efecto con esta key ya se registró."""
        return key in self._keys

    def record(self, key: str) -> bool:
        """Registra el efecto. ``False`` si ya estaba (duplicado evitado)."""
        if key in self._keys:
            return False
        rec = {"key": key, "timestamp": time.time()}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._keys.add(key)
        return True

    def keys(self) -> set[str]:
        """Copia del conjunto de keys registradas."""
        return set(self._keys)


class SignalInbox:
    """Inbox HOTL no bloqueante con exactly-once vía EffectLog.

    Usage::

        inbox = SignalInbox(path=Path("runs/run-001/signals.jsonl"))
        sig = inbox.post(sender="user", payload={"action": "deploy"})
        batch = inbox.drain()          # marca EN_PROCESO, no bloquea
        ...procesar cada señal...
        inbox.confirm(sig.id)          # marca APLICADO + registra efecto
        # tras un crash:
        inbox.recover()                # reconcilia EN_PROCESO vs EffectLog
        inbox.in_doubt()               # señales cuyo efecto es desconocido
    """

    def __init__(self, path: Path | str, effect_log_path: Path | str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if effect_log_path is None:
            effect_log_path = self.path.with_name(self.path.stem + ".effects.jsonl")
        self.effects = EffectLog(effect_log_path)
        self._signals: dict[str, Signal] = {}
        self._order: list[str] = []
        self._restore()

    # -- persistencia ----------------------------------------------------

    def _restore(self) -> None:
        """Reconstruye el estado replayeando el log (último registro gana)."""
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    sig = Signal.from_json(line)
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue  # línea corrupta: se ignora, el log sigue siendo verdad
                if sig.id not in self._signals:
                    self._order.append(sig.id)
                self._signals[sig.id] = sig

    def _append(self, sig: Signal) -> None:
        """Añade un registro de estado al log con fsync antes de returning."""
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(sig.to_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._signals[sig.id] = sig

    # -- API pública -----------------------------------------------------

    def post(self, sender: str, payload: dict[str, Any] | None = None) -> Signal:
        """Crea y persiste una señal en estado PENDIENTE."""
        sig = Signal(
            id=uuid.uuid4().hex,
            sender=sender,
            payload=payload or {},
            state=SignalState.PENDIENTE,
            timestamp=time.time(),
        )
        self._order.append(sig.id)
        self._append(sig)
        return sig

    def drain(self) -> list[Signal]:
        """Devuelve todas las PENDIENTES y las marca EN_PROCESO.

        No bloqueante: si no hay nada, devuelve ``[]`` inmediatamente.
        """
        out: list[Signal] = []
        for sid in self._order:
            sig = self._signals[sid]
            if sig.state == SignalState.PENDIENTE:
                sig.state = SignalState.EN_PROCESO
                self._append(sig)
                out.append(sig)
        return out

    def confirm(self, signal_id: str) -> Signal:
        """Marca la señal APLICADO con garantía exactly-once.

        Registra el efecto en el EffectLog *antes* de materializar el estado
        APLICADO: si el proceso crashea en medio, ``recover()`` reconcilia sin
        re-ejecutar. Es idempotente: confirmar dos veces no duplica el efecto.
        """
        sig = self._signals.get(signal_id)
        if sig is None:
            raise SignalError(f"señal desconocida: {signal_id}")
        if sig.state == SignalState.APLICADO:
            return sig  # idempotente
        if sig.state not in (SignalState.EN_PROCESO, SignalState.IN_DOUBT):
            raise InvalidTransitionError(
                f"no se puede confirmar una señal en estado {sig.state.value}"
            )
        self.effects.record(signal_id)
        sig.state = SignalState.APLICADO
        self._append(sig)
        return sig

    def recover(self) -> list[Signal]:
        """Reconcilia señales EN_PROCESO contra el EffectLog (post-crash).

        - Efecto registrado → APLICADO (ya ocurrió; no re-ejecutar).
        - Efecto no registrado → IN_DOUBT (se desconoce si ocurrió; se
          surfacea para decisión humana/agéntica vía ``in_doubt()``).
        """
        moved: list[Signal] = []
        for sid in self._order:
            sig = self._signals[sid]
            if sig.state != SignalState.EN_PROCESO:
                continue
            if self.effects.has(sid):
                sig.state = SignalState.APLICADO
            else:
                sig.state = SignalState.IN_DOUBT
            self._append(sig)
            moved.append(sig)
        return moved

    def in_doubt(self) -> list[Signal]:
        """Señales cuyo efecto es desconocido (necesitan juicio humano)."""
        return [
            self._signals[sid]
            for sid in self._order
            if self._signals[sid].state == SignalState.IN_DOUBT
        ]

    def pending(self) -> list[Signal]:
        """Señales pendientes de drenar."""
        return [
            self._signals[sid]
            for sid in self._order
            if self._signals[sid].state == SignalState.PENDIENTE
        ]

    def get(self, signal_id: str) -> Signal | None:
        """Busca una señal por id (``None`` si no existe)."""
        return self._signals.get(signal_id)

    def all(self) -> list[Signal]:
        """Todas las señales en orden de publicación."""
        return [self._signals[sid] for sid in self._order]