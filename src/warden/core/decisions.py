"""Cascada de decisiones: proveedores baratos primero, escalado por confianza.

Un harness agéntico necesita decidir (qué acción tomar, qué opción elegir)
sin pagar el coste de un LLM en cada decisión trivial. Este módulo implementa
el patrón *cascade*: se consulta a los proveedores en orden (de barato a
caro) y el primer ``Decision`` con ``confidence >= threshold`` gana. La
provenance viaja en ``decided_by``: siempre se sabe quién decidió.

Fail-closed: si ningún proveedor alcanza el umbral, la cascada lanza
``DecisionError`` en vez de decidir con incertidumbre — el harness puede
entonces enrutar a HITL (human-in-the-loop).

Ideas destiladas de patrones de model cascades / router-LLM de la industria
(código 100% original).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class DecisionError(Exception):
    """Error del proceso de decisión (proveedor inválido, umbral incumplido)."""


@dataclass
class Decision:
    """Decisión con provenance.

    Attributes:
        option: la opción elegida.
        probabilities: confianza por opción (el proveedor decide la escala).
        decided_by: nombre del proveedor que decidió (provenance).
        rationale: explicación legible de por qué (auditable).
    """

    option: str
    probabilities: dict[str, float]
    decided_by: str = ""
    rationale: str = ""

    @property
    def confidence(self) -> float:
        """Confianza de la decisión: máxima probabilidad asignada."""
        if not self.probabilities:
            return 0.0
        return max(self.probabilities.values())


@runtime_checkable
class IDecisionProvider(Protocol):
    """Contrato de un proveedor de decisiones.

    Implementaciones típicas: heurística determinista (barata), rules engine,
    modelo pequeño, LLM (caro). Cada una expone ``name`` para la provenance.
    """

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        """Elige una opción dadas el estado, la pregunta y las opciones."""
        ...


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class CheapProvider:
    """Proveedor heurístico determinista de coste cero.

    Estrategia: solapamiento léxico entre la pregunta y cada opción.
    - Tokens en común entre pregunta y opción: +1 cada uno.
    - La frase de la opción aparece literalmente en la pregunta: +2 extra.
    - Sin señal alguna → probabilidades uniformes (confianza baja) para que
      la cascada escale al siguiente proveedor.

    ``state`` se ignora (la heurística es puramente léptica); se conserva en
    la firma por simetría con el protocolo. Determinista: misma entrada,
    misma salida, sin aleatoriedad ni estado compartido.
    """

    name = "cheap"

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        if not options:
            raise DecisionError("no hay opciones para decidir")
        q_lower = question.lower()
        q_tokens = set(_TOKEN_RE.findall(q_lower))
        scores: dict[str, int] = {}
        for opt in options:
            o_tokens = set(_TOKEN_RE.findall(opt.lower()))
            score = len(q_tokens & o_tokens)
            if opt and opt.lower() in q_lower:
                score += 2
            scores[opt] = score
        total = sum(scores.values())
        if total == 0:
            probs = {opt: 1.0 / len(options) for opt in options}
        else:
            probs = {opt: scores[opt] / total for opt in options}
        # max() devuelve el primer máximo en orden de la lista: determinista.
        best = max(options, key=lambda o: probs[o])
        return Decision(
            option=best,
            probabilities=probs,
            decided_by=self.name,
            rationale=f"solapamiento léxico: {scores}",
        )


class CascadeDecisionProvider:
    """Intenta proveedores baratos primero; escala si la confianza es baja.

    Args:
        providers: proveedores en orden de incremento de coste.
        threshold: confianza mínima (0..1) para aceptar una decisión.

    El primer proveedor con ``confidence >= threshold`` gana y su ``name``
    queda en ``decided_by``. Si ninguno lo alcanza, ``DecisionError``
    (fail-closed: mejor escalar a HITL que decidir a ciegas).
    """

    name = "cascade"

    def __init__(self, providers: list[IDecisionProvider], threshold: float = 0.7):
        if not providers:
            raise DecisionError("la cascada requiere al menos un proveedor")
        if not 0.0 <= threshold <= 1.0:
            raise DecisionError("threshold debe estar en [0, 1]")
        self.providers = list(providers)
        self.threshold = threshold

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        if not options:
            raise DecisionError("no hay opciones para decidir")
        best: Decision | None = None
        for provider in self.providers:
            decision = provider.choose(state, question, options)
            self._validate(decision, options, provider)
            if best is None or decision.confidence > best.confidence:
                best = decision
            if decision.confidence >= self.threshold:
                return decision
        raise DecisionError(
            f"ningún proveedor alcanzó el umbral {self.threshold} "
            f"(mejor confianza: {best.confidence if best else 0.0:.2f})"
        )

    @staticmethod
    def _validate(
        decision: Decision, options: list[str], provider: IDecisionProvider
    ) -> None:
        """Fail-closed: el proveedor debe devolver unaDecision con opción válida."""
        if not isinstance(decision, Decision):
            raise DecisionError(
                f"proveedor {getattr(provider, 'name', '?')} no devolvió una Decision"
            )
        if decision.option not in options:
            raise DecisionError(
                f"proveedor {getattr(provider, 'name', '?')} eligió una opción "
                f"fuera de la lista: {decision.option!r}"
            )