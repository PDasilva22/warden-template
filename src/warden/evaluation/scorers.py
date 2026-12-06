"""Scorers para evaluación de salidas de agentes: environment-aware,
sin dependencias externas (stdlib-only).

Scorers que operan en el entorno: ExactMatchScorer (compare strings),
TestPassScorer (runs a command and checks exit code),
StateChangeScorer (verifies expected state changes).

aggregate() calcula la media + error estándar bootstrap para un lote
de scores con resultados determinísticos (semilla fija).
"""

from __future__ import annotations

import re
import subprocess
import random
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class ScoredResult:
    """Resultado de un scorer individual."""

    __slots__ = ("scorer", "score", "detail")

    def __init__(self, scorer: str, score: float, detail: str = "") -> None:
        self.scorer = scorer
        self.score = score
        self.detail = detail


@runtime_checkable
class Scorer(Protocol):
    """Protocolo para scorers de evaluación.

    Args:
        subject: datos a evaluar (str, dict, o None según el scorer).

    Returns:
        ScoredResult con score en [0.0, 1.0].
    """

    @property
    def name(self) -> str: ...

    def score(self, subject: Any) -> ScoredResult: ...


class ExactMatchScorer:
    """Compara la salida con el valor esperado (exacto, sin whitespace).

    Args:
        expected: string esperado.
        case_sensitive: si True, diferencia mayúsculas/minúsculas.
    """

    def __init__(self, expected: str, case_sensitive: bool = True) -> None:
        self.expected = expected
        self.case_sensitive = case_sensitive

    @property
    def name(self) -> str:
        return "exact_match"

    @staticmethod
    def _normalize(text: str) -> str:
        """Normaliza whitespace y saltos de línea."""
        return re.sub(r"\s+", " ", text).strip()

    def score(self, subject: Any) -> ScoredResult:
        """Compara subject (str o dict con 'output') contra expected."""
        if isinstance(subject, dict):
            actual = subject.get("output", "")
        else:
            actual = str(subject)
        a = self._normalize(actual)
        e = self._normalize(self.expected)
        if not self.case_sensitive:
            a = a.lower()
            e = e.lower()
        match = a == e
        return ScoredResult(
            scorer=self.name,
            score=1.0 if match else 0.0,
            detail="match" if match else f"expected {self.expected!r}, got {actual!r}",
        )


class TestPassScorer:
    """Ejecuta un comando y verifica exit code 0.

    Args:
        command: lista de argumentos del comando a ejecutar.
        timeout: segundos de espera (default 60).
    """

    __test__ = False  # no es un test de pytest: es un scorer con nombre "Test*"

    def __init__(self, command: list[str], timeout: float = 60.0) -> None:
        self.command = command
        self.timeout = timeout

    @property
    def name(self) -> str:
        return "test_pass"

    def score(self, subject: Any = None) -> ScoredResult:
        """Ejecuta el comando y verifica exit code."""
        try:
            proc = subprocess.run(
                self.command,
                capture_output=True,
                timeout=self.timeout,
            )
            rc = proc.returncode
            output = proc.stdout.decode("utf-8", errors="replace")
            last_line = output.strip().split("\n")[-1] if output.strip() else "no output"
            detail = f"exit_code={rc}, last_line={last_line!r}"
            if rc != 0:
                return ScoredResult(
                    scorer=self.name,
                    score=0.0,
                    detail=detail,
                )
            return ScoredResult(
                scorer=self.name,
                score=1.0,
                detail=detail,
            )
        except subprocess.TimeoutExpired:
            return ScoredResult(
                scorer=self.name,
                score=0.0,
                detail=f"timeout ({self.timeout}s)",
            )
        except FileNotFoundError:
            return ScoredResult(
                scorer=self.name,
                score=0.0,
                detail="binary not found",
            )
        except OSError as exc:
            return ScoredResult(
                scorer=self.name,
                score=0.0,
                detail=f"os error: {exc}",
            )


class StateChangeScorer:
    """Verifica cambio de estado esperado.

    Score = fracción de keys esperadas que coinciden en el estado after.

    Args:
        expected_changes: dict con las transiciones esperadas (key → valor esperado).
    """

    def __init__(self, expected_changes: dict[str, Any]) -> None:
        self.expected_changes = expected_changes

    @property
    def name(self) -> str:
        return "state_change"

    def score(self, subject: Any) -> ScoredResult:
        """Verifica que el estado after/correcto cumpla las transiciones esperadas."""
        if isinstance(subject, dict):
            state = subject.get("after", subject)
        else:
            state = subject
        if not self.expected_changes:
            return ScoredResult(
                scorer=self.name,
                score=1.0,  # vacuous truth: no expectations = fully satisfied
                detail="no expectations defined",
            )
        total = len(self.expected_changes)
        matched = sum(
            1
            for key, expected_value in self.expected_changes.items()
            if state.get(key) == expected_value
        )
        fraction = matched / total
        failed_keys = [
            k for k, v in self.expected_changes.items() if state.get(k) != v
        ]
        detail = (
            f"{matched}/{total} keys matched"
            if not failed_keys
            else f"{matched}/{total} keys matched, failed: {failed_keys}"
        )
        return ScoredResult(
            scorer=self.name,
            score=fraction,
            detail=detail,
        )


@dataclass
class AggregateStats:
    """Resultados agregados de un batch de scores."""

    mean: float
    stderr: float
    n: int
    ci_low: float
    ci_high: float


def aggregate(scores: list[float], bootstrap_samples: int = 1000, seed: int = 42) -> AggregateStats:
    """Calcula media + error estándar bootstrap de un lote de scores.

    El bootstrap usa semilla fija (seed=42) para reproducibilidad.
    Resampling con reemplazo, B bootstrap samples, stderr = std(bootstrap_means).
    CI 95% = percentiles 2.5 y 97.5 de bootstrap_means.

    Args:
        scores: lista de scores en [0.0, 1.0].
        bootstrap_samples: número de resamples (default 1000).
        seed: semilla para reproducibilidad (default 42).

    Returns:
        AggregateStats con mean, stderr, n, ci_low, ci_high.
    """
    n = len(scores)
    if n == 0:
        return AggregateStats(mean=0.0, stderr=0.0, n=0, ci_low=0.0, ci_high=0.0)

    rng = random.Random(seed)
    bootstrap_means: list[float] = []
    for _ in range(bootstrap_samples):
        sample = [rng.choice(scores) for _ in range(n)]
        mean = sum(sample) / n
        bootstrap_means.append(mean)

    # Mean of bootstrap samples ≈ mean of original
    mean_val = sum(scores) / n

    # Standard error: std of bootstrap means
    if len(bootstrap_means) > 1:
        variance = sum((m - mean_val) ** 2 for m in bootstrap_means) / (len(bootstrap_means) - 1)
        stderr = variance**0.5
    else:
        stderr = 0.0

    # 95% CI from bootstrap means
    sorted_means = sorted(bootstrap_means)
    idx_low = max(0, int(0.025 * bootstrap_samples) - 1)
    idx_high = min(len(sorted_means) - 1, int(0.975 * bootstrap_samples))
    ci_low = sorted_means[idx_low]
    ci_high = sorted_means[idx_high]

    return AggregateStats(
        mean=mean_val,
        stderr=stderr,
        n=n,
        ci_low=ci_low,
        ci_high=ci_high,
    )