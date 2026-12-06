"""Scheduler: reparto gobernado de tareas entre agents.

Ideas destiladas (no copiada):
- UN solo ledger de presupuesto por sesión de scheduling. El bug fundador
  de TokenOps era permitir contadores locales por worker: dos procesos
  gastaban entonces 2x el cap sin que nadie se enterara. Aquí el
  check-and-consume es atómico sobre un único BudgetGuard compartido, así
  que rebasar el cap es imposible por construcción.
- Concurrencia acotada: como máximo `max_concurrency` tareas vivas a la
  vez (ThreadPoolExecutor con ese número de workers).
- Fused writes: las acciones con effect 'write' NUNCA son concurrentes
  entre sí. Un write lock global serializa el carril de writes; los reads
  (research/lectura) se paralelizan dentro del límite de concurrencia.
- Fail-closed en el despacho: si el ledger ya está rebasado, las tareas
  pendientes no se ejecutan y quedan marcadas 'budget_exhausted' con su
  razón — en vez de seguir gastando "por si acaso".
- Los errores de un worker no matan el lote: se capturan y aparecen en el
  outcome de esa tarea ('error'), visibles para el llamador.

Un task es "write" cuando su contrato permite el efecto 'write'; el resto
se tratan como reads paralelizables. La gobernanza por acción (policy,
contrato, budget fino) vive en el GovernedRunner; el scheduler gobierna el
REPARTO: concurrencia, ledger único y serialización de writes.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from warden.core.contracts import Contract
from warden.governance.budget import BudgetGuard

#: Efecto que convierte una tarea en "write" (carril serializado).
WRITE_EFFECT = "write"


@dataclass
class TaskSpec:
    """Una unidad de trabajo asignable: id, contrato que la gobierna y agent."""

    id: str
    contract: Contract
    agent_id: str

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("TaskSpec requires a non-empty id")
        if not self.agent_id:
            raise ValueError("TaskSpec requires a non-empty agent_id")
        if self.contract is None:
            raise ValueError("TaskSpec requires a contract")


@dataclass
class Assignment:
    """Plan de reparto: a qué agent va cada tarea, en qué oleada y carril."""

    task_id: str
    agent_id: str
    wave: int
    lane: str  # "read" | "write"
    exclusive: bool  # True en writes: nunca concurrentes entre sí


@dataclass
class TaskOutcome:
    """Resultado de ejecutar una tarea: completed | error | budget_exhausted."""

    task_id: str
    agent_id: str
    status: str
    output: Any = None
    error: str | None = None
    lane: str = "read"


@dataclass
class ScheduleReport:
    """Reporte de assign(): el plan completo y (si hubo executor) los outcomes."""

    assignments: list[Assignment]
    outcomes: list[TaskOutcome] = field(default_factory=list)

    @property
    def all_completed(self) -> bool:
        return bool(self.outcomes) and all(o.status == "completed" for o in self.outcomes)


class SharedLedger:
    """Ledger único: check-and-consume atómico sobre UN BudgetGuard.

    Todos los workers consumen del mismo guard bajo un lock. La operación
    es "todo o nada": si el consumo conjunto rebasaría el cap, se rechaza
    sin cargar nada. Dos workers nunca pueden gastar 2x el cap porque no
    existe un segundo contador donde gastar.
    """

    def __init__(self, guard: BudgetGuard):
        self.guard = guard
        self._lock = threading.Lock()

    def try_consume(self, usd: float = 0.0, steps: int = 0) -> bool:
        """Consume atómicamente solo si el total seguiría dentro del cap."""
        if usd < 0 or steps < 0:
            raise ValueError("consumption must be non-negative")
        with self._lock:
            if self.guard.consumed_usd + usd > self.guard.max_usd:
                return False
            if self.guard.consumed_steps + steps > self.guard.max_steps:
                return False
            self.guard.consumed_usd += usd
            self.guard.consumed_steps += steps
            return True

    def peek(self) -> tuple[bool, str]:
        """Estado actual del cap sin consume: (dentro_del_cap, razón)."""
        with self._lock:
            return self.guard.check()


class Scheduler:
    """Asigna y ejecuta tareas respetando concurrencia, presupuesto y writes.

    Uso::

        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        report = sched.assign(tasks, executor=my_executor)  # ejecuta
        report = sched.assign(tasks)                        # solo plan

    El `executor` es un callable ``(task: TaskSpec, ledger: SharedLedger) -> Any``:
    recibe la tarea y el ledger compartido para consumir presupuesto de
    forma atómica. Su valor de retorno queda en ``TaskOutcome.output``.
    """

    def __init__(self, max_concurrency: int, budget_guard: BudgetGuard):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self.ledger = SharedLedger(budget_guard)

    # -- planificación ------------------------------------------------------

    def plan(self, tasks: list[TaskSpec]) -> list[Assignment]:
        """Plan determinista: reads en oleadas de <= max_concurrency; writes
        cada uno en su propia wave exclusiva (nunca concurrentes)."""
        reads = [t for t in tasks if not self._is_write(t)]
        writes = [t for t in tasks if self._is_write(t)]
        assignments: list[Assignment] = []
        wave = 0
        for i in range(0, len(reads), self.max_concurrency):
            wave += 1
            for t in reads[i:i + self.max_concurrency]:
                assignments.append(Assignment(
                    task_id=t.id, agent_id=t.agent_id,
                    wave=wave, lane="read", exclusive=False,
                ))
        for t in writes:
            wave += 1
            assignments.append(Assignment(
                task_id=t.id, agent_id=t.agent_id,
                wave=wave, lane="write", exclusive=True,
            ))
        return assignments

    @staticmethod
    def _is_write(task: TaskSpec) -> bool:
        return task.contract.allows_effect(WRITE_EFFECT)

    # -- ejecución -----------------------------------------------------------

    def execute(
        self,
        tasks: list[TaskSpec],
        executor: Callable[[TaskSpec, SharedLedger], Any],
    ) -> list[TaskOutcome]:
        """Ejecuta las tareas con el pool acotado, el write lock y el ledger.

        Fail-closed: antes de despachar cada tarea se chequea el cap; si ya
        está rebasado, la tarea queda 'budget_exhausted' sin ejecutarse.
        """
        tasks = list(tasks)
        outcomes: list[TaskOutcome] = []
        outcomes_lock = threading.Lock()
        write_lock = threading.Lock()
        lane_of = {t.id: ("write" if self._is_write(t) else "read") for t in tasks}

        def run_task(task: TaskSpec) -> None:
            lane = lane_of[task.id]
            allowed, reason = self.ledger.peek()
            if not allowed:
                # Fail-closed: no se despacha nada con el cap rebasado.
                with outcomes_lock:
                    outcomes.append(TaskOutcome(
                        task_id=task.id, agent_id=task.agent_id,
                        status="budget_exhausted", error=reason, lane=lane,
                    ))
                return
            try:
                if lane == "write":
                    # Fused writes: el carril de writes es exclusivo global.
                    with write_lock:
                        output = executor(task, self.ledger)
                else:
                    output = executor(task, self.ledger)
            except Exception as exc:
                with outcomes_lock:
                    outcomes.append(TaskOutcome(
                        task_id=task.id, agent_id=task.agent_id,
                        status="error", error=str(exc), lane=lane,
                    ))
            else:
                with outcomes_lock:
                    outcomes.append(TaskOutcome(
                        task_id=task.id, agent_id=task.agent_id,
                        status="completed", output=output, lane=lane,
                    ))

        order = {t.id: i for i, t in enumerate(tasks)}
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = [pool.submit(run_task, t) for t in tasks]
            for fut in futures:
                fut.result()  # run_task nunca lanza; esto solo espera
        outcomes.sort(key=lambda o: order[o.task_id])
        return outcomes

    # -- API pública ----------------------------------------------------------

    def assign(
        self,
        tasks: list[TaskSpec],
        executor: Callable[[TaskSpec, SharedLedger], Any] | None = None,
    ) -> ScheduleReport:
        """Asigna tareas a agents. Sin executor devuelve solo el plan; con
        executor además las ejecuta gobernarizadas y devuelve los outcomes."""
        tasks = list(tasks)
        assignments = self.plan(tasks)
        outcomes = self.execute(tasks, executor) if executor is not None else []
        return ScheduleReport(assignments=assignments, outcomes=outcomes)
