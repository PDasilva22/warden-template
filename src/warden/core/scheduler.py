"""Scheduler: governed distribution of tasks among agents.

Distilled ideas (not copied):
- A SINGLE budget ledger per scheduling session. The founding bug of
  TokenOps was allowing local counters per worker: two processes would then
  spend 2x the cap without anyone noticing. Here check-and-consume is atomic
  over one shared BudgetGuard, so exceeding the cap is impossible by
  construction.
- Bounded concurrency: at most `max_concurrency` tasks alive at once
  (ThreadPoolExecutor with that many workers).
- Fused writes: actions with the 'write' effect are NEVER concurrent with
  each other. A global write lock serializes the write lane; reads
  (research/reading) run in parallel within the concurrency limit.
- Fail-closed dispatch: if the ledger is already over the cap, pending tasks
  are not executed and are marked 'budget_exhausted' with their reason —
  instead of spending on "just in case".
- A worker's errors do not kill the batch: they are caught and show up in
  that task's outcome ('error'), visible to the caller.

A task is a "write" when its contract allows the 'write' effect; the rest
are treated as parallelizable reads. Per-action governance (policy,
contract, fine-grained budget) lives in GovernedRunner; the scheduler governs
the DISTRIBUTION: concurrency, single ledger and serialized writes.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from warden.core.contracts import Contract
from warden.governance.budget import BudgetGuard

#: Effect that turns a task into a "write" (serialized lane).
WRITE_EFFECT = "write"


@dataclass
class TaskSpec:
    """An assignable unit of work: id, the contract governing it, and agent."""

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
    """Distribution plan: which agent gets each task, in which wave and lane."""

    task_id: str
    agent_id: str
    wave: int
    lane: str  # "read" | "write"
    exclusive: bool  # True for writes: never concurrent with each other


@dataclass
class TaskOutcome:
    """Result of executing a task: completed | error | budget_exhausted."""

    task_id: str
    agent_id: str
    status: str
    output: Any = None
    error: str | None = None
    lane: str = "read"


@dataclass
class ScheduleReport:
    """Report of assign(): the full plan and (if there was an executor) the outcomes."""

    assignments: list[Assignment]
    outcomes: list[TaskOutcome] = field(default_factory=list)

    @property
    def all_completed(self) -> bool:
        return bool(self.outcomes) and all(o.status == "completed" for o in self.outcomes)


class SharedLedger:
    """Single ledger: atomic check-and-consume over ONE BudgetGuard.

    All workers consume from the same guard under a lock. The operation is
    all or nothing: if the combined consumption would exceed the cap, it is
    refused and nothing is charged. Two workers can never spend 2x the cap
    because there is no second counter to spend from.
    """

    def __init__(self, guard: BudgetGuard):
        self.guard = guard
        self._lock = threading.Lock()

    def try_consume(self, usd: float = 0.0, steps: int = 0) -> bool:
        """Consume atomically, only if the total would stay within the cap."""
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
        """Current state of the cap without consuming: (within_cap, reason)."""
        with self._lock:
            return self.guard.check()


class Scheduler:
    """Assigns and executes tasks respecting concurrency, budget and writes.

    Usage::

        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        report = sched.assign(tasks, executor=my_executor)  # executes
        report = sched.assign(tasks)                        # plan only

    The `executor` is a callable ``(task: TaskSpec, ledger: SharedLedger) -> Any``:
    it receives the task and the shared ledger to consume budget atomically.
    Its return value is kept in ``TaskOutcome.output``.
    """

    def __init__(self, max_concurrency: int, budget_guard: BudgetGuard):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self.ledger = SharedLedger(budget_guard)

    # -- planning -----------------------------------------------------------

    def plan(self, tasks: list[TaskSpec]) -> list[Assignment]:
        """Deterministic plan: reads in waves of <= max_concurrency; each write
        in its own exclusive wave (never concurrent)."""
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

    # -- execution -----------------------------------------------------------

    def execute(
        self,
        tasks: list[TaskSpec],
        executor: Callable[[TaskSpec, SharedLedger], Any],
    ) -> list[TaskOutcome]:
        """Execute the tasks with the bounded pool, the write lock and the ledger.

        Fail-closed: the cap is checked before dispatching each task; if it
        is already exceeded, the task is marked 'budget_exhausted' and not run.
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
                # Fail-closed: nothing is dispatched once the cap is exceeded.
                with outcomes_lock:
                    outcomes.append(TaskOutcome(
                        task_id=task.id, agent_id=task.agent_id,
                        status="budget_exhausted", error=reason, lane=lane,
                    ))
                return
            try:
                if lane == "write":
                    # Fused writes: the write lane is globally exclusive.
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
                fut.result()  # run_task never raises; this only waits
        outcomes.sort(key=lambda o: order[o.task_id])
        return outcomes

    # -- public API -----------------------------------------------------------

    def assign(
        self,
        tasks: list[TaskSpec],
        executor: Callable[[TaskSpec, SharedLedger], Any] | None = None,
    ) -> ScheduleReport:
        """Assign tasks to agents. Without an executor it returns only the plan;
        with one it also executes them under governance and returns the outcomes."""
        tasks = list(tasks)
        assignments = self.plan(tasks)
        outcomes = self.execute(tasks, executor) if executor is not None else []
        return ScheduleReport(assignments=assignments, outcomes=outcomes)
