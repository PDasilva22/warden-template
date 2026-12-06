"""Tests del Scheduler: concurrencia acotada, ledger compartido y fused writes.

El scheduler reparte tasks entre agents respetando:
- max_concurrency real (nunca más de N tareas vivas a la vez)
- UN solo ledger de presupuesto: dos workers no pueden gastar 2x el cap
  (el bug fundador de TokenOps eran contadores locales por worker)
- fused writes: las acciones con effect 'write' nunca son concurrentes
- fail-closed: si el presupuesto se agota, lo pendiente no se despacha
"""

import threading
import time
from collections import Counter

import pytest

from warden.core.contracts import Contract
from warden.core.scheduler import (
    Assignment,
    ScheduleReport,
    Scheduler,
    SharedLedger,
    TaskOutcome,
    TaskSpec,
)
from warden.governance.budget import BudgetGuard, PriceBook


def read_contract():
    return Contract(
        purpose="investigar", scope="lectura",
        allowed_effects=["read"], forbidden_effects=["write", "delete"],
        budget_usd=5.0, budget_steps=50, timeout_seconds=60,
        tools=["read_file"], success_criteria=["hecho"],
    )


def write_contract():
    return Contract(
        purpose="persistir resultados", scope="escritura",
        allowed_effects=["write"], forbidden_effects=[],
        budget_usd=5.0, budget_steps=50, timeout_seconds=60,
        tools=["write_file"], success_criteria=["hecho"],
    )


def make_tasks(n, contract=None, prefix="t"):
    contract = contract or read_contract()
    return [
        TaskSpec(id=f"{prefix}{i}", contract=contract, agent_id=f"agent-{i % 2}")
        for i in range(n)
    ]


@pytest.fixture
def guard():
    return BudgetGuard(max_usd=100.0, max_steps=1000)


class TestTaskSpec:
    def test_rejects_empty_id(self):
        with pytest.raises(ValueError):
            TaskSpec(id="", contract=read_contract(), agent_id="a")

    def test_rejects_empty_agent(self):
        with pytest.raises(ValueError):
            TaskSpec(id="t", contract=read_contract(), agent_id="")


class TestSchedulerValidation:
    def test_rejects_zero_concurrency(self, guard):
        with pytest.raises(ValueError):
            Scheduler(max_concurrency=0, budget_guard=guard)


class TestPlan:
    def test_waves_respect_max_concurrency(self, guard):
        sched = Scheduler(max_concurrency=3, budget_guard=guard)
        assignments = sched.plan(make_tasks(7))
        waves = Counter(a.wave for a in assignments)
        assert all(count <= 3 for count in waves.values())
        assert len(assignments) == 7
        assert sorted(a.task_id for a in assignments) == sorted(t.id for t in make_tasks(7))

    def test_every_task_assigned_to_its_agent(self, guard):
        sched = Scheduler(max_concurrency=2, budget_guard=guard)
        tasks = make_tasks(4)
        assignments = sched.plan(tasks)
        by_id = {a.task_id: a for a in assignments}
        for t in tasks:
            assert by_id[t.id].agent_id == t.agent_id

    def test_writes_get_exclusive_lane(self, guard):
        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        tasks = [
            TaskSpec(id="r1", contract=read_contract(), agent_id="a"),
            TaskSpec(id="r2", contract=read_contract(), agent_id="b"),
            TaskSpec(id="w1", contract=write_contract(), agent_id="c"),
        ]
        assignments = {a.task_id: a for a in sched.plan(tasks)}
        assert assignments["w1"].lane == "write"
        assert assignments["w1"].exclusive is True
        assert assignments["r1"].lane == "read"
        assert assignments["r1"].exclusive is False

    def test_write_tasks_never_concurrent_in_plan(self, guard):
        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        tasks = make_tasks(4, contract=write_contract(), prefix="w")
        assignments = sched.plan(tasks)
        write_waves = [a.wave for a in assignments if a.lane == "write"]
        # cada write en su propia wave: nunca dos a la vez
        assert len(set(write_waves)) == 4


class TestSharedLedger:
    def test_two_workers_cannot_spend_2x_cap(self, guard):
        guard.max_usd = 1.0
        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        tasks = make_tasks(2)

        def executor(task, ledger):
            return ledger.try_consume(usd=0.8)

        report = sched.assign(tasks, executor=executor)
        assert all(o.status == "completed" for o in report.outcomes)
        # un worker gastó 0.8; el segundo fue rechazado: nunca 1.6
        assert guard.consumed_usd == pytest.approx(0.8)
        outputs = sorted(o.output for o in report.outcomes)
        assert outputs == [False, True]

    def test_ledger_refuses_over_cap_without_charging(self):
        ledger = SharedLedger(BudgetGuard(max_usd=0.5, max_steps=10))
        assert ledger.try_consume(usd=0.6) is False
        assert ledger.guard.consumed_usd == 0.0
        assert ledger.try_consume(usd=0.5) is True
        assert ledger.guard.consumed_usd == pytest.approx(0.5)

    def test_steps_capped(self):
        ledger = SharedLedger(BudgetGuard(max_usd=10.0, max_steps=2))
        assert ledger.try_consume(steps=1) is True
        assert ledger.try_consume(steps=1) is True
        assert ledger.try_consume(steps=1) is False
        assert ledger.guard.consumed_steps == 2

    def test_rejects_negative_consumption(self):
        ledger = SharedLedger(BudgetGuard(max_usd=10.0, max_steps=10))
        with pytest.raises(ValueError):
            ledger.try_consume(usd=-1.0)


class TestConcurrency:
    def test_respects_max_concurrency(self, guard):
        sched = Scheduler(max_concurrency=2, budget_guard=guard)
        tasks = make_tasks(6)
        active = 0
        max_active = 0
        lock = threading.Lock()

        def executor(task, ledger):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return task.id

        report = sched.assign(tasks, executor=executor)
        assert len(report.outcomes) == 6
        assert all(o.status == "completed" for o in report.outcomes)
        assert max_active <= 2
        assert max_active >= 2  # el paralelismo ocurrió de verdad

    def test_write_tasks_serialized(self, guard):
        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        tasks = make_tasks(3, contract=write_contract(), prefix="w")
        active_writes = 0
        max_active_writes = 0
        lock = threading.Lock()

        def executor(task, ledger):
            nonlocal active_writes, max_active_writes
            with lock:
                active_writes += 1
                max_active_writes = max(max_active_writes, active_writes)
            time.sleep(0.05)
            with lock:
                active_writes -= 1
            return task.id

        report = sched.assign(tasks, executor=executor)
        assert all(o.status == "completed" for o in report.outcomes)
        # fused writes: nunca dos writes a la vez, aunque haya 4 workers
        assert max_active_writes == 1

    def test_reads_and_writes_both_complete(self, guard):
        sched = Scheduler(max_concurrency=3, budget_guard=guard)
        tasks = [
            TaskSpec(id="r1", contract=read_contract(), agent_id="a"),
            TaskSpec(id="w1", contract=write_contract(), agent_id="b"),
            TaskSpec(id="r2", contract=read_contract(), agent_id="c"),
            TaskSpec(id="w2", contract=write_contract(), agent_id="d"),
        ]

        def executor(task, ledger):
            time.sleep(0.01)
            return task.id

        report = sched.assign(tasks, executor=executor)
        assert len(report.outcomes) == 4
        assert all(o.status == "completed" for o in report.outcomes)
        lanes = {o.task_id: o.lane for o in report.outcomes}
        assert lanes == {"r1": "read", "w1": "write", "r2": "read", "w2": "write"}


class TestBudgetGate:
    def test_dispatch_blocked_when_over_budget(self):
        guard = BudgetGuard(max_usd=1.0, max_steps=10)
        guard.record_usage("m", 1_000_000, 0, PriceBook(prices={"m": {"input": 3.0, "output": 0}}))
        sched = Scheduler(max_concurrency=2, budget_guard=guard)
        executed = []

        def executor(task, ledger):
            executed.append(task.id)
            return None

        report = sched.assign(make_tasks(3), executor=executor)
        assert executed == []
        assert all(o.status == "budget_exhausted" for o in report.outcomes)
        assert all(o.error for o in report.outcomes)


class TestErrorHandling:
    def test_worker_error_captured(self, guard):
        sched = Scheduler(max_concurrency=2, budget_guard=guard)

        def executor(task, ledger):
            if task.id == "t1":
                raise ValueError("worker exploded")
            return "ok"

        report = sched.assign(make_tasks(2), executor=executor)
        outcomes = {o.task_id: o for o in report.outcomes}
        assert outcomes["t0"].status == "completed"
        assert outcomes["t0"].output == "ok"
        assert outcomes["t1"].status == "error"
        assert "worker exploded" in outcomes["t1"].error


class TestAssign:
    def test_plan_only_without_executor(self, guard):
        sched = Scheduler(max_concurrency=2, budget_guard=guard)
        report = sched.assign(make_tasks(3))
        assert isinstance(report, ScheduleReport)
        assert len(report.assignments) == 3
        assert report.outcomes == []

    def test_outcomes_sorted_by_submission_order(self, guard):
        sched = Scheduler(max_concurrency=4, budget_guard=guard)
        tasks = make_tasks(5)

        def executor(task, ledger):
            time.sleep(0.01 * (5 - int(task.id[1:])))  # orden inverso de llegada
            return task.id

        report = sched.assign(tasks, executor=executor)
        assert [o.task_id for o in report.outcomes] == [t.id for t in tasks]
