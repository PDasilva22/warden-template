"""The examples and the README code are part of the public surface: run them."""

import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

import warden

ROOT = Path(__file__).resolve().parents[2]


def run(*args, cwd):
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True, timeout=60,
    )


EXPECTED = {
    "01_governed_run.py": [
        ": COMPLETED",
        "spent: $0.03 in 2 steps",
        "read_file -> ALLOW by allow-reads",
        "write_file -> ALLOW by write-only-to-out",
        "audit trail intact: True",
        "event log intact: True",
    ],
    "02_denied_action.py": [
        "no rule matches: PolicyDeniedAction",
        "decision=REQUIRE_APPROVAL",
        "policy allows, contract forbids: ContractDeniedError",
        "the rule itself fails: PolicyDeniedAction",
        "denials on the audit trail: 4, intact: True",
    ],
    "03_budget_exhausted.py": [
        "stopped: budget_usd exceeded: 0.0600 > 0.0500",
        "calls executed: 3 of 5",
        "last event: run.budget_exceeded",
    ],
    "04_tampered_log.py": [
        "untouched: intact=True",
        "edited: intact=False",
        "tampered at seq 1",
        "truncated: intact=True, matches anchor=False",
    ],
}


def test_every_example_is_covered():
    assert {p.name for p in (ROOT / "examples").glob("[0-9]*.py")} == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_runs(name, tmp_path):
    result = run(ROOT / "examples" / name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    for text in EXPECTED[name]:
        assert text in result.stdout


def test_denied_actions_never_execute(tmp_path):
    result = run(ROOT / "examples" / "02_denied_action.py", cwd=tmp_path)
    assert re.findall(r"executed: (.*)", result.stdout) == ["[]"] * 4


def test_readme_example_prints_what_the_readme_says(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    (output,) = re.findall(r"```text\n(.*?)```", readme, re.DOTALL)
    result = run("-c", code, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == output


@pytest.mark.parametrize("doc", ["README.md", "CONTRIBUTING.md", "examples/README.md"])
def test_relative_links_exist(doc):
    path = ROOT / doc
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", path.read_text(encoding="utf-8")):
        assert (path.parent / target).exists(), f"{doc} links to missing {target}"


def test_version_matches_the_package_metadata():
    assert warden.__version__ == version("warden")
