# Examples

Each script runs on its own: no API keys, no network, nothing beyond the standard
library. They work in a temporary directory and clean up after themselves.

```bash
pip install -e .
python examples/01_governed_run.py
```

| Script | What it shows |
|---|---|
| [01_governed_run.py](01_governed_run.py) | A full run: contract, policy, budget and audit trail |
| [02_denied_action.py](02_denied_action.py) | Four ways an action is stopped before it executes |
| [03_budget_exhausted.py](03_budget_exhausted.py) | A run that hits its spending cap and stops |
| [04_tampered_log.py](04_tampered_log.py) | An edited audit trail is detected, and what a hash chain cannot detect |

[scripted_agent.py](scripted_agent.py) stands in for the model: it replays a fixed list
of actions. Put your agent there.
