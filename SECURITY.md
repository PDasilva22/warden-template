# Security

Please report vulnerabilities privately, through **Security → Report a vulnerability** on this repository, not in a public issue. Include how to reproduce the problem and which version or commit it affects.

Fixes go to the latest release. If you forked the template, you need to bring them into your fork yourself.

## What counts

A way around a control the project claims to enforce: a policy condition that runs code, an action that executes after a denial, a budget cap that does not stop the run, or a record edited in the middle of a log that still verifies.

## Known limits

- The sandbox module is a policy layer inside the process, not isolation. Run hostile code in a container or a VM.
- A hash chain does not reveal a changed or truncated tail, nor a log rewritten from scratch by someone with write access. Keep the last hash out of the agent's reach.
- Values you put in the policy context are trusted.
