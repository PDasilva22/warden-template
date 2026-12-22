"""Syntax-aware command parser.

``parse_command`` analyses the *actual structure* of a shell command
(program, arguments, pipes, redirections and substitutions) instead of
relying on ``startswith`` heuristics. The goal is to give the policy engine
and the audit trail semantic information: knowing whether a command contains
a ``$(...)`` substitution or a pipe is not the same as knowing how it starts.

Design (ideas distilled from real shell parsers, original code):
- Character-by-character tokenizing with states: single quotes (everything
  literal), double quotes (substitutions active, escapes), ``$( )``
  substitution (balanced parentheses with nested quotes) and backticks.
- Fail-closed: any malformed structure or unsupported operator (``;``,
  ``&&``, stray parentheses) raises ``CommandParseError``. Rejecting a
  legitimate command is better than misreading a malicious one.
- Pipeline segments: the command is split at top-level ``|``; each segment
  is interpreted as its own ``ParsedCommand`` (with its own redirection),
  chained in ``pipes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class CommandParseError(Exception):
    """The command is malformed or contains unsupported operators."""


@dataclass(frozen=True)
class Redirect:
    """I/O redirection: operator (``>``, ``>>``, ``<``) and target."""

    op: str
    target: str


@dataclass
class ParsedCommand:
    """Structure of a command (or of a pipeline segment).

    Attributes:
        program: program name (first token).
        args: positional arguments.
        pipes: following pipeline segments (empty if there is only one).
        redirect: first (and only) redirection of the segment, or ``None``.
        substitutions: raw content of each ``$(...)`` or `` ` ` ``
            substitution found in the segment, in order of appearance.
    """

    program: str
    args: list[str] = field(default_factory=list)
    pipes: list["ParsedCommand"] = field(default_factory=list)
    redirect: Redirect | None = None
    substitutions: list[str] = field(default_factory=list)

    def all_substitutions(self) -> list[str]:
        """Substitutions of this command and of all its pipes (recursive)."""
        out = list(self.substitutions)
        for p in self.pipes:
            out.extend(p.all_substitutions())
        return out

    def programs(self) -> list[str]:
        """Programs of the pipeline in order (this one first)."""
        out = [self.program]
        for p in self.pipes:
            out.extend(p.programs())
        return out


# ── Internal tokens ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Word:
    text: str


@dataclass(frozen=True)
class _RedirectTok:
    op: str


_WS = " \t\n\r"
# Operators this parser does not support: fail-closed instead of guessing.
_FORBIDDEN = "&;()|"


# ── Scan helpers ─────────────────────────────────────────────────────────


def _scan_subst(seg: str, start: int, subs: list[str]) -> tuple[str, int]:
    """Scan a balanced ``$(...)``. *start* points at the opening ``(``.

    Returns ``(content, index_after_the_close)``. Quotes inside the
    substitution are respected: a ``)`` within quotes does not close it.
    """
    n = len(seg)
    depth = 0
    j = start
    while j < n:
        c = seg[j]
        if c == "'":
            j = seg.find("'", j + 1)
            if j == -1:
                raise CommandParseError("unclosed single quote in substitution")
            j += 1
            continue
        if c == '"':
            j += 1
            while j < n:
                if seg[j] == "\\":
                    j += 2
                    continue
                if seg[j] == '"':
                    break
                j += 1
            if j >= n:
                raise CommandParseError("unclosed double quote in substitution")
            j += 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                content = seg[start + 1 : j]
                subs.append(content)
                return content, j + 1
        j += 1
    raise CommandParseError("unclosed $( substitution")


def _scan_backtick(seg: str, start: int, subs: list[str]) -> tuple[str, int]:
    """Scan a backtick substitution. *start* is just after the first `` ` ``."""
    j = seg.find("`", start)
    if j == -1:
        raise CommandParseError("unclosed backtick")
    content = seg[start:j]
    subs.append(content)
    return content, j + 1


# ── Pipeline split ───────────────────────────────────────────────────────


def _split_pipeline(cmd: str) -> list[str]:
    """Split the command into segments at top-level ``|``.

    Respects quotes and substitutions: a ``|`` inside quotes or ``$( )``
    does not split. Checks that quotes and substitutions are closed.
    """
    segments: list[str] = []
    buf: list[str] = []
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if c == "'":
            j = cmd.find("'", i + 1)
            if j == -1:
                raise CommandParseError("unclosed single quote")
            buf.append(cmd[i : j + 1])
            i = j + 1
        elif c == '"':
            j = i + 1
            while j < n:
                if cmd[j] == "\\":
                    j += 2
                    continue
                if cmd[j] == '"':
                    break
                j += 1
            if j >= n:
                raise CommandParseError("unclosed double quote")
            buf.append(cmd[i : j + 1])
            i = j + 1
        elif c == "$" and i + 1 < n and cmd[i + 1] == "(":
            content, j = _scan_subst(cmd, i + 1, [])
            buf.append("$(" + content + ")")
            i = j
        elif c == "`":
            _, j = _scan_backtick(cmd, i + 1, [])
            buf.append(cmd[i:j + 1])
            i = j + 1
        elif c == "|":
            segments.append("".join(buf))
            buf = []
            i += 1
        else:
            buf.append(c)
            i += 1
    segments.append("".join(buf))
    return segments


# ── Segment tokenizer ────────────────────────────────────────────────────


def _tokenize_segment(seg: str, subs: list[str]) -> list[_Word | _RedirectTok]:
    """Turn a segment into tokens (words and redirect operators).

    Quotes group but do not appear in the final text; ``\\x`` escapes
    produce the literal character *x*; substitutions are kept in the text
    (``$(...)`` / `` ` ` ``) and recorded in *subs*.
    """
    tokens: list[_Word | _RedirectTok] = []
    buf: list[str] = []
    word_started = False
    i, n = 0, len(seg)

    def flush() -> None:
        nonlocal buf, word_started
        if word_started:
            tokens.append(_Word("".join(buf)))
        buf = []
        word_started = False

    while i < n:
        c = seg[i]
        if c in _WS:
            flush()
            i += 1
        elif c == "'":
            word_started = True
            j = seg.find("'", i + 1)
            if j == -1:
                raise CommandParseError("unclosed single quote")
            buf.append(seg[i + 1 : j])
            i = j + 1
        elif c == '"':
            word_started = True
            i += 1
            closed = False
            while i < n:
                c2 = seg[i]
                if c2 == '"':
                    i += 1
                    closed = True
                    break
                if c2 == "\\":
                    if i + 1 >= n:
                        raise CommandParseError("trailing backslash")
                    nxt = seg[i + 1]
                    buf.append(nxt if nxt in '"\\$`' else "\\" + nxt)
                    i += 2
                    continue
                if c2 == "$" and i + 1 < n and seg[i + 1] == "(":
                    content, i = _scan_subst(seg, i + 1, subs)
                    buf.append("$(" + content + ")")
                    continue
                if c2 == "`":
                    content, i = _scan_backtick(seg, i + 1, subs)
                    buf.append("`" + content + "`")
                    continue
                buf.append(c2)
                i += 1
            if not closed:
                raise CommandParseError("unclosed double quote")
        elif c == "\\":
            if i + 1 >= n:
                raise CommandParseError("trailing backslash")
            word_started = True
            buf.append(seg[i + 1])
            i += 2
        elif c == "$" and i + 1 < n and seg[i + 1] == "(":
            word_started = True
            content, i = _scan_subst(seg, i + 1, subs)
            buf.append("$(" + content + ")")
        elif c == "`":
            word_started = True
            content, i = _scan_backtick(seg, i + 1, subs)
            buf.append("`" + content + "`")
        elif c in "<>":
            flush()
            op = c
            i += 1
            if c == ">" and i < n and seg[i] == ">":
                op = ">>"
                i += 1
            tokens.append(_RedirectTok(op))
        elif c in _FORBIDDEN:
            raise CommandParseError(f"operador no soportado: {c!r}")
        else:
            word_started = True
            buf.append(c)
            i += 1
    flush()
    return tokens


# ── Interpretation ───────────────────────────────────────────────────────


def _interpret(tokens: list[_Word | _RedirectTok], subs: list[str]) -> ParsedCommand:
    """Build the ``ParsedCommand`` from the segment's tokens."""
    if not tokens:
        raise CommandParseError("segment without a program")
    program: str | None = None
    args: list[str] = []
    redirect: Redirect | None = None
    k = 0
    while k < len(tokens):
        tok = tokens[k]
        if isinstance(tok, _RedirectTok):
            if redirect is not None:
                raise CommandParseError("multiple redirections in one segment")
            if k + 1 >= len(tokens):
                raise CommandParseError(f"redirection {tok.op!r} without a target")
            target = tokens[k + 1]
            if not isinstance(target, _Word):
                raise CommandParseError(f"redirection {tok.op!r} without a target")
            redirect = Redirect(tok.op, target.text)
            k += 2
        else:
            if program is None:
                program = tok.text
            else:
                args.append(tok.text)
            k += 1
    if program is None:
        raise CommandParseError("segment without a program")
    return ParsedCommand(program=program, args=args, redirect=redirect, substitutions=subs)


def parse_command(cmd: str) -> ParsedCommand:
    """Parse a shell command and return its actual structure.

    Detects pipes ``|``, redirections ``>`` / ``>>`` / ``<``, substitutions
    ``$( )`` and `` ` ` ``, and quotes (single and double). Fail-closed: an
    empty command, unclosed quotes or substitutions, unsupported operators
    or empty pipeline segments raise ``CommandParseError``.

    Example::

        >>> pc = parse_command("cat data | grep x > out")
        >>> pc.program, pc.pipes[0].program, pc.pipes[0].redirect
        ('cat', 'grep', Redirect(op='>', target='out'))
    """
    if not isinstance(cmd, str):
        raise CommandParseError("the command must be a str")
    if not cmd.strip():
        raise CommandParseError("empty command")
    raw_segments = _split_pipeline(cmd)
    if any(not s.strip() for s in raw_segments):
        raise CommandParseError("empty pipeline segment (check the use of '|')")
    parsed = []
    for seg in raw_segments:
        subs: list[str] = []
        tokens = _tokenize_segment(seg, subs)
        parsed.append(_interpret(tokens, subs))
    head = parsed[0]
    head.pipes = parsed[1:]
    return head