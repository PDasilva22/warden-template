"""Parser de comandos consciente de sintaxis.

``parse_command`` analiza la *estructura real* de un comando shell
(programa, argumentos, pipes, redirecciones y sustituciones) en lugar de
usar heurísticas ``startswith``. El objetivo es dar al policy engine y al
audit trail información semántica: saber si un comando contiene una
sustitución ``$(...)`` o un pipe es distinto a saber cómo empieza.

Diseño (ideas destiladas de parseadores de shells reales, código original):
- Tokenizado carácter a carácter con estados: comilla simple (todo literal),
  comilla doble (sustituciones activas, escapes), sustitución ``$( )``
  (paréntesis balanceados con comillas anidadas) y backticks.
- Fail-closed: cualquier estructura malformada o operador no soportado
  (``;``, ``&&``, paréntesis sueltos) lanza ``CommandParseError``. Es mejor
  rechazar un comando legítimo que malinterpretar uno malicioso.
- Segmentos de pipeline: el comando se divide en ``|`` de nivel superior;
  cada segmento se interpreta como un ``ParsedCommand`` propio (con su
  propia redirección), encadenados en ``pipes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class CommandParseError(Exception):
    """El comando es malformado o contiene operadores no soportados."""


@dataclass(frozen=True)
class Redirect:
    """Redirección de E/S: operador (``>``, ``>>``, ``<``) y destino."""

    op: str
    target: str


@dataclass
class ParsedCommand:
    """Estructura de un comando (o de un segmento de pipeline).

    Attributes:
        program: nombre del programa (primer token).
        args: argumentos posicionales.
        pipes: segmentos siguientes del pipeline (vacío si es único).
        redirect: primera (y única) redirección del segmento, o ``None``.
        substitutions: contenido bruto de cada sustitución ``$(...)`` o
            `` ` ` `` encontrada en el segmento, en orden de aparición.
    """

    program: str
    args: list[str] = field(default_factory=list)
    pipes: list["ParsedCommand"] = field(default_factory=list)
    redirect: Redirect | None = None
    substitutions: list[str] = field(default_factory=list)

    def all_substitutions(self) -> list[str]:
        """Sustituciones de este comando y de todos sus pipes (recursivo)."""
        out = list(self.substitutions)
        for p in self.pipes:
            out.extend(p.all_substitutions())
        return out

    def programs(self) -> list[str]:
        """Programas del pipeline en orden (este primero)."""
        out = [self.program]
        for p in self.pipes:
            out.extend(p.programs())
        return out


# ── Tokens internos ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Word:
    text: str


@dataclass(frozen=True)
class _RedirectTok:
    op: str


_WS = " \t\n\r"
# Operadores que este parser no soporta: fail-closed en vez de adivinar.
_FORBIDDEN = "&;()|"


# ── Scan helpers ─────────────────────────────────────────────────────────


def _scan_subst(seg: str, start: int, subs: list[str]) -> tuple[str, int]:
    """Escanea ``$(...)`` balanceado. *start* apunta al ``(`` inicial.

    Devuelve ``(contenido, índice_tras_el_cierre)``. Las comillas dentro de
    la sustitución se respetan: un ``)`` dentro de comillas no cierra.
    """
    n = len(seg)
    depth = 0
    j = start
    while j < n:
        c = seg[j]
        if c == "'":
            j = seg.find("'", j + 1)
            if j == -1:
                raise CommandParseError("comilla simple sin cerrar en sustitución")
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
                raise CommandParseError("comilla doble sin cerrar en sustitución")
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
    raise CommandParseError("sustitución $( sin cerrar")


def _scan_backtick(seg: str, start: int, subs: list[str]) -> tuple[str, int]:
    """Escannea una sustitución con backticks. *start* tras el primer `` ` ``."""
    j = seg.find("`", start)
    if j == -1:
        raise CommandParseError("backtick sin cerrar")
    content = seg[start:j]
    subs.append(content)
    return content, j + 1


# ── Split de pipeline ────────────────────────────────────────────────────


def _split_pipeline(cmd: str) -> list[str]:
    """Divide el comando en segmentos por ``|`` de nivel superior.

    Respeta comillas y sustituciones: un ``|`` dentro de comillas o de
    ``$( )`` no corta. Valida que comillas y sustituciones estén cerradas.
    """
    segments: list[str] = []
    buf: list[str] = []
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if c == "'":
            j = cmd.find("'", i + 1)
            if j == -1:
                raise CommandParseError("comilla simple sin cerrar")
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
                raise CommandParseError("comilla doble sin cerrar")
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


# ── Tokenizador de segmento ──────────────────────────────────────────────


def _tokenize_segment(seg: str, subs: list[str]) -> list[_Word | _RedirectTok]:
    """Convierte un segmento en tokens (palabras y operadores de redirect).

    Las comillas agrupan pero no aportan comillas al texto final; los
    escapes ``\\x`` producen el carácter literal *x*; las sustituciones se
    conservan en el texto (``$(...)`` / `` ` ` ``) y se registran en *subs*.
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
                raise CommandParseError("comilla simple sin cerrar")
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
                        raise CommandParseError("barra invertida final")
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
                raise CommandParseError("comilla doble sin cerrar")
        elif c == "\\":
            if i + 1 >= n:
                raise CommandParseError("barra invertida final")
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


# ── Interpretación ───────────────────────────────────────────────────────


def _interpret(tokens: list[_Word | _RedirectTok], subs: list[str]) -> ParsedCommand:
    """Construye el ``ParsedCommand`` a partir de los tokens del segmento."""
    if not tokens:
        raise CommandParseError("segmento sin programa")
    program: str | None = None
    args: list[str] = []
    redirect: Redirect | None = None
    k = 0
    while k < len(tokens):
        tok = tokens[k]
        if isinstance(tok, _RedirectTok):
            if redirect is not None:
                raise CommandParseError("múltiples redirecciones en un segmento")
            if k + 1 >= len(tokens):
                raise CommandParseError(f"redirección {tok.op!r} sin destino")
            target = tokens[k + 1]
            if not isinstance(target, _Word):
                raise CommandParseError(f"redirección {tok.op!r} sin destino")
            redirect = Redirect(tok.op, target.text)
            k += 2
        else:
            if program is None:
                program = tok.text
            else:
                args.append(tok.text)
            k += 1
    if program is None:
        raise CommandParseError("segmento sin programa")
    return ParsedCommand(program=program, args=args, redirect=redirect, substitutions=subs)


def parse_command(cmd: str) -> ParsedCommand:
    """Parsea un comando shell y devuelve su estructura real.

    Detecta pipes ``|``, redirecciones ``>`` / ``>>`` / ``<``, sustituciones
    ``$( )`` y `` ` ` ``, y comillas (simple y doble). Fail-closed: comando
    vacío, comillas o sustituciones sin cerrar, operadores no soportados o
    segmentos de pipeline vacíos lanzan ``CommandParseError``.

    Example::

        >>> pc = parse_command("cat data | grep x > out")
        >>> pc.program, pc.pipes[0].program, pc.pipes[0].redirect
        ('cat', 'grep', Redirect(op='>', target='out'))
    """
    if not isinstance(cmd, str):
        raise CommandParseError("el comando debe ser str")
    if not cmd.strip():
        raise CommandParseError("comando vacío")
    raw_segments = _split_pipeline(cmd)
    if any(not s.strip() for s in raw_segments):
        raise CommandParseError("segmento de pipeline vacío (revisa el uso de '|')")
    parsed = []
    for seg in raw_segments:
        subs: list[str] = []
        tokens = _tokenize_segment(seg, subs)
        parsed.append(_interpret(tokens, subs))
    head = parsed[0]
    head.pipes = parsed[1:]
    return head