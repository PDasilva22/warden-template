"""Tests del parser de comandos consciente de sintaxis."""

import pytest

from warden.core.commands import CommandParseError, ParsedCommand, Redirect, parse_command


class TestSimpleCommands:
    def test_program_only(self):
        pc = parse_command("ls")
        assert pc.program == "ls"
        assert pc.args == []
        assert pc.pipes == []
        assert pc.redirect is None
        assert pc.substitutions == []

    def test_program_with_args(self):
        pc = parse_command("ls -la /tmp")
        assert pc.program == "ls"
        assert pc.args == ["-la", "/tmp"]

    def test_extra_whitespace(self):
        pc = parse_command("  git   status  ")
        assert pc.program == "git"
        assert pc.args == ["status"]

    def test_is_parsed_command(self):
        assert isinstance(parse_command("ls"), ParsedCommand)


class TestQuotes:
    def test_single_quotes_are_literal(self):
        pc = parse_command("echo 'hola mundo'")
        assert pc.args == ["hola mundo"]

    def test_double_quotes_group(self):
        pc = parse_command('echo "hola mundo"')
        assert pc.args == ["hola mundo"]

    def test_single_quote_blocks_substitution(self):
        pc = parse_command("echo '$(date)'")
        assert pc.substitutions == []
        assert pc.args == ["$(date)"]  # literal, dentro de comillas simples

    def test_double_quote_allows_substitution(self):
        pc = parse_command('echo "$(date)"')
        assert pc.substitutions == ["date"]
        assert pc.args == ["$(date)"]

    def test_escape_space(self):
        pc = parse_command("echo a\\ b")
        assert pc.args == ["a b"]

    def test_pipe_inside_quotes_is_not_a_pipe(self):
        pc = parse_command("echo 'a|b'")
        assert pc.pipes == []
        assert pc.args == ["a|b"]


class TestPipes:
    def test_single_pipe(self):
        pc = parse_command("cat data | grep x")
        assert pc.program == "cat"
        assert pc.args == ["data"]
        assert len(pc.pipes) == 1
        assert pc.pipes[0].program == "grep"
        assert pc.pipes[0].args == ["x"]

    def test_multi_pipe(self):
        pc = parse_command("cat a | grep b | wc -l")
        assert pc.programs() == ["cat", "grep", "wc"]
        assert pc.pipes[1].args == ["-l"]

    def test_pipe_with_redirect_in_last_segment(self):
        pc = parse_command("cat a | grep b > out")
        assert pc.pipes[0].redirect == Redirect(op=">", target="out")
        assert pc.redirect is None

    def test_pipe_inside_substitution_is_not_a_pipe(self):
        pc = parse_command("echo $(cat a | grep b)")
        assert pc.pipes == []
        assert pc.substitutions == ["cat a | grep b"]


class TestRedirects:
    def test_overwrite_redirect(self):
        pc = parse_command("echo hi > out.txt")
        assert pc.redirect == Redirect(op=">", target="out.txt")

    def test_append_redirect(self):
        pc = parse_command("echo hi >> log.txt")
        assert pc.redirect == Redirect(op=">>", target="log.txt")

    def test_input_redirect(self):
        pc = parse_command("sort < input.txt")
        assert pc.redirect == Redirect(op="<", target="input.txt")

    def test_redirect_without_space(self):
        pc = parse_command("cmd>out")
        assert pc.program == "cmd"
        assert pc.redirect == Redirect(op=">", target="out")

    def test_quoted_redirect_target(self):
        pc = parse_command('cmd > "my file.txt"')
        assert pc.redirect == Redirect(op=">", target="my file.txt")

    def test_redirect_missing_target_fails(self):
        with pytest.raises(CommandParseError):
            parse_command("cmd >")

    def test_multiple_redirects_fail(self):
        with pytest.raises(CommandParseError):
            parse_command("cmd > a > b")


class TestSubstitutions:
    def test_dollar_paren(self):
        pc = parse_command("echo $(date)")
        assert pc.substitutions == ["date"]
        assert pc.args == ["$(date)"]

    def test_nested_parens(self):
        pc = parse_command("echo $(foo (bar) baz)")
        assert pc.substitutions == ["foo (bar) baz"]

    def test_backtick(self):
        pc = parse_command("echo `whoami`")
        assert pc.substitutions == ["whoami"]

    def test_multiple_substitutions(self):
        pc = parse_command("echo $(a) `b` $(c)")
        assert pc.substitutions == ["a", "b", "c"]

    def test_substitution_in_pipe_segment(self):
        pc = parse_command("cat $(ls) | wc -l")
        assert pc.substitutions == ["ls"]
        assert pc.pipes[0].substitutions == []

    def test_all_substitutions_across_pipes(self):
        pc = parse_command("cat $(ls) | grep `who`")
        assert pc.all_substitutions() == ["ls", "who"]


class TestFailClosed:
    @pytest.mark.parametrize("cmd", ["", "   ", "\n\t"])
    def test_empty_command(self, cmd):
        with pytest.raises(CommandParseError):
            parse_command(cmd)

    @pytest.mark.parametrize(
        "cmd",
        [
            "echo 'abc",          # comilla simple sin cerrar
            'echo "abc',          # comilla doble sin cerrar
            "echo $(date",        # sustitución sin cerrar
            "echo `date",         # backtick sin cerrar
        ],
    )
    def test_unterminated_constructs(self, cmd):
        with pytest.raises(CommandParseError):
            parse_command(cmd)

    @pytest.mark.parametrize(
        "cmd",
        [
            "ls; rm -rf /",       # encadenamiento con ;
            "a && b",             # AND lógico
            "a || b",             # OR lógico
            "(subshell)",         # paréntesis sueltos
        ],
    )
    def test_unsupported_operators(self, cmd):
        with pytest.raises(CommandParseError):
            parse_command(cmd)

    @pytest.mark.parametrize("cmd", ["a |", "| a", "a | | b"])
    def test_empty_pipeline_segments(self, cmd):
        with pytest.raises(CommandParseError):
            parse_command(cmd)

    def test_non_string_fails(self):
        with pytest.raises(CommandParseError):
            parse_command(123)  # type: ignore[arg-type]