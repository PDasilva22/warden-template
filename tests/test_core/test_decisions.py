"""Tests de la cascada de decisiones (CheapProvider + CascadeDecisionProvider)."""

import pytest

from warden.core.decisions import (
    CascadeDecisionProvider,
    CheapProvider,
    Decision,
    DecisionError,
    IDecisionProvider,
)


class FakeProvider:
    """Proveedor de test: devuelve una decisión con confianza fija."""

    def __init__(self, name: str, option: str, confidence: float, options=None):
        self.name = name
        self._option = option
        self._confidence = confidence
        self.calls = 0
        self._options = options

    def choose(self, state, question, options):
        self.calls += 1
        opt = self._option if self._option in options else options[0]
        others = [o for o in options if o != opt]
        probs = {opt: self._confidence}
        rest = (1.0 - self._confidence) / len(others) if others else 0.0
        for o in others:
            probs[o] = rest
        return Decision(option=opt, probabilities=probs, decided_by=self.name)


class TestDecision:
    def test_confidence_is_max_probability(self):
        d = Decision(option="a", probabilities={"a": 0.8, "b": 0.2})
        assert d.confidence == 0.8

    def test_confidence_empty_probabilities(self):
        d = Decision(option="a", probabilities={})
        assert d.confidence == 0.0

    def test_provenance_fields(self):
        d = Decision(option="a", probabilities={"a": 1.0}, decided_by="cheap")
        assert d.decided_by == "cheap"


class TestCheapProvider:
    def test_satisfies_protocol(self):
        assert isinstance(CheapProvider(), IDecisionProvider)

    def test_lexical_match_wins(self):
        p = CheapProvider()
        d = p.choose(None, "¿debo hacer deploy a producción?", ["deploy", "rollback"])
        assert d.option == "deploy"
        assert d.decided_by == "cheap"
        assert d.confidence > 0.5

    def test_deterministic(self):
        p = CheapProvider()
        args = ({"k": 1}, "deploy production now", ["deploy", "rollback", "ignore"])
        d1 = p.choose(*args)
        d2 = p.choose(*args)
        assert d1.option == d2.option
        assert d1.probabilities == d2.probabilities

    def test_no_signal_gives_uniform_low_confidence(self):
        p = CheapProvider()
        d = p.choose(None, "xyz", ["aaa", "bbb"])
        assert d.probabilities == {"aaa": 0.5, "bbb": 0.5}
        assert d.confidence == 0.5

    def test_empty_options_raises(self):
        with pytest.raises(DecisionError):
            CheapProvider().choose(None, "q", [])


class TestCascade:
    def test_cheap_sufficient_does_not_call_expensive(self):
        cheap = CheapProvider()
        expensive = FakeProvider("expensive", "rollback", 0.99)
        casc = CascadeDecisionProvider([cheap, expensive], threshold=0.7)
        d = casc.choose(None, "should I deploy?", ["deploy", "rollback"])
        assert d.decided_by == "cheap"
        assert expensive.calls == 0

    def test_escalates_when_cheap_is_uncertain(self):
        cheap = FakeProvider("cheap", "deploy", 0.5)  # confianza < umbral
        expensive = FakeProvider("llm", "deploy", 0.9)
        casc = CascadeDecisionProvider([cheap, expensive], threshold=0.7)
        d = casc.choose(None, "xyz", ["deploy", "rollback"])
        assert d.decided_by == "llm"
        assert d.option == "deploy"
        assert cheap.calls == 1
        assert expensive.calls == 1

    def test_threshold_boundary_is_inclusive(self):
        exact = FakeProvider("exact", "a", 0.7)
        casc = CascadeDecisionProvider([exact], threshold=0.7)
        d = casc.choose(None, "q", ["a", "b"])
        assert d.decided_by == "exact"

    def test_all_below_threshold_raises(self):
        p1 = FakeProvider("p1", "a", 0.4)
        p2 = FakeProvider("p2", "b", 0.5)
        casc = CascadeDecisionProvider([p1, p2], threshold=0.9)
        with pytest.raises(DecisionError):
            casc.choose(None, "q", ["a", "b", "c"])

    def test_empty_providers_raises(self):
        with pytest.raises(DecisionError):
            CascadeDecisionProvider([], threshold=0.5)

    @pytest.mark.parametrize("threshold", [-0.1, 1.5])
    def test_invalid_threshold_raises(self, threshold):
        with pytest.raises(DecisionError):
            CascadeDecisionProvider([CheapProvider()], threshold=threshold)

    def test_invalid_option_from_provider_raises(self):
        class Rogue:
            name = "rogue"

            def choose(self, state, question, options):
                return Decision(
                    option="zzz-fuera",
                    probabilities={"zzz-fuera": 1.0},
                    decided_by=self.name,
                )

        casc = CascadeDecisionProvider([Rogue()], threshold=0.5)
        with pytest.raises(DecisionError):
            casc.choose(None, "q", ["a", "b"])

    def test_non_decision_from_provider_raises(self):
        class Bad:
            name = "bad"

            def choose(self, state, question, options):
                return "no-es-decision"

        casc = CascadeDecisionProvider([Bad()], threshold=0.5)
        with pytest.raises(DecisionError):
            casc.choose(None, "q", ["a", "b"])

    def test_empty_options_raises(self):
        casc = CascadeDecisionProvider([CheapProvider()], threshold=0.5)
        with pytest.raises(DecisionError):
            casc.choose(None, "q", [])