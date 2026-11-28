"""Duration budget knobs (#18, #20). Text only, no weights:  pytest tests/test_duration_budget.py"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import prep_text as PT  # noqa: E402
import chant_text as C  # noqa: E402

SPS = 0.26
SARVAM = "सर्वं ह्येतद् ब्रह्मायमात्मा ब्रह्म सोऽयमात्मा चतुष्पात्"


@pytest.fixture
def knobs(monkeypatch):
    for k in ("MORA_ANUSVARA", "MORA_VISARGA", "MIN_GEN_SEC"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def kn(text):
    return PT.model_text(text)          # the renderers' default (no_sandhi=True)


def test_defaults_are_the_old_budget(knobs):
    for t in ("ॐ", "ॐ नमः शिवाय", SARVAM, "वसुदेवसुतं देवं कंसचाणूरमर्दनम्"):
        s = kn(t)
        assert C.n_moras(s) == C.n_aksharas(s)
        assert C.gen_budget_sec(C.n_moras(s), SPS) == pytest.approx(C.n_aksharas(s) * SPS)


def test_floor_lifts_short_lines_only(knobs):
    knobs.setenv("MIN_GEN_SEC", "2.4")
    assert C.gen_budget_sec(C.n_moras(kn("ॐ")), SPS) == pytest.approx(2.4)   # was 0.26 s
    long = kn("वसुदेवसुतं देवं कंसचाणूरमर्दनम् देवकीपरमानन्दं कृष्णं वन्दे जगद्गुरुम्")
    assert C.gen_budget_sec(C.n_moras(long), SPS) == pytest.approx(C.n_aksharas(long) * SPS)


def test_anusvara_and_visarga_are_credited(knobs):
    knobs.setenv("MORA_ANUSVARA", "1.0")
    knobs.setenv("MORA_VISARGA", "1.0")
    s = kn("रामः रामं")                                     # one visarga, one anusvāra
    assert C.n_moras(s) == C.n_aksharas(s) + 2
    plain = kn("राम राम")
    assert C.n_moras(plain) == C.n_aksharas(plain)       # nothing to credit, nothing changes


@pytest.mark.parametrize("bad", ["not-a-number", "nan", "inf", "-1"])
def test_bad_values_fall_back_to_off(knobs, bad):
    knobs.setenv("MIN_GEN_SEC", bad)
    knobs.setenv("MORA_ANUSVARA", bad)
    assert C.gen_budget_sec(3, SPS) == pytest.approx(3 * SPS)
    s = kn("रामं")
    assert C.n_moras(s) == C.n_aksharas(s)


def test_floor_is_per_pada(knobs):
    # the floor is not only for mantra openings: an 8-akṣara pāda on its own is lifted too
    knobs.setenv("MIN_GEN_SEC", "2.4")
    pada = kn("धर्मक्षेत्रे कुरुक्षेत्रे")
    assert C.n_aksharas(pada) == 8
    assert 8 * SPS < 2.4
    assert C.gen_budget_sec(C.n_moras(pada), SPS) == pytest.approx(2.4)


def test_anusvara_credit_survives_respelling(knobs):
    # the renderers respell mid-line anusvāras as dead nasals before counting (सर्वं ह्ये -> ಸರ್ವಮ್),
    # so the credit is taken from the text before respelling
    knobs.setenv("MORA_ANUSVARA", "1.0")
    base = kn(SARVAM)
    respelled = C._danda_fix(C._visarga_ksha(C._anusvara_m(base)))
    assert "ಂ" not in respelled
    assert C.n_moras(respelled) == C.n_aksharas(respelled)               # nothing left to see
    assert C.n_moras(respelled, base) == C.n_aksharas(respelled) + 1     # सर्वं credited
