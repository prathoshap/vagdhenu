"""Bīja syllables keep their anusvāra (#12, #13). Text only, no weights:  pytest tests/test_bija_anusvara.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import pytest  # noqa: E402

import prep_text as PT  # noqa: E402
import chant_text as C  # noqa: E402


@pytest.fixture(params=["plain", "sandhi"])
def model(request):
    """The text the anusvāra pass sees, on both frontends (render_one's default no_sandhi=True is plain)."""
    if request.param == "plain":
        return lambda text: C._anusvara_m(PT.model_text(text))
    return lambda text: C._anusvara_m(PT.model_text_sandhi(text, echo_final=False))


def test_mantra_opening_bijas_stay_nasalised(model):
    assert model("ॐ ऐं ह्रीं क्लीं चामुण्डायै विच्चे").split()[:4] == ["ಓಂ", "ಐಂ", "ಹ್ರೀಂ", "ಕ್ಲೀಂ"]
    assert model("ॐ नमः शिवाय").startswith("ಓಂ ")            # was ಓನ್ ("on namaḥ")
    assert model("गं गणपतये नमः").startswith("ಗಂ ")
    assert model("ॐ श्रीं ह्रीं श्रीं कमले कमलालये").split()[:4] == ["ಓಂ", "ಶ್ರೀಂ", "ಹ್ರೀಂ", "ಶ್ರೀಂ"]


def test_same_result_from_kannada_and_devanagari_input(model):
    assert model("ಓಂ ಐಂ ಹ್ರೀಂ ಕ್ಲೀಂ ಚಾಮುಣ್ಡಾಯೈ") == model("ॐ ऐं ह्रीं क्लीं चामुण्डायै")


def test_ordinary_verse_is_unchanged(model):
    # word-final anusvāra in ordinary words still assimilates to the next consonant
    assert model("वसुदेवसुतं देवं कंसचाणूरमर्दनम्") == "ವಸುದೇವಸುತನ್ ದೇವಙ್ ಕಮ್ಸಚಾಣೂರಮರ್ದನಮ್"
    assert model("तं तथा कृपयाविष्टम्").startswith("ತನ್ ")
    assert model("किं नो राज्येन गोविन्द").startswith("ಕಿನ್ ")


def test_ambiguous_bijas_need_company(model):
    # यं / हं / लं ... are also ordinary words: alone or doubled they behave as before
    assert model("यं यं वापि स्मरन्भावम्").startswith("ಯಮ್ ಯಮ್ ")
    # in a run of bījas (the cakra bījas) they are kept
    assert model("लं वं रं यं हं").split() == ["ಲಂ", "ವಂ", "ರಂ", "ಯಂ", "ಹಂ"]
    # next to an unambiguous bīja too
    assert model("ॐ हं हनुमते नमः").split()[:2] == ["ಓಂ", "ಹಂ"]


def test_switch_off_restores_old_behaviour(model, monkeypatch):
    monkeypatch.setattr(C, "_KEEP_BIJA", False)
    assert model("ॐ ऐं ह्रीं क्लीं चामुण्डायै").split()[:4] == ["ಓಮ್", "ಐಮ್", "ಹ್ರೀಙ್", "ಕ್ಲೀಞ್"]


def test_full_respelling_chain(model):
    # mid-line bījas stay ಂ through the whole chain; a pāda-final one is still ಮ್ (_danda_fix, as on main)
    full = lambda t: C._danda_fix(C._visarga_ksha(model(t)))
    assert full("ॐ ऐं ह्रीं क्लीं चामुण्डायै विच्चे").split()[:4] == ["ಓಂ", "ಐಂ", "ಹ್ರೀಂ", "ಕ್ಲೀಂ"]
    assert full("लं वं रं यं हं").split() == ["ಲಂ", "ವಂ", "ರಂ", "ಯಂ", "ಹಮ್"]
    assert full("ॐ") == "ಓಮ್"
