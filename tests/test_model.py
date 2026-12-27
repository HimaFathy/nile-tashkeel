import pytest

from nile_tashkeel.corpus import align
from nile_tashkeel.features import prepare, position_class
from nile_tashkeel.model import BackoffTagger, IdentityBaseline, UnigramBaseline

TEXT = "كَتَبَ الْوَلَدُ الدَرْسَ فِي الْبَيْتِ"


def examples(n=40):
    letters, labels = align(TEXT)
    return [(letters, labels)] * n


def test_backoff_learns_a_repeated_text():
    model = BackoffTagger().fit(examples())
    letters, labels = align(TEXT)
    assert model.predict(letters) == labels


def test_identity_baseline_emits_nothing():
    letters, _ = align(TEXT)
    assert IdentityBaseline().predict(letters) == [""] * len(letters)


def test_unigram_baseline_emits_one_label_per_letter():
    model = UnigramBaseline().fit(examples())
    letters, _ = align(TEXT)
    out = model.predict(letters)
    assert len(out) == len(letters)


def test_save_and_load_round_trip(tmp_path):
    model = BackoffTagger().fit(examples())
    path = tmp_path / "m.json.gz"
    model.save(str(path))
    loaded = BackoffTagger.load(str(path))
    letters, _ = align(TEXT)
    assert loaded.predict(letters) == model.predict(letters)


def test_predict_with_source_names_the_level_that_answered():
    model = BackoffTagger().fit(examples())
    letters, _ = align(TEXT)
    _, sources = model.predict_with_source(letters)
    assert set(sources) <= {"w", "ctx5", "ctx3", "ctx2", "ctx1", "prefix",
                            "suffix", "letter", "punct", "default"}


def test_position_class():
    assert position_class(0, 1) == "only"
    assert position_class(0, 3) == "first"
    assert position_class(1, 3) == "mid"
    assert position_class(2, 3) == "last"


def test_prepare_returns_word_list():
    letters, pos_info, words = prepare(list("كتب الولد"))
    assert words == ["كتب", "الولد"]
    assert pos_info[0][1] == 0 and pos_info[4][1] == 0
