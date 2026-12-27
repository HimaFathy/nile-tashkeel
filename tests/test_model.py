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


def test_keys_survive_a_save_and_load(tmp_path):
    """Regression guard: a "|"-joined key turned the int position into a string.

    That bug silently disabled the word-identity level for every model loaded
    from disk, which is how all published numbers were measured before it was
    found.
    """
    examples = [align("كتب الولد الدرس") for _ in range(4)]
    model = BackoffTagger().fit(examples, prune_every=0)
    path = tmp_path / "m.json.gz"
    model.save(str(path))
    loaded = BackoffTagger.load(str(path))
    letters = align("كتب الولد الدرس")[0]
    assert loaded.predict(letters) == model.predict(letters)
    _, sources = loaded.predict_with_source(letters)
    assert "w" in sources, "word-identity level stopped answering after a round trip"


def test_cross_word_levels_sit_below_the_local_windows():
    from nile_tashkeel.features import context_keys, prepare

    folded, pos_info, words = prepare(list("الكتاب"))
    order = [key[0] for key in context_keys(folded, 2, pos_info, words, cross_word=True)]
    assert order.index("ctx5") < order.index("wprev")
    assert order.index("ctx3") < order.index("wprev")
