from nile_tashkeel.corpus import align, der, normalise_letters, strip_marks, word_spans


def test_align_pairs_marks_with_letters():
    letters, labels = align("كَتَبَ")
    assert letters == ["ك", "ت", "ب"]
    assert labels == ["َ", "َ", "َ"]


def test_shadda_and_vowel_are_one_label():
    letters, labels = align("رَّ")
    assert letters == ["ر"]
    assert labels == ["َّ"]


def test_strip_and_normalise():
    assert strip_marks("كَتَبَ") == "كتب"
    assert normalise_letters("أإآىة") == "ااايه"


def test_word_spans_skip_punctuation():
    letters, _ = align("كَتَبَ، وَلَد")
    spans = word_spans(letters)
    assert len(spans) == 2
    assert [letters[a:b] for a, b in spans] == [["ك", "ت", "ب"], ["و", "ل", "د"]]


def test_der_counts_substitution_deletion_insertion():
    letters = ["ب", "ت"]
    spans = [(0, 2)]
    assert der(["َ", "َ"], ["َ", "َ"], spans)["errors"] == 0
    sub = der(["ُ", "َ"], ["َ", "َ"], spans)
    assert sub["substitutions"] == 1 and sub["der"] == 0.5
    missing = der(["", "َ"], ["َ", "َ"], spans)
    assert missing["deletions"] == 1
    extra = der(["َّ", "َ"], ["َ", "َ"], spans)
    assert extra["insertions"] == 1


def test_case_ending_exclusion_ignores_the_final_mark_on_both_sides():
    letters = ["ب", "ت"]
    spans = [(0, 2)]
    r = der(["َ", "ُ"], ["َ", "َ"], spans, drop_case_ending=True)
    assert r["errors"] == 0 and r["gold_marks"] == 1
