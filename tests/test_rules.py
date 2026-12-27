from nile_tashkeel.corpus import align
from nile_tashkeel.rules import apply_rules


def preds(text: str) -> list[str]:
    return align(text)[1]


def test_definite_noun_loses_tanwin():
    letters = align("البيتُ")[0]
    predicted = preds("البيتُ")
    # Pretend the tagger wrongly nunated the final letter.
    predicted[-1] = "\u064f\u064c"          # dammatan
    out, fired = apply_rules(predicted, letters)
    assert out[-1] == "\u064f"
    assert fired["definite_drops_tanwin"] == 1


def test_preposition_governs_the_genitive():
    letters = align("في البيت")[0]
    predicted = preds("في البيت")
    predicted[-1] = "\u064f"                # damma where the gold has kasra
    out, fired = apply_rules(predicted, letters)
    assert out[-1] == "\u0650"
    assert fired["preposition_governs_genitive"] == 1


def test_construct_state_first_term_loses_tanwin():
    letters = align("كتابُ الولد")[0]
    predicted = preds("كتابُ الولد")
    predicted[3] = "\u064f\u064c"           # dammatan on the first term
    out, fired = apply_rules(predicted, letters)
    assert out[3] == "\u064f"
    assert fired["construct_drops_tanwin"] == 1


def test_rules_leave_a_correct_genitive_alone():
    # The input here is fully diacritized, so the ending is already genitive and
    # no rule should touch it.
    letters = align("فِي الْبَيْتِ")[0]
    predicted = preds("فِي الْبَيْتِ")
    out, fired = apply_rules(predicted, letters)
    assert out == predicted
    assert sum(fired.values()) == 0


def test_rules_only_ever_touch_word_final_marks():
    letters, _ = align("فِي الْبَيْتِ")
    predicted = ["" for _ in letters]
    out, _ = apply_rules(predicted, letters)
    from nile_tashkeel.corpus import word_spans

    finals = {end - 1 for _, end in word_spans(letters)}
    changed = {i for i, (a, b) in enumerate(zip(predicted, out)) if a != b}
    assert changed <= finals
