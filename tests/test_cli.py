from nile_tashkeel.cli import diacritize
from nile_tashkeel.corpus import align, strip_marks
from nile_tashkeel.model import BackoffTagger

TEXT = "كَتَبَ الْوَلَدُ"


def test_diacritize_keeps_letters_and_adds_marks():
    letters, labels = align(TEXT)
    model = BackoffTagger().fit([(letters, labels)] * 40)
    out = diacritize(model, TEXT)
    assert strip_marks(out) == strip_marks(TEXT)
    assert out != strip_marks(TEXT)
