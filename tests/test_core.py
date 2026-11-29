from core import normalize


def test_normalize_masks_urls_and_numbers():
    assert normalize('Pay at https://evil.example/login within 24 hours') == 'pay at URL within NUMBER hours'


def test_normalize_collapses_whitespace():
    assert normalize('  Hello\n\n  World  ') == 'hello world'


def test_normalize_masks_numbers():
    assert normalize('meeting at 2 pm') == 'meeting at NUMBER pm'
