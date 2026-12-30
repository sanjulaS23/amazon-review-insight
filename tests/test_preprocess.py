from src.preprocess import clean_text

def test_keeps_negation():
    assert "not" in clean_text("It isn't good").split()

def test_removes_html_and_links():
    assert clean_text("<br />Great http://x.com") == "great"