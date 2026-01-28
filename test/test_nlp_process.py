import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).parent.parent))

from nlp_process import tokenize, is_ascii

try:
    import sklearn
except ImportError:
    pytest.skip("sklearn not available", allow_module_level=True)


def test_tokenize_basic():
    """Test basic tokenization functionality"""
    text = "This is a test sentence and VIII"
    tokens = tokenize(text)

    assert "test" in tokens and "sentence" in tokens
    assert "the" not in tokens  # stop word filtered
    assert "viii" in tokens  # doesn't match roman numeral pattern
    assert all(t.isascii() for t in tokens)


def test_tokenize_edge_cases():
    """Test tokenization with edge cases and all filtering rules"""
    # Empty and invalid inputs
    assert tokenize("") == []
    assert tokenize(None) == []
    assert tokenize("a") == []  # too short
    
    # Mixed content filtering - tests all exclusion rules
    text = "Hello123 café TRUE 42 test xi"
    tokens = tokenize(text)
    
    assert "test" in tokens  # valid token
    assert "hello123" not in tokens  # contains digit
    assert "café" not in tokens  # non-ASCII
    assert "true" not in tokens  # boolean literal
    assert "42" not in tokens  # all digits
    assert "xi" not in tokens  # roman numeral


def test_is_ascii():
    """Test ASCII validation"""
    assert is_ascii("hello")
    assert is_ascii("test123")
    assert not is_ascii("café")
    assert not is_ascii("naïve")
    assert is_ascii("")


if __name__ == "__main__":
    pytest.main([__file__])