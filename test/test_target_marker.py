import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).parent.parent))

from target_marker import mark_token_flags, extract_target_positions, annotate_corpus


def test_mark_token_flags():
    corpus = [["health", "care"], ["food", "safety", "internal"]]
    flags = mark_token_flags(corpus)
    assert flags[0] == [True, False]
    assert flags[1] == [True, False, True]


def test_extract_target_positions():
    corpus = [["health", "care"], ["food", "health"]]
    positions = extract_target_positions(corpus)
    assert positions["health"] == [(0, 0), (1, 1)]
    assert positions["food"] == [(1, 0)]
    assert positions["internal"] == []


def test_annotate_corpus():
    decade_tokens = {
        "1900s": [["health", "care"], ["food", "safety"]],
        "1910s": [["internal", "affairs"]]
    }
    flags, positions = annotate_corpus(decade_tokens)
    assert len(flags) == 3
    assert flags[0]["decade"] == "1900s"
    assert flags[2]["decade"] == "1910s"
    assert positions["health"] == [(0, "1900s", 0)]
    assert positions["food"] == [(1, "1900s", 0)]
    assert positions["internal"] == [(2, "1910s", 0)]


if __name__ == "__main__":
    pytest.main([__file__])