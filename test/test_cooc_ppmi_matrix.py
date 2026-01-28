import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.append(str(Path(__file__).parent.parent))

from cooc_ppmi_matrix import (
    build_vocab,
    compute_cooccurrence,
    compute_ppmi,
    dict_to_sparse,
    merge_cooc_dicts,
)


def test_build_vocab_with_filtering():
    """Test vocabulary building with both frequency and size filtering."""
    docs = [["hello", "good"], ["hello", "you"], ["rare"]]
    word_to_idx, idx_to_word = build_vocab(docs, min_freq=2, max_vocab_size=100)

    # Only "hello" appears twice, others filtered out
    assert len(word_to_idx) == 1
    assert "hello" in word_to_idx
    assert "rare" not in word_to_idx

    # Test bidirectional mapping
    for word, idx in word_to_idx.items():
        assert idx_to_word[idx] == word


def test_compute_cooccurrence_core():
    """Test core co-occurrence computation logic."""
    docs = [[0, 1, 0, 2]]  
    vocab_size = 3

    cooc = compute_cooccurrence(docs, vocab_size, window_size=2)

    assert isinstance(cooc, dict)
    assert 0 in cooc  # "hello" should have co-occurrences
    assert 1 in cooc[0]  # "hello" co-occurs with "good"
    assert cooc[0][1] == 2  # "hello" appears twice near "good"


def test_compute_ppmi_critical():
    """Test PPMI computation with filtering"""
    # Create matrix where some words co-occur more than expected by chance
    # High diagonal values and some off-diagonal co-occurrence
    data = [1, 15, 3, 15]  # Mix of counts above/below threshold
    rows = [0, 0, 1, 1]
    cols = [0, 1, 0, 1]
    cooc = csr_matrix((data, (rows, cols)), shape=(2, 2))

    ppmi = compute_ppmi(cooc, min_count=2)

    assert isinstance(ppmi, csr_matrix)
    assert ppmi.shape == (2, 2)
    assert np.all(ppmi.data >= 0)  # PPMI values must be non-negative
    assert ppmi[0, 0] == 0  # Low count (1) should be filtered out
   

def test_dict_to_sparse_conversion():
    """Test dictionary to sparse matrix conversion."""
    counts = {0: {1: 5, 2: 3}, 1: {0: 2}}
    vocab_size = 3

    matrix = dict_to_sparse(counts, vocab_size)

    assert isinstance(matrix, csr_matrix)
    assert matrix.shape == (vocab_size, vocab_size)
    assert matrix[0, 1] == 5
    assert matrix[0, 2] == 3
    assert matrix[1, 0] == 2
    assert matrix[2, 2] == 0  # Empty cell should be zero


if __name__ == "__main__":
    pytest.main([__file__])