import pytest
import numpy as np
import networkx as nx
from unittest.mock import patch
from scipy.sparse import csr_matrix
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_utils import (
    compute_threshold,
    build_networkx_graph_from_matrix,
    build_knn_graph,
    filter_by_degree_centrality,
    _load_matrix_and_words
)


def test_ppmi_vs_cooc_behavior():
    """Test the key difference between PPMI and co-occurrence threshold calculation."""
    arr = np.array([[0, 2, 4], [1, 0, 6], [3, 5, 0]])
    tval = 0.5
    
    # PPMI should return tval directly
    ppmi_result = compute_threshold(arr, "ppmi", tval)
    assert ppmi_result == 0.5
    
    # COOC should use percentile formula
    cooc_result = compute_threshold(arr, "cooc", tval)
    expected_percentile = tval * 18 + 10  # 19th percentile
    pos_values = arr[arr > 0]
    expected = np.percentile(pos_values, expected_percentile)
    assert cooc_result == expected


def test_edge_case_no_positive_values():
    """Test that matrix has no positive values."""
    arr = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    result = compute_threshold(arr, "cooc", 0.5)
    assert result == 0


def test_threshold_filtering_and_weights():
    """Test that thresholding works correctly and weights are preserved."""
    arr = np.array([[0, 0.5, 0.2], [0.5, 0, 0.8], [0.2, 0.8, 0]])
    words = ["A", "B", "C"]
    threshold = 0.3
    
    G = build_networkx_graph_from_matrix(arr, words, threshold)
    
    # Only edges above threshold should exist
    assert G.number_of_edges() == 2  # Only 0.5 and 0.8 > 0.3
    assert G.has_edge("A", "B") and G["A"]["B"]["weight"] == 0.5
    assert G.has_edge("B", "C") and G["B"]["C"]["weight"] == 0.8
    assert not G.has_edge("A", "C")  # 0.2 < 0.3


def test_knn_with_threshold_interaction():
    """Test the interaction between k-nearest neighbors and threshold."""
    arr = np.array([
        [0, 0.9, 0.2, 0.1],  # A: neighbors B(0.9), C(0.2), D(0.1)
        [0.9, 0, 0.3, 0.05], # B: neighbors A(0.9), C(0.3), D(0.05)
        [0.2, 0.3, 0, 0.8],  # C: neighbors D(0.8), B(0.3), A(0.2)
        [0.1, 0.05, 0.8, 0]  # D: neighbors C(0.8), A(0.1), B(0.05)
    ])
    words = ["A", "B", "C", "D"]
    threshold = 0.25
    k = 2
    
    G = build_knn_graph(arr, words, threshold, k)
    
    # A should connect to B (0.9 > 0.25) but NOT C (0.2 < 0.25)
    # Even though C would be in A's top-2 neighbors
    assert G.has_edge("A", "B")
    assert not G.has_edge("A", "C")  # Threshold filtering
    assert G.has_edge("C", "D")  # C connects to D (0.8 > 0.25)


def test_percentile_filtering_correctness():
    """Test that percentile filtering works correctly for network analysis."""
    G = nx.Graph()
    # Create a graph with clear centrality differences
    G.add_edges_from([("Hub", "A"), ("Hub", "B"), ("Hub", "C"), ("Hub", "D"), ("A", "B")])
    
    # Hub has degree 4, A and B have degree 2, C and D have degree 1
    filtered_G = filter_by_degree_centrality(G, 60)  # Keep top 60%
    
    # Should definitely keep the hub
    assert "Hub" in filtered_G.nodes()
    # Should have at least 3 nodes (Hub + top degree nodes)
    assert filtered_G.number_of_nodes() >= 3


def test_empty_graph_safety():
    """Test that empty graph doesn't crash."""
    G = nx.Graph()
    filtered_G = filter_by_degree_centrality(G, 50)
    assert filtered_G.number_of_nodes() == 0


@patch('network_utils.load_csr_matrix')
@patch('network_utils.load_vocab')
@patch('network_utils.run_pipeline')
def test_pipeline_fallback_on_missing_data(mock_pipeline, mock_vocab, mock_matrix):
    """Test that pipeline runs when data files are missing - critical for first-time users."""
    # Simulate missing files on first call, then successful load
    mock_matrix_data = csr_matrix(np.array([[1, 2]]))
    mock_matrix.side_effect = [FileNotFoundError(), mock_matrix_data]
    mock_vocab.return_value = ({"word1": 0}, {0: "word1"})
    
    # This should not crash and should run pipeline
    arr, words = _load_matrix_and_words("cooc", "1950")
    
    # Pipeline should be called exactly once
    mock_pipeline.assert_called_once()
    assert words == ["word1"]


if __name__ == "__main__":
    pytest.main([__file__])