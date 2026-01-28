import pandas as pd
import networkx as nx
import sys
import os
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard import get_target_word_table_from_df, blend_rgb, get_node_colors_by_strength


def test_blend_rgb_valid_colors():
    """Test blend_rgb with valid RGB colors"""
    color1 = "rgb(255,0,0)"  # Red
    color2 = "rgb(0,255,0)"  # Green
    result = blend_rgb(color1, color2)
    assert result == "rgb(127,127,0)"  # Average


def test_blend_rgb_exception_handling():
    """Test blend_rgb exception handling"""
    color1 = "rgb(abc,def,ghi)"  # Invalid numbers
    color2 = "rgb(0,255,0)"
    default = "rgb(100,100,100)"
    result = blend_rgb(color1, color2, default)
    assert result == default


def test_get_target_word_table_from_df_valid_target():
    """Test get_target_word_table_from_df with valid target"""
    sample_df = pd.DataFrame({
        'apple': [0.0, 0.5, 0.3, 0.1],
        'banana': [0.5, 0.0, 0.8, 0.2],
        'orange': [0.3, 0.8, 0.0, 0.6],
        'grape': [0.1, 0.2, 0.6, 0.0]
    }, index=['apple', 'banana', 'orange', 'grape'])
    
    result = get_target_word_table_from_df(sample_df, "apple", max_neighbors=2)
    
    # Check structure
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    
    # Check columns exist
    expected_columns = [
        "Word", "Word Type", "PPMI Score with Target", 
        "Total Semantic Strength", "Network Centrality", "Similarity Rank"
    ]
    assert list(result.columns) == expected_columns
    
    # Check target word is correctly identified
    assert result.iloc[0]['Word'] == "apple"
    assert result.iloc[0]['Word Type'] == "Target"
    assert result.iloc[0]['Similarity Rank'] == 0


def test_get_node_colors_by_strength_with_numeric_info():
    """Test get_node_colors_by_strength with numeric data"""
    G = nx.Graph()
    G.add_nodes_from(['a', 'b', 'c'])
    
    node_info = {'a': 0.0, 'b': 0.5, 'c': 1.0}
    result = get_node_colors_by_strength(G, node_info)

    # Different strengths must produce different colors
    assert result['a'] != result['b']
    assert result['b'] != result['c']
    # All must be valid RGB strings for proper visualization
    for color in result.values():
        assert color.startswith("rgb(")
        assert color.endswith(")")


if __name__ == "__main__":
    pytest.main([__file__])