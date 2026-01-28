import json
import pytest
from pathlib import Path
from unittest.mock import patch
from scipy.sparse import csr_matrix, save_npz, load_npz

import sys
sys.path.append(str(Path(__file__).parent.parent))

from pipeline_generator import load_csr_matrix, load_json, save_json, load_vocab


def test_load_csr_matrix(tmp_path):
    matrix = csr_matrix([[1, 2, 0], [0, 0, 3], [4, 0, 5]])
    file = tmp_path / "cooc_2000.npz"
    save_npz(file, matrix)
    
    with patch('pipeline_generator.OUTDIR', tmp_path):
        loaded = load_csr_matrix("cooc", "2000")
        assert loaded.shape == matrix.shape
        
        with pytest.raises(FileNotFoundError):
            load_csr_matrix("cooc", "1950")


def test_json_operations(tmp_path):
    data = {"word1": 0, "word2": 1}
    
    with patch('pipeline_generator.OUTDIR', tmp_path):
        save_json(data, "test.json")
        loaded = load_json("test.json")
        assert loaded == data
        
        with pytest.raises(FileNotFoundError):
            load_json("nonexistent.json")


def test_load_vocab(tmp_path):
    wordtoidx = {"hello": 0, "world": 1}
    idxtoword = {"0": "hello", "1": "world"}
    
    with open(tmp_path / "wordtoidx.json", "w") as f:
        json.dump(wordtoidx, f)
    with open(tmp_path / "idxtoword.json", "w") as f:
        json.dump(idxtoword, f)
    
    with patch('pipeline_generator.OUTDIR', tmp_path):
        w2i, i2w = load_vocab()
        assert w2i == wordtoidx
        assert i2w == idxtoword


if __name__ == "__main__":
    pytest.main([__file__])
