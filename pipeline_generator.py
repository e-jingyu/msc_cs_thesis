"""
Full pipeline: XML -> tokenization -> annotation -> cooc/ppmi computation -> save results.
"""

import gc
import json
import time
from pathlib import Path

from scipy.sparse import save_npz, load_npz

from cooc_ppmi_matrix import build_cooc_ppmi_csr
from nlp_process import tokenize_by_decade
from target_marker import annotate_corpus, flags_to_decade_tokens, TARGET_WORDS


OUTDIR = Path("semantic_network_data")
OUTDIR.mkdir(exist_ok=True)


def load_csr_matrix(matrix_type, decade):
    decade_str = str(decade).replace('.npz', '')
    filename = f"{matrix_type}_{decade_str}.npz"
    path = OUTDIR / filename
    
    if not path.exists():
        raise FileNotFoundError(f"Matrix file not found: {path}")
    
    return load_npz(path)


def load_json(filename):
    path = OUTDIR / filename
    
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_vocab():
    wordtoidx = load_json("wordtoidx.json")
    idxtoword = load_json("idxtoword.json")
    return wordtoidx, idxtoword


def load_target_words():
    return load_json("target_words.json")


def save_json(obj, filename):
    filepath = OUTDIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"Saved: {filename}")


def save_csr(matrix, filename):
    filepath = OUTDIR / filename
    save_npz(filepath, matrix)
    print(f"{filename} saved. Shape: {matrix.shape}")


def main():
    start_time = time.time()
    
    print("Processing XML files and tokenizing text...")
    # Use single-threaded processing to avoid multiprocessing issues in Dash
    decade_tokens = tokenize_by_decade(processes=1)
    
    print("Annotating corpus with target words...")
    unified_flags, _ = annotate_corpus(decade_tokens)
    decade_tokens_by_decade = flags_to_decade_tokens(unified_flags)
    
    print("Computing co-occurrence and PPMI matrices...")
    # Use single-threaded processing to avoid multiprocessing issues in Dash
    result = build_cooc_ppmi_csr(decade_tokens_by_decade, processes=1)
    
    print("Saving matrices and vocabulary...")
    for decade, data in result["decades"].items():
        save_csr(data["cooc"], f"cooc_{decade}.npz")
        save_csr(data["ppmi"], f"ppmi_{decade}.npz")
        
        # Clean up memory
        data["cooc"] = data["ppmi"] = None
        gc.collect()
    
    save_json(result["wordtoidx"], "wordtoidx.json")
    save_json(result["idxtoword"], "idxtoword.json")
    save_json(TARGET_WORDS, "target_words.json")
    
    elapsed = time.time() - start_time
    print(f"All data saved to '{OUTDIR}'. Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()