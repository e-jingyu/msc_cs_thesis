from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.sparse import csr_matrix

# Default parameters
DEFAULT_MIN_FREQ = 5
DEFAULT_MAX_VOCAB_SIZE = 5000
DEFAULT_WINDOW_SIZE = 5
DEFAULT_MIN_COUNT = 5


def build_vocab(tokenized_docs, min_freq=DEFAULT_MIN_FREQ, max_vocab_size=DEFAULT_MAX_VOCAB_SIZE):
    counter = Counter()
    for doc in tokenized_docs:
        counter.update(doc)

    # Keep tokens meeting min frequency requirement
    vocab = [word for word, count in counter.items() if count >= min_freq]
    
    # Limit vocabulary size if necessary
    if len(vocab) > max_vocab_size:
        vocab = [word for word, _ in counter.most_common(max_vocab_size)]

    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    return word_to_idx, idx_to_word


def doc_indices(tokenized_docs, word_to_idx):
    for doc in tokenized_docs:
        yield [word_to_idx[word] for word in doc if word in word_to_idx]


# Adapted from: Gensim Word2Vec sliding-window co-occurrence implementation
# Source: RaRe Technologies, gensim/models/word2vec_inner.pyx
# URL: https://github.com/RaRe-Technologies/gensim/blob/develop/gensim/models/word2vec_inner.pyx
# Retrieved: August 2025
def compute_cooccurrence(docs, vocab_size, window_size):
    cooc = defaultdict(lambda: defaultdict(int))

    for doc in docs:
        doc_length = len(doc)
        for idx, token in enumerate(doc):
            start = max(0, idx - window_size)
            end = min(doc_length, idx + window_size + 1)
            
            for j in range(start, end):
                if j == idx:
                    continue
                context = doc[j]
                cooc[token][context] += 1

    return {i: dict(ctx) for i, ctx in cooc.items()}


def merge_cooc_dicts(dicts):
    merged = {}
    for cooc_dict in dicts:
        for i, contexts in cooc_dict.items():
            target = merged.setdefault(i, {})
            for j, value in contexts.items():
                target[j] = target.get(j, 0) + value
    return merged


def dict_to_sparse(counts, vocab_size):
    rows, cols, data = [], [], []
    for i, contexts in counts.items():
        for j, value in contexts.items():
            rows.append(i)
            cols.append(j)
            data.append(value)
    return csr_matrix((data, (rows, cols)), shape=(vocab_size, vocab_size))


# Adapted from: "Co-occurrence Matrix" tutorial (Medium article)
# URL: https://medium.com/swlh/co-occurrence-matrix-9cacc5dd396e
# Retrieved: August 2025
def build_cooc_matrix(docs_idx_iter, vocab_size, window_size=DEFAULT_WINDOW_SIZE, processes=None):
    docs = list(docs_idx_iter)
    
    # Force single-threaded if processes=1 or if we detect potential multiprocessing issues
    if processes == 1:
        merged_counts = compute_cooccurrence(docs, vocab_size, window_size)
        return dict_to_sparse(merged_counts, vocab_size)
    
    num_cpus = processes or cpu_count()
    chunk_size = max(1, len(docs) // num_cpus) if docs else 1
    chunks = [docs[i:i + chunk_size] for i in range(0, len(docs), chunk_size)]
   
    if not chunks:
        merged_counts = {}
    elif len(chunks) == 1:
        merged_counts = compute_cooccurrence(chunks[0], vocab_size, window_size)
    else:
        try:
            with Pool(num_cpus) as pool:
                args = [(chunk, vocab_size, window_size) for chunk in chunks]
                cooc_dicts = pool.starmap(compute_cooccurrence, args)
            merged_counts = merge_cooc_dicts(cooc_dicts)
        except Exception as e:
            print(f"Multiprocessing failed, falling back to single-threaded: {e}")
            # Fallback to single-threaded processing
            merged_counts = compute_cooccurrence(docs, vocab_size, window_size)

    return dict_to_sparse(merged_counts, vocab_size)


# Adapted from: Stack Overflow community snippet on PPMI (sparse matrices)
# URL: https://stackoverflow.com/questions/74100126/ppmi-of-scipy-sparse-matrix
# Retrieved: August 2025
def compute_ppmi(cooc, min_count=DEFAULT_MIN_COUNT):
    cooc = cooc.tocsr().astype(np.float64, copy=False)

    # Apply minimum count threshold
    if min_count is not None and min_count > 1:
        cooc.data[cooc.data < min_count] = 0
        cooc.eliminate_zeros()

    if cooc.nnz == 0:
        return csr_matrix(cooc.shape, dtype=np.float64)
    
    # Compute marginal sums and total count
    sum_rows = np.array(cooc.sum(axis=1)).ravel()
    sum_cols = np.array(cooc.sum(axis=0)).ravel()
    total = float(sum_rows.sum())

    # Avoid division by zero
    if total == 0:
        return csr_matrix(cooc.shape, dtype=np.float64)

    rows, cols = cooc.nonzero()
    ppmi_data = []
    ppmi_rows = []
    ppmi_cols = []
    
    for i, j in zip(rows, cols):
        cnt_ij = cooc[i, j]
        p_ij = cnt_ij / total
        p_i = sum_rows[i] / total
        p_j = sum_cols[j] / total

        if p_ij > 0 and p_i > 0 and p_j > 0:
            pmi = np.log(p_ij / (p_i * p_j))
            ppmi_value = max(0.0, pmi)  # Only keep positive PMI values
            if ppmi_value > 0:  # Only store non-zero PPMI values
                ppmi_data.append(ppmi_value)
                ppmi_rows.append(i)
                ppmi_cols.append(j)
    
    return csr_matrix((ppmi_data, (ppmi_rows, ppmi_cols)), shape=cooc.shape)


def build_cooc_ppmi_csr(decade_tokens, window_size=DEFAULT_WINDOW_SIZE, min_freq=DEFAULT_MIN_FREQ,
                        max_vocab_size=DEFAULT_MAX_VOCAB_SIZE, min_count=DEFAULT_MIN_COUNT,
                        processes=None):
    # Build global vocabulary from all documents
    all_docs = [doc for docs in decade_tokens.values() for doc in docs]
    wordtoidx, idxtoword = build_vocab(all_docs, min_freq, max_vocab_size)
    vocab_size = len(wordtoidx)

    result = {"wordtoidx": wordtoidx, "idxtoword": idxtoword, "decades": {}}
    
    # Process each decade
    for decade, token_lists in decade_tokens.items():
        docs_idx = list(doc_indices(token_lists, wordtoidx))
        cooc = build_cooc_matrix(docs_idx, vocab_size, window_size, processes)
        ppmi = compute_ppmi(cooc, min_count)
        
        result["decades"][decade] = {
            "doc_count": len(token_lists),
            "cooc": cooc,
            "ppmi": ppmi
        }

    return result