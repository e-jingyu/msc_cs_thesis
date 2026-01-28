"""Target word marking and annotation utilities for corpus analysis."""

TARGET_WORDS = [
    'internal', 'avoidance', 'execution', 'population',
    'health', 'representative', 'delegation', 'address', 'foreign',
    'fair', 'free', 'food', 'reform', 'freedom', 'immigration'
]


def mark_token_flags(tokenized_corpus, target_words=TARGET_WORDS):
    if not tokenized_corpus:
        return []

    return [[token in target_words for token in text] for text in tokenized_corpus]


def extract_target_positions(tokenized_corpus, target_words=TARGET_WORDS):
    positions = {word: [] for word in target_words}
    
    if not tokenized_corpus:
        return positions

    for text_idx, text in enumerate(tokenized_corpus):
        if not text:
            continue
        for token_idx, token in enumerate(text):
            if token in target_words:
                positions[token].append((text_idx, token_idx))
    
    return positions


def annotate_corpus(decade_tokens, target_words=TARGET_WORDS):
    unified_flags = []
    unified_positions = {word: [] for word in target_words}

    doc_id = 0
    for decade, tokenized_corpus in decade_tokens.items():
        for text in tokenized_corpus:
            flags = [token in target_words for token in text]
            unified_flags.append({
                "doc_id": doc_id,
                "decade": decade,
                "tokens": text,
                "flags": flags
            })

            for token_idx, token in enumerate(text):
                if token in target_words:
                    unified_positions[token].append((doc_id, decade, token_idx))
            
            doc_id += 1

    return unified_flags, unified_positions


def flags_to_decade_tokens(unified_flags):
    corpora_by_decade = {}
    
    for item in unified_flags:
        decade = item["decade"]
        tokens = item["tokens"]
        corpora_by_decade.setdefault(decade, []).append(tokens)
    
    return corpora_by_decade