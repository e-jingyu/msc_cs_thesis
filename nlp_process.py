"""
Natural Language Processing utilities for tokenizing and processing text data.
"""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from prase import process_all_xml, split_corpora_by_decade

# Constants for tokenization
TOKEN_PATTERN = r"\b\w+\b"
ROMAN_NUMERAL_PATTERN = r"^(x{1,3}|xl|l)[ivxlc]*$"
MIN_TOKEN_LENGTH = 2
STOP_WORDS = ENGLISH_STOP_WORDS
BOOL_LITERALS = {"true", "false", "True", "False"}
BOOL_LITERALS_LOWER = {word.lower() for word in BOOL_LITERALS}

# Compiled regex patterns for performance
TOKEN_RE = re.compile(TOKEN_PATTERN)
ROMAN_NUMERAL_RE = re.compile(ROMAN_NUMERAL_PATTERN)


def is_ascii(token):
    try:
        token.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def tokenize(text):
    if not text or len(text) < MIN_TOKEN_LENGTH:
        return []

    # Extract tokens, convert to lowercase, and filter in one pass
    raw_tokens = TOKEN_RE.findall(text.lower())
    return [token for token in raw_tokens if not _should_exclude_token(token)]


def _should_exclude_token(token):
    return (
        token in STOP_WORDS
        or token in BOOL_LITERALS_LOWER
        or len(token) < MIN_TOKEN_LENGTH
        or bool(ROMAN_NUMERAL_RE.match(token))
        or any(char.isdigit() for char in token)
        or not is_ascii(token)
    )


def tokenize_stream(texts):
    for text in texts:
        tokens = tokenize(text)
        if tokens:
            yield tokens


def tokenize_by_decade(processes=None):
    # Process XML files and group by year
    by_year = process_all_xml(processes=processes)
    
    # Split corpora by decade
    decade_raw = split_corpora_by_decade(by_year)
    
    # Tokenize each decade's data
    return {
        decade: list(tokenize_stream(contexts))
        for decade, contexts in decade_raw.items()
    }