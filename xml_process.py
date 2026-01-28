"""
XML processing utilities for extracting text content from parliamentary documents.

It provides functions to parse XML files and extract text content
organized by year from specific XML tags.
"""

import re
from lxml import etree


# XML tags to extract text content from
CONTENT_TAGS = ("membercontribution", "p", "quote")

# Regular expression to match years (1900-2099)
YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")


def extract_year(text):
    if not text:
        return None

    match = YEAR_PATTERN.search(text)
    return match.group() if match else None


def process_xml_stream(file_path):
    results = {}
    current_year = None

    # Tags to parse: date tag for year extraction + content tags
    parse_tags = ("date",) + CONTENT_TAGS

    try:
        # Use iterparse for memory-efficient processing of large XML files
        context = etree.iterparse(
            file_path,
            events=("end",),
            tag=parse_tags,
            recover=True,  # Continue parsing even if XML is malformed
            huge_tree=True,  # Allow processing of very large XML files
        )

        for _, elem in context:
            text = (elem.text or "").strip()
            
            if elem.tag == "date":
                # Extract year from date elements
                current_year = extract_year(text)
            elif elem.tag in CONTENT_TAGS and current_year and text:
                # Add non-empty text content to results for current year
                results.setdefault(current_year, []).append(text)

            # Clear element to free memory
            elem.clear()

    except Exception as e:
        print(f"Error processing XML file '{file_path}': {e}")
        raise

    return results
