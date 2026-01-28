import sys
import textwrap
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).parent.parent))

from xml_process import extract_year, process_xml_stream


def test_extract_year():
    """Test year extraction from text."""
    assert extract_year("Thursday, 1st July, 1909") == "1909"
    assert extract_year("No year") is None
    assert extract_year("") is None
    assert extract_year("In 1901 and then 1902") == "1901"  # Multiple years


def test_process_xml_stream_basic(tmp_path):
    """Test XML processing with and without years."""
    # Test with year
    xml_with_year = textwrap.dedent("""
        <root>
            <doc>
                <date>Thursday, 1st July, 1909</date>
                <p>First speech.</p>
                <membercontribution>Member speaks.</membercontribution>
                <quote>Quote content.</quote>
            </doc>
        </root>
    """).strip()
    
    f = tmp_path / "test_with_year.xml"
    f.write_text(xml_with_year, encoding='utf-8')
    results = process_xml_stream(str(f))
    
    assert "1909" in results
    assert len(results["1909"]) == 3  # All content tags processed
    assert "First speech." in results["1909"]
    assert "Member speaks." in results["1909"]
    assert "Quote content." in results["1909"]
    
    # Test without year
    xml_without_year = "<root><doc><p>Some speech</p></doc></root>"
    f2 = tmp_path / "test_without_year.xml"
    f2.write_text(xml_without_year, encoding='utf-8')
    results = process_xml_stream(str(f2))
    
    assert all("Some speech" not in txt for txt in results.values())


def test_process_xml_stream_multiple_years(tmp_path):
    """Test XML processing with multiple years."""
    xml = textwrap.dedent("""
        <root>
            <doc>
                <date>1st January, 1909</date>
                <p>First year content.</p>
                <date>15th March, 1910</date>
                <membercontribution>Second year content.</membercontribution>
            </doc>
        </root>
    """).strip()
    
    f = tmp_path / "test.xml"
    f.write_text(xml, encoding='utf-8')
    results = process_xml_stream(str(f))
    
    assert "1909" in results
    assert "1910" in results
    assert "First year content." in results["1909"]
    assert "Second year content." in results["1910"]


if __name__ == "__main__":
    pytest.main([__file__])