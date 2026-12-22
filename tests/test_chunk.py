from mmrag.ingest.chunk import chunk_document, is_front_matter, split_text, table_row_facts, table_to_markdown


def test_split_text_keeps_overlap():
    text = "alpha " * 80
    parts = split_text(text, size=80, overlap=20)
    assert len(parts) > 1
    assert parts[0][-10:] in parts[1] or parts[1][:10] in parts[0]


def test_table_markdown_keeps_header():
    md = table_to_markdown([["Region", "Revenue"], ["North", "21.4"]], "Sales")
    assert "Region" in md
    assert "North" in md
    assert md.startswith("Sales")


def test_table_row_facts_repeat_headers():
    facts = table_row_facts(
        [["Function", "Category Identifier"], ["Govern (GV)", "GV.OC"]],
        "CSF Core",
    )
    assert facts
    assert "GV.OC" in facts[0]
    assert "Category Identifier" in facts[0]


def test_chunk_document_emits_table_text_and_caption():
    pages = [
        {
            "page": 1,
                "text": "Fig. 2. Lifecycle and Key Dimensions of an AI System.\n3.1 Valid and Reliable\nThe system should be valid and reliable across the stated operating conditions.",
            "tables": [{"caption": "Table 1 Categories", "rows": [["Function", "Id"], ["GOVERN", "GV"]]}],
            "images": [],
            "captions": ["Fig. 2. Lifecycle and Key Dimensions of an AI System."],
        }
    ]
    chunks = chunk_document(
        doc_id="rmf",
        source_path="rmf.pdf",
        pages=pages,
        chunk_size=800,
        overlap=120,
    )
    kinds = {chunk.kind for chunk in chunks}
    assert "text" in kinds
    assert "table" in kinds
    assert "caption" in kinds


def test_front_matter_detects_toc_leaders():
    assert is_front_matter("Table of Contents 1. Introduction ........ 4")
    assert not is_front_matter("Residual risk is risk remaining after risk treatment.")
