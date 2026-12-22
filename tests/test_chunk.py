from mmrag.ingest.chunk import chunk_document, split_text, table_to_markdown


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


def test_chunk_document_emits_table_and_text():
    pages = [
        {
            "page": 1,
            "text": "Northline Water Annual Report 2024 revenue was 48.6 million.",
            "tables": [{"caption": "Revenue", "rows": [["Region", "Revenue_m"], ["North", "21.4"]]}],
            "images": [],
        }
    ]
    chunks = chunk_document(
        doc_id="annual",
        source_path="annual.pdf",
        pages=pages,
        chunk_size=800,
        overlap=120,
    )
    kinds = {chunk.kind for chunk in chunks}
    assert kinds == {"text", "table"}
