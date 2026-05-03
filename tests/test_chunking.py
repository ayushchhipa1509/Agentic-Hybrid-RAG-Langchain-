from src.config import Settings
from src.ingest.chunking import split_documents
from src.ingest.loaders import Document, UnsupportedFileError, load_uploaded_file


def test_chunking_preserves_metadata_and_overlap():
    text = "abcdefghijklmnopqrstuvwxyz" * 5
    docs = [Document(page_content=text, metadata={"filename": "a.txt", "file_type": "txt"})]
    settings = Settings(chunk_size=50, chunk_overlap=10)

    chunks = split_documents(docs, settings)

    assert len(chunks) > 1
    assert all(chunk.metadata["filename"] == "a.txt" for chunk in chunks)
    assert all("content_hash" in chunk.metadata for chunk in chunks)
    assert chunks[0].page_content[-10:] in chunks[1].page_content


def test_unsupported_file_returns_clean_error():
    class FakeFile:
        name = "bad.bin"

        def getvalue(self):
            return b"\x00\x01\x02"

    try:
        load_uploaded_file(FakeFile())
    except UnsupportedFileError as exc:
        assert "bad.bin" in str(exc)
    else:
        raise AssertionError("Expected UnsupportedFileError")
