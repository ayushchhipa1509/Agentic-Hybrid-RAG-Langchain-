from __future__ import annotations

import csv
import io
import json
import mimetypes
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

try:
    from langchain_core.documents import Document
except Exception:  # pragma: no cover - only used without langchain installed
    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: dict


SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".py", ".js", ".ts", ".html", ".xml"}
STRUCTURED_SUFFIXES = {".csv", ".json", ".jsonl"}


class UnsupportedFileError(ValueError):
    """Raised when a file cannot be parsed into text."""


def _read_uploaded_bytes(file: BinaryIO) -> bytes:
    if hasattr(file, "getvalue"):
        return file.getvalue()  # type: ignore[no-any-return]
    position = file.tell() if hasattr(file, "tell") else None
    data = file.read()
    if position is not None and hasattr(file, "seek"):
        file.seek(position)
    return data


def _base_metadata(filename: str) -> dict:
    suffix = Path(filename).suffix.lower()
    return {
        "source": filename,
        "filename": filename,
        "file_type": suffix.lstrip(".") or "unknown",
        "mime_type": mimetypes.guess_type(filename)[0] or "application/octet-stream",
    }


def _decode_text(data: bytes, filename: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnsupportedFileError(f"Could not decode {filename} as text.")


def _load_structured(data: bytes, filename: str) -> list[Document]:
    suffix = Path(filename).suffix.lower()
    metadata = _base_metadata(filename)
    text = _decode_text(data, filename)

    if suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise UnsupportedFileError(f"{filename} does not contain readable CSV rows.")
        docs = []
        for idx, row in enumerate(rows):
            content = "\n".join(f"{key}: {value}" for key, value in row.items())
            docs.append(Document(page_content=content, metadata={**metadata, "row": idx}))
        return docs

    if suffix == ".jsonl":
        docs = []
        for idx, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            docs.append(
                Document(
                    page_content=json.dumps(json.loads(line), ensure_ascii=True, indent=2),
                    metadata={**metadata, "row": idx},
                )
            )
        if not docs:
            raise UnsupportedFileError(f"{filename} does not contain readable JSONL rows.")
        return docs

    payload = json.loads(text)
    return [
        Document(
            page_content=json.dumps(payload, ensure_ascii=True, indent=2),
            metadata=metadata,
        )
    ]


def _load_with_unstructured(data: bytes, filename: str) -> list[Document]:
    try:
        from unstructured.partition.auto import partition
    except Exception as exc:
        raise UnsupportedFileError(
            f"{filename} requires optional parser support. Install unstructured extras."
        ) from exc

    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(data)
        temp_path = temp.name

    try:
        elements = partition(filename=temp_path)
    finally:
        Path(temp_path).unlink(missing_ok=True)

    metadata = _base_metadata(filename)
    docs = []
    for idx, element in enumerate(elements):
        text = str(element).strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        **metadata,
                        "section": idx,
                        "category": getattr(element, "category", None),
                    },
                )
            )
    if not docs:
        raise UnsupportedFileError(f"{filename} did not contain extractable text.")
    return docs


def load_uploaded_file(file: BinaryIO, filename: str | None = None) -> list[Document]:
    resolved_name = filename or getattr(file, "name", "uploaded_file")
    suffix = Path(resolved_name).suffix.lower()
    data = _read_uploaded_bytes(file)
    if not data:
        raise UnsupportedFileError(f"{resolved_name} is empty.")

    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return [
            Document(
                page_content=_decode_text(data, resolved_name),
                metadata=_base_metadata(resolved_name),
            )
        ]
    if suffix in STRUCTURED_SUFFIXES:
        return _load_structured(data, resolved_name)

    return _load_with_unstructured(data, resolved_name)


def load_uploaded_files(files: Iterable[BinaryIO]) -> tuple[list[Document], list[str]]:
    docs: list[Document] = []
    errors: list[str] = []
    for file in files:
        filename = getattr(file, "name", "uploaded_file")
        try:
            docs.extend(load_uploaded_file(file, filename))
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
    return docs, errors
