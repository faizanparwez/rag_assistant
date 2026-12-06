"""Split documents into chunks while preserving metadata and stable chunk IDs."""
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


_HEADERS_TO_SPLIT_ON = [
    ("#", "section"),
    ("##", "subsection"),
    ("###", "subsubsection"),
]


def _make_chunk_id(source: str, section: str, chunk_index: int, content: str) -> str:
    """Generate a deterministic, repeatable ID for a chunk."""
    digest = hashlib.sha256(f"{source}|{section}|{chunk_index}|{content}".encode("utf-8")).hexdigest()[:16]
    return f"{source}::{chunk_index}::{digest}"


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split documents by Markdown headers, then by character count, attaching stable IDs."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Document] = []
    for doc in documents:
        header_docs = header_splitter.split_text(doc.page_content)
        split_docs = text_splitter.split_documents(header_docs)

        for idx, chunk in enumerate(split_docs):
            merged_meta = {**doc.metadata, **chunk.metadata}
            section = merged_meta.get("section", "General")
            merged_meta["section"] = section
            merged_meta["chunk_index"] = idx
            merged_meta["chunk_id"] = _make_chunk_id(
                source=merged_meta.get("source", "unknown"),
                section=section,
                chunk_index=idx,
                content=chunk.page_content,
            )
            chunks.append(Document(page_content=chunk.page_content, metadata=merged_meta))

    return chunks
