"""Discover and load Markdown knowledge-base documents with frontmatter metadata."""
from pathlib import Path
import re
from langchain_core.documents import Document


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value frontmatter and return (metadata, body)."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    metadata: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()

    body = text[match.end():]
    return metadata, body


def load_documents(knowledge_base_dir: str | Path) -> list[Document]:
    """Load all Markdown files under knowledge_base_dir as LangChain Documents."""
    base_path = Path(knowledge_base_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {base_path}")

    documents: list[Document] = []
    for md_file in sorted(base_path.rglob("*.md")):
        raw_text = md_file.read_text(encoding="utf-8")
        frontmatter, body = _parse_frontmatter(raw_text)
        metadata = {
            "source": md_file.name,
            "source_path": str(md_file.relative_to(base_path)).replace("\\", "/"),
            "title": frontmatter.get("title", md_file.stem),
            "document_type": frontmatter.get("document_type", "policy"),
            "effective_date": frontmatter.get("effective_date", ""),
            "version": frontmatter.get("version", ""),
        }
        documents.append(Document(page_content=body.strip(), metadata=metadata))

    return documents
