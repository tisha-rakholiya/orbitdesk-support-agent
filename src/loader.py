"""
loader.py
---------
Loads the OrbitDesk knowledge-base markdown files and the resolved_cases.json
file into a single flat list of "documents" that the retrieval node can search
over. Each document has a stable id, a short text chunk, and metadata that the
verification node uses later (e.g. whether a resolved case is superseded).

Why chunk this way (design decision, explained in README too):
- KB docs are short (a few paragraphs each), so we split on markdown "##"
  headings rather than doing fixed-size chunking. This keeps each chunk
  topically coherent, which matters more for a 10-document knowledge base
  than squeezing out extra recall with smaller windows.
- Resolved cases are already short structured JSON, so each case becomes one
  document instead of being split further.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Doc:
    doc_id: str            # e.g. "KB-003" or "CASE-1041"
    source: str            # "knowledge_base" or "resolved_case"
    title: str
    text: str               # the chunk text used for embedding / matching
    status: str = "current"  # "current" | "resolved" | "escalated" | "superseded"
    filename: Optional[str] = None
    section: Optional[str] = None
    tags: List[str] = field(default_factory=list)


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def _parse_frontmatter(raw: str):
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    fm_block, body = m.group(1), m.group(2)
    meta = {}
    for line in fm_block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if v.startswith("[") and v.endswith("]"):
            v = [t.strip() for t in v.strip("[]").split(",") if t.strip()]
        meta[k] = v
    return meta, body


def _split_sections(body: str, title: str):
    """Split a KB markdown body on '## ' headings. Returns list of (section, text)."""
    parts = re.split(r"\n(?=## )", body.strip())
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.splitlines()
        if lines[0].startswith("## "):
            section = lines[0][3:].strip()
            text = "\n".join(lines[1:]).strip()
        else:
            # leading chunk before the first "##" heading (the intro paragraph)
            section = title
            text = part
            # strip a leading "# Title" line if present
            text = re.sub(r"^#\s+.*\n?", "", text).strip()
        if text:
            out.append((section, text))
    return out


def load_knowledge_base(kb_dir: Path) -> List[Doc]:
    docs: List[Doc] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        doc_id = meta.get("document_id", path.stem)
        title = meta.get("title", path.stem)
        status = meta.get("status", "current")
        tags = meta.get("tags", [])
        for section, text in _split_sections(body, title):
            docs.append(
                Doc(
                    doc_id=doc_id,
                    source="knowledge_base",
                    title=title,
                    text=f"{title} — {section}: {text}",
                    status=status,
                    filename=path.name,
                    section=section,
                    tags=tags if isinstance(tags, list) else [tags],
                )
            )
    return docs


def load_resolved_cases(cases_path: Path) -> List[Doc]:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    docs: List[Doc] = []
    for case in data.get("cases", []):
        symptoms = "; ".join(case.get("symptoms", []))
        resolution = " -> ".join(case.get("resolution", []))
        text = (
            f"{case['title']}. Symptoms: {symptoms}. "
            f"Resolution: {resolution}."
        )
        if case.get("important_limit"):
            text += f" Important limit: {case['important_limit']}"
        if case.get("superseded_reason"):
            text += f" Superseded reason: {case['superseded_reason']}"
        docs.append(
            Doc(
                doc_id=case["case_id"],
                source="resolved_case",
                title=case["title"],
                text=text,
                status=case.get("status", "resolved"),
                filename="resolved_cases.json",
                tags=case.get("source_documents", []),
            )
        )
    return docs


def load_all(data_dir: Path) -> List[Doc]:
    docs = load_knowledge_base(data_dir / "knowledge_base")
    docs += load_resolved_cases(data_dir / "resolved_cases.json")
    return docs


if __name__ == "__main__":
    # quick manual sanity check: python -m src.loader
    here = Path(__file__).resolve().parent.parent / "data"
    all_docs = load_all(here)
    print(f"Loaded {len(all_docs)} chunks")
    for d in all_docs[:5]:
        print(f"- [{d.doc_id}] ({d.status}) {d.text[:80]}...")
