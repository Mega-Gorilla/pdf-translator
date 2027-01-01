# SPDX-License-Identifier: Apache-2.0
"""Original PDF paragraphs shared across language-specific exports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pdf_translator.core.models import Paragraph
from pdf_translator.output.base_summary import BaseSummary
from pdf_translator.output.translation_document import SCHEMA_VERSION


@dataclass
class BaseDocumentMetadata:
    source_file: str
    source_lang: str
    page_count: int
    paragraph_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseDocumentMetadata:
        return cls(
            source_file=data["source_file"],
            source_lang=data["source_lang"],
            page_count=data["page_count"],
            paragraph_count=data["paragraph_count"],
        )


@dataclass
class BaseDocument:
    metadata: BaseDocumentMetadata
    paragraphs: list[Paragraph]
    summary: BaseSummary | None = None

    @classmethod
    def from_pipeline_result(
        cls,
        paragraphs: list[Paragraph],
        source_file: str,
        source_lang: str,
        total_pages: int,
        summary: BaseSummary | None = None,
    ) -> BaseDocument:
        metadata = BaseDocumentMetadata(source_file, source_lang, total_pages, len(paragraphs))
        return cls(metadata, paragraphs, summary)

    def to_json(self, indent: int = 2) -> str:
        # Keep the in-memory translations intact for the PDF and language-specific writer.
        rows = [paragraph.to_dict() for paragraph in self.paragraphs]
        for row in rows:
            row.pop("translated_text", None)
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "metadata": self.metadata.to_dict(),
            "paragraphs": rows,
        }
        if self.summary is not None:
            data["summary"] = self.summary.to_dict()
        return json.dumps(data, ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> BaseDocument:
        data = json.loads(json_str)
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {data.get('schema_version')}")
        metadata = BaseDocumentMetadata.from_dict(data["metadata"])
        if metadata.paragraph_count != len(data["paragraphs"]):
            raise ValueError("Invalid paragraph_count")
        return cls(
            metadata=metadata,
            paragraphs=[Paragraph.from_dict(row) for row in data["paragraphs"]],
            summary=BaseSummary.from_dict(data["summary"])
            if data.get("summary") is not None
            else None,
        )

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BaseDocument:
        return cls.from_json(path.read_text(encoding="utf-8"))
