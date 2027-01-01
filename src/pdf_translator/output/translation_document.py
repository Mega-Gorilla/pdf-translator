# SPDX-License-Identifier: Apache-2.0
"""Language-specific text, keyed by paragraph ID in the base document."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pdf_translator.output.translated_summary import TranslatedSummary

SCHEMA_VERSION = "2.0.0"


@dataclass
class TranslationDocument:
    target_lang: str
    base_file: str
    translated_at: str
    translator_backend: str
    paragraphs: dict[str, str]
    summary: TranslatedSummary | None = None

    @property
    def translated_count(self) -> int:
        return len(self.paragraphs)

    @classmethod
    def from_pipeline_result(
        cls,
        paragraphs: dict[str, str],
        target_lang: str,
        base_file: str,
        translator_backend: str,
        summary: TranslatedSummary | None = None,
    ) -> TranslationDocument:
        return cls(
            target_lang=target_lang,
            base_file=base_file,
            translated_at=datetime.now(timezone.utc).isoformat(),
            translator_backend=translator_backend,
            paragraphs=paragraphs,
            summary=summary,
        )

    def to_json(self, indent: int = 2) -> str:
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "target_lang": self.target_lang,
            "base_file": self.base_file,
            "translated_at": self.translated_at,
            "translator_backend": self.translator_backend,
            "translated_count": self.translated_count,
            "paragraphs": self.paragraphs,
        }
        if self.summary is not None:
            data["summary"] = self.summary.to_dict()
        return json.dumps(data, ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> TranslationDocument:
        data = json.loads(json_str)
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {data.get('schema_version')}")
        paragraphs = data["paragraphs"]
        if not isinstance(paragraphs, dict) or data["translated_count"] != len(paragraphs):
            raise ValueError("Invalid translation paragraph map or translated_count")
        return cls(
            target_lang=data["target_lang"],
            base_file=data["base_file"],
            translated_at=data["translated_at"],
            translator_backend=data["translator_backend"],
            paragraphs=paragraphs,
            summary=TranslatedSummary.from_dict(data["summary"])
            if data.get("summary") is not None
            else None,
        )

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TranslationDocument:
        return cls.from_json(path.read_text(encoding="utf-8"))
