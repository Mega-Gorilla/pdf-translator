# SPDX-License-Identifier: Apache-2.0
"""Source-language summary and optional thumbnail."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field, fields
from typing import Any


@dataclass
class BaseSummary:
    title: str | None = None
    abstract: str | None = None
    organization: str | None = None
    summary: str | None = None
    thumbnail_path: str | None = None
    thumbnail_width: int = 0
    thumbnail_height: int = 0
    page_count: int = 0
    title_source: str = "layout"
    abstract_source: str = "layout"
    _thumbnail_bytes: bytes | None = field(default=None, repr=False)

    def has_content(self) -> bool:
        return any(
            (
                self.title,
                self.abstract,
                self.organization,
                self.summary,
                self.thumbnail_path,
                self._thumbnail_bytes,
            )
        )

    def to_dict(self, include_thumbnail_base64: bool = False) -> dict[str, Any]:
        data = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "_thumbnail_bytes" and getattr(self, f.name) is not None
        }
        if include_thumbnail_base64 and self._thumbnail_bytes is not None:
            data["thumbnail_base64"] = base64.b64encode(self._thumbnail_bytes).decode("ascii")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseSummary:
        values = {
            f.name: data[f.name]
            for f in fields(cls)
            if f.name != "_thumbnail_bytes" and f.name in data
        }
        if data.get("thumbnail_base64") is not None:
            values["_thumbnail_bytes"] = base64.b64decode(data["thumbnail_base64"], validate=True)
        return cls(**values)
