# SPDX-License-Identifier: Apache-2.0
"""Optional translated summary fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TranslatedSummary:
    title: str | None = None
    abstract: str | None = None
    summary: str | None = None

    def to_dict(self) -> dict[str, str]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranslatedSummary:
        return cls(
            title=data.get("title"), abstract=data.get("abstract"), summary=data.get("summary")
        )
