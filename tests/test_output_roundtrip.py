# SPDX-License-Identifier: Apache-2.0
"""Check the documented v2 source/translation pair through the public API."""

import json
from pathlib import Path

import pytest

from pdf_translator.output import (
    BaseDocument,
    BaseDocumentWriter,
    TranslationDocument,
    TranslationWriter,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "summary_output"


def test_sample_pair_round_trip(tmp_path: Path) -> None:
    source = EXAMPLES / "sample_llama.json"
    target = EXAMPLES / "sample_llama.ja.json"
    base = BaseDocument.load(source)
    translation = TranslationDocument.load(target)
    base.paragraphs[0].translated_text = "変更を保持"

    original = BaseDocumentWriter()
    translated = TranslationWriter()
    original.write(base, original.get_output_path(tmp_path, source.stem))
    translated.write(translation, translated.get_output_path(tmp_path, source.stem, "ja"))

    assert base.paragraphs[0].translated_text == "変更を保持"
    assert translation.base_file == source.name
    for sample in (source, target):
        assert json.loads((tmp_path / sample.name).read_text(encoding="utf-8")) == json.loads(
            sample.read_text(encoding="utf-8")
        )


def test_translation_rejects_inconsistent_count() -> None:
    data = json.loads((EXAMPLES / "sample_llama.ja.json").read_text(encoding="utf-8"))
    data["translated_count"] += 1
    with pytest.raises(ValueError, match="translated_count"):
        TranslationDocument.from_json(json.dumps(data))
