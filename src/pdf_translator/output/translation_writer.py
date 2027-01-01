# SPDX-License-Identifier: Apache-2.0
"""Write a language-specific translation beside its source document."""

from pathlib import Path

from pdf_translator.output.translation_document import TranslationDocument


class TranslationWriter:
    def get_output_path(self, output_dir: Path, base_stem: str, target_lang: str) -> Path:
        return output_dir / f"{base_stem}.{target_lang}.json"

    def write(self, document: TranslationDocument, path: Path) -> None:
        document.save(path)
