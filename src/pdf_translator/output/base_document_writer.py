# SPDX-License-Identifier: Apache-2.0
"""Write a shared source document beside the translated PDF."""

from pathlib import Path

from pdf_translator.output.base_document import BaseDocument


class BaseDocumentWriter:
    def get_output_path(self, output_dir: Path, base_stem: str) -> Path:
        return output_dir / f"{base_stem}.json"

    def write(self, document: BaseDocument, path: Path) -> None:
        document.save(path)
