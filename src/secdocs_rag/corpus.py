"""Download and load the OWASP Cheat Sheet Series (the document we answer questions from).

the corpus is pinned to one commit so results are reproducible: the documents change
over time, and evaluation numbers only mean something if everyone uses the same text.
"""

from __future__ import annotations

import io
import re
import httpx
import zipfile
from dataclasses import dataclass
from pathlib import Path

CORPUS_COMMIT = "ca7f2af5e2f963ac97abc9d3f41b140c2f3f2f07"
ARCHIVE_URL = f"https://github.com/OWASP/CheatSheetSeries/archive/{CORPUS_COMMIT}.zip"
SITE_URL = "https://cheatsheetseries.owsap.org/cheatsheets/{doc_id}.html"

@dataclass(frozen=True)
class Document:
    doc_id: str # file name without ".md", e.g. "Password_Storage_Cheat_Sheet"
    title: str # first "# " heading, e.g. "Password Storage Cheat Sheet"
    text: str # cleaned Markdown
    url: str # public web page for citing the source

def download_corpus(dest: Path, url: str = ARCHIVE_URL) -> Path:
    """Download the pinned archive and extract only ``cheatsheets/*.md`` into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)

    response = httpx.get(url, timeout=120, follow_redirects=True)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))

    count = 0
    for name in archive.namelist():
        # Paths look like "CheatSheetSeries-<commit>/cheatsheets/Foo_Cheat_Sheet.md".
        parts = name.split("/")
        if len(parts) == 3 and parts[1] == "cheatsheets" and parts[2].endswith(".md"):
            (dest / parts[2]).write_bytes(archive.read(name))
            count += 1

    if count == 0:
        raise RuntimeError(f"No cheat sheets found in archive from {url}")

    return dest

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")

def clean_markdown(text: str) -> str:
    """Remove noise that adds tokens but no meaning: HTML comments, images, link URLs.

    Links keep their visible text: "[Example](#example)" becomes "Example".
    """
    text = _HTML_COMMENT.sub("", text)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)

    return text

def load_documents(corpus_dir: Path) -> list[Document]:
    """Load every ``*.md`` file in ``corpus_dir`` as a class `Document`, sorted by id. """
    paths = sorted(corpus_dir.glob("*.md"))

    if not paths:
        raise FileNotFoundError(
            f"No markdown files in {corpus_dir}. Run `secdocs download` first.")

    documents = []
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        title = next(
            (line[2:].strip() for line in raw.splitlines() if line.startswith("# ")),
            path.stem.replace("_", " "),
        )

        documents.append(
            Document(
                doc_id=path.stem,
                title=title,
                text=clean_markdown(raw),
                url=SITE_URL.format(doc_id=path.stem),
            )
        )

    return documents