from secdocs_rag.chunking import chunk_document, pack_blocks, split_blocks, split_sections
from secdocs_rag.corpus import clean_markdown


def test_sections_follow_heading_path(documents):
    sections = split_sections(documents[0])
    paths = [path for path, _ in sections]
    assert paths == [
        "Introduction",
        "Password Hashing Algorithms > bcrypt",
    ]


def test_heading_inside_code_block_is_not_a_sections(documents):
    sections = dict(split_sections(documents[0]))
    bcrypt_body = sections["Password Hashing Algorithms > bcrypt"]
    assert "# Not a Heading" in bcrypt_body
    assert "Not A Heading" not in sections


def test_code_block_with_blank_lines_stays_one_block():
    text = "Intro paragraph.\n\n```\nline one\n\nline two\n```\n\nAfter."
    blocks = split_blocks(text)
    assert blocks == ["Intro paragraph.", "```\nline one\n\nline two\n```", "After."]


def test_pack_blocks_respects_max_words_and_overlap():
    blocks = ["one two three", "four five", "six seven eight", "nine"]
    chunks = pack_blocks(blocks, max_words=5, overlap_words=2)
    assert all(len(c.split()) <= 5 for c in chunks)
    # "four five" (2 words) fits in the overlap budget, so it starts the second chunk.
    assert chunks[0] == "one two three\n\nfour five"
    assert chunks[1].startswith("four five")


def test_long_block_is_split_by_words():
    long_block = " ".join(f"w{i}" for i in range(25))
    chunks = pack_blocks([long_block], max_words=10, overlap_words=0)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_chunk_ids_unique_and_header(documents):
    chunks = chunk_document(documents[0], max_words=300, overlap_words=50)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert chunks[1].header == "Password Storage Cheat Sheet > Password Hashing Algorithms > bcrypt"
    assert chunks[1].search_text.startswith(chunks[1].header)


def test_clean_markdown_keeps_link_text_and_drops_images():
    text = "See [Argon2id](#argon2id) ![diagram](img.png) <!-- note -->done"
    assert clean_markdown(text) == "See Argon2id  done"