from scientistos.modules.corpus import LocalCorpus, chunk_text


def test_chunk_and_search(tmp_path):
    chunks = chunk_text(
        "First paragraph about VLBI delay.\n\nSecond paragraph about source structure and group delay.",
        source_id="paper1",
        target_chars=400,
    )
    assert chunks
    corpus = LocalCorpus(tmp_path / "corpus.db")
    assert corpus.add_chunks(chunks) == len(chunks)
    hits = corpus.search("source structure", limit=5)
    assert hits
    assert hits[0].chunk.source_id == "paper1"
    assert "source structure" in hits[0].chunk.text.lower()
