from pathlib import Path

import pytest

from scientistos.modules.evidence_index_v05 import PersistentEvidenceIndex
from scientistos.modules.fulltext_acquire_v05 import AcquiredFullText
from scientistos.modules.literature import Work, canonical_work_key
from scientistos.modules.literature_pipeline_v05 import LiteratureEvidencePipeline


class FakeResolver:
    async def resolve(self, work):
        return "https://example.org/paper.html"


class FakeAcquirer:
    async def acquire(self, work, resolver, *, output_dir):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "paper.html"
        p.write_text(
            "<html><body><h1>Study</h1><p>Effect was 2.3 units.</p><script>bad()</script></body></html>"
        )
        return AcquiredFullText(
            canonical_work_key(work),
            "https://example.org/paper.html",
            p,
            "text/html",
            "abc",
            p.stat().st_size,
        )


class FakeEmbedder:
    async def embed(self, texts):
        return [[float(i + 1), 0.5] for i, _ in enumerate(texts)]


@pytest.mark.asyncio
async def test_literature_to_evidence_index_pipeline(tmp_path):
    idx = PersistentEvidenceIndex(tmp_path / "evidence.sqlite")
    pipeline = LiteratureEvidencePipeline(
        resolver=FakeResolver(),
        index=idx,
        acquirer=FakeAcquirer(),
        embedding_provider=FakeEmbedder(),
        embedding_model_key="fake",
    )
    work = Work("w1", "A useful study", doi="10.1/x")
    report = await pipeline.ingest_works([work], output_dir=tmp_path / "corpus")
    assert report.acquired_works == 1
    assert report.indexed_elements >= 1
    assert report.embedded_elements == report.indexed_elements
    texts = " ".join(e.text for e in idx.all_elements())
    assert "2.3 units" in texts
    assert "bad()" not in texts
    hit = idx.lexical_search("Effect units")
    assert hit and hit[0][0].source_id == "doi:10.1/x"
    idx.close()
