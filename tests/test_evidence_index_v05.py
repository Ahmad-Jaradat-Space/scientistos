from pathlib import Path

import numpy as np

from scientistos.modules.evidence_index_v05 import PersistentEvidenceIndex
from scientistos.modules.multimodal_rag import DocumentElement, Modality


def test_persistent_index_fts_and_embedding_invalidation(tmp_path: Path):
    idx = PersistentEvidenceIndex(tmp_path / "e.db")
    e = DocumentElement("S", "E", Modality.TEXT, "p1", "causal effect and uncertainty")
    assert idx.add([e]) == 1
    assert idx.lexical_search("causal")[0][0].element_id == "E"
    idx.put_embedding(e, "m", [1, 2, 3])
    assert np.allclose(idx.get_embedding("E", "m"), [1, 2, 3])
    e2 = DocumentElement("S", "E", Modality.TEXT, "p1", "changed evidence text")
    idx.add([e2])
    assert idx.get_embedding("E", "m") is None
    assert idx.stats()["elements"] == 1
    idx.close()
