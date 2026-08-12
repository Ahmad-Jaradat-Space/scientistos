from scientistos.modules.literature import Work
from scientistos.modules.literature_quality_v06 import *


def test_version_cluster_and_conservative_retraction():
    a = Work("1", "A Great Study", 2024, doi="10.1/x", retracted=False, provider="a")
    b = Work("2", "A Great Study", 2024, doi="10.1/x", retracted=True, provider="b")
    c = cluster_versions([a, b])
    assert len(c) == 1
    m = merge_work_metadata(c[0])
    assert m.retracted is True and len(m.metadata["version_provider_ids"]) == 2
