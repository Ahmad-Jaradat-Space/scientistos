import pytest

from scientistos.modules.document_quality_v06 import *


def test_quality_and_gate():
    q = audit_extracted_text("abc", page_count=10)
    assert q.likely_scanned
    assert status_gate(PublicationStatus.RETRACTED)[0] is False


class P:
    def __init__(self, s):
        self.s = s

    async def lookup(self, doi, title):
        return [PublicationNotice("x", self.s)]


@pytest.mark.asyncio
async def test_resolution_conservative():
    r = await resolve_publication_status(
        [P(PublicationStatus.ACTIVE), P(PublicationStatus.RETRACTED)], doi="x", title=None
    )
    assert r.status == PublicationStatus.RETRACTED and r.conflicting
