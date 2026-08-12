import pytest

from scientistos.modules.fulltext_acquire_v05 import _validate_public_https


def test_fulltext_url_policy_blocks_private_and_non_https():
    for url in [
        "http://example.org/a.pdf",
        "https://127.0.0.1/a.pdf",
        "https://10.0.0.4/a.pdf",
        "https://localhost/a.pdf",
    ]:
        with pytest.raises(ValueError):
            _validate_public_https(url)
    _validate_public_https("https://example.org/a.pdf")
