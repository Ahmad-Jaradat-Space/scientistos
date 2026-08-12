from scientistos.modules.preregistration import Preregistration, write_preregistration


def test_preregistration_is_hash_stable_and_written(tmp_path):
    p = Preregistration("q", ("h",), ("y",), "abc", ("none",), "fixed")
    assert p.digest == p.digest
    out = write_preregistration(tmp_path / "pre.json", p)
    assert p.digest in out.read_text()
