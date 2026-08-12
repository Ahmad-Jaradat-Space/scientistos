from scientistos.modules.datasets import manifest_dataset


def test_csv_dataset_manifest(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n3,4\n")
    m = manifest_dataset(p)
    assert m.row_count == 2
    assert m.columns == ("a", "b")
    assert len(m.sha256) == 64
