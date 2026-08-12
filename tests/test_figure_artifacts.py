from scientistos.modules.figure_artifacts import audit_svg_security, manifest_figure_artifact


def test_figure_manifest_and_svg_security(tmp_path):
    svg = tmp_path / "f.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>Result</text></svg>')
    data = tmp_path / "d.csv"
    data.write_text("x\n1\n")
    m = manifest_figure_artifact("fig1", svg, data_files=[data])
    assert m.editable
    assert len(m.artifact_sha256) == 64
    assert audit_svg_security(svg).passed


def test_svg_active_content_is_blocked(tmp_path):
    svg = tmp_path / "bad.svg"
    svg.write_text("<svg><script>alert(1)</script></svg>")
    assert not audit_svg_security(svg).passed
