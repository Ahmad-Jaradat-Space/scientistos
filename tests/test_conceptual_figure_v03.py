from scientistos.modules.conceptual_figure import DiagramEdge, DiagramNode, generate_svg_diagram


def test_svg_diagram_is_content_addressed(tmp_path):
    p, h = generate_svg_diagram(
        [DiagramNode("a", "Input", 100, 100), DiagramNode("b", "Output", 300, 100)],
        [DiagramEdge("a", "b", "produces")],
        tmp_path / "d.svg",
    )
    assert p.exists() and len(h) == 64 and "marker-end" in p.read_text()
