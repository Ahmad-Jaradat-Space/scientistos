from scientistos.modules.figure_quality_v06 import *


def test_svg_and_quant(tmp_path):
    p = tmp_path / "x.svg"
    p.write_text('<svg viewBox="0 0 10 10"><text>ok</text></svg>')
    assert audit_svg_editability(p)[0]
    assert quantitative_fidelity_check({"a": [1, 2]}, {"a": [1, 2]})[0]
    assert not quantitative_fidelity_check({"a": [1, 3]}, {"a": [1, 2]})[0]
    assert journal_figure_requirements("nature_single")["width_mm"] == 89
