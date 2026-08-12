from pathlib import Path

from scientistos.modules.figures_v04 import generate_calibration_plot, generate_forest_plot


def test_quant_figures(tmp_path: Path):
    p, h = generate_forest_plot(
        [0.1, 0.2], [0, 0.1], [0.2, 0.3], ["a", "b"], tmp_path / "forest.png"
    )
    assert p.exists() and len(h) == 64
    p, h, b = generate_calibration_plot(
        [0.1, 0.2, 0.8, 0.9, 0.15, 0.25, 0.75, 0.85, 0.05, 0.95],
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
        tmp_path / "cal.png",
        bins=5,
    )
    assert p.exists() and b < 0.1
