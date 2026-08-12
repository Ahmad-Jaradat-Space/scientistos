from scientistos.modules.figure_generation import FigureSpec, audit_figure_spec, generate_xy_figure


def test_data_backed_figure(tmp_path):
    spec = FigureSpec(
        "f1",
        "Show measured trend",
        "errorbar",
        "x",
        "y",
        "1 sigma",
        ("c1",),
        accessibility_text="Points increase with x",
    )
    out = generate_xy_figure(spec, [1, 2, 3], [2, 4, 6], tmp_path / "f.png", yerr=[0.1, 0.1, 0.2])
    assert out.path.exists() and len(out.sha256) == 64
    assert audit_figure_spec(spec) == ()
