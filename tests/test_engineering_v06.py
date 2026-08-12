from scientistos.evals.engineering_v06 import engineering_status


def test_all_known_engineering_gates_ready():
    cells = engineering_status()
    assert len(cells) == 9
    assert all(c.ready for c in cells), [(c.capability, c.blockers) for c in cells if not c.ready]
