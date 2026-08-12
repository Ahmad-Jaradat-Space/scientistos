from scientistos.modules.branches import ResearchBranch, choose_branch


def test_branch_scheduler_values_information_gain_per_cost():
    cheap = ResearchBranch("a", "cheap", 0.7, 0.2, 0.8, 0.5)
    expensive = ResearchBranch("b", "expensive", 0.9, 5.0, 0.9, 0.9)
    assert choose_branch([cheap, expensive]).branch_id == "a"
