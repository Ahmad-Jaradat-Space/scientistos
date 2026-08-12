from scientistos.modules.discovery_v05 import (
    DiscoveryWorld,
    OutcomeModel,
    discovery_stop,
    expected_information_gain,
    rank_experiments,
)


def test_eig_prefers_discriminating_experiment():
    w=DiscoveryWorld.from_hypotheses([('H1','one',.5),('H2','two',.5)])
    good=OutcomeModel('good',('yes','no'),{'H1':{'yes':.9,'no':.1},'H2':{'yes':.1,'no':.9}},cost=1)
    bad=OutcomeModel('bad',('yes','no'),{'H1':{'yes':.5,'no':.5},'H2':{'yes':.5,'no':.5}},cost=1)
    assert expected_information_gain(w,good).expected_information_gain > expected_information_gain(w,bad).expected_information_gain
    assert rank_experiments(w,[bad,good])[0].experiment_id=='good'


def test_posterior_updates_and_negative_results_retained():
    w=DiscoveryWorld.from_hypotheses([('H1','one',.5),('H2','two',.5)])
    e=OutcomeModel('e',('yes','no'),{'H1':{'yes':.9,'no':.1},'H2':{'yes':.1,'no':.9}},cost=2)
    w.posterior_update(e,'yes',['R1'],negative_result=True)
    assert w.beliefs['H1'].probability>.8
    assert w.observations[-1].negative_result
    assert w.budget_spent==2


def test_stop_on_budget_or_concentration():
    w=DiscoveryWorld.from_hypotheses([('H1','one',.99),('H2','two',.01)])
    assert discovery_stop(w,budget=0).stop
    e=OutcomeModel('e',('yes','no'),{'H1':{'yes':.999,'no':.001},'H2':{'yes':.001,'no':.999}},cost=.1)
    w.posterior_update(e,'yes')
    assert discovery_stop(w,budget=10,entropy_threshold=.1).stop
