from scientistos.evals.blind_adjudication_v05 import (
    JudgeVote,
    adjudicate_blind_votes,
    prepare_blind_pairs,
)


def test_blind_pairs_and_unblinding(tmp_path):
    s = {}
    b = {}
    for i in range(3):
        sp = tmp_path / f"s{i}.txt"
        bp = tmp_path / f"b{i}.txt"
        sp.write_text(f"S{i}")
        bp.write_text(f"B{i}")
        s[str(i)] = sp
        b[str(i)] = bp
    pairs, keys = prepare_blind_pairs(s, b, output_dir=tmp_path / "blind", seed=4)
    # Judges always choose the ScientistOS label, without that label being present in public packets.
    votes = []
    for key in keys:
        votes += [
            JudgeVote(key.packet_id, "j1", key.scientistos_label, 0.9),
            JudgeVote(key.packet_id, "j2", key.scientistos_label, 0.8),
        ]
    result = adjudicate_blind_votes(pairs, keys, votes)
    assert result.scientistos_scores == (1.0, 1.0, 1.0)
    assert result.baseline_scores == (0.0, 0.0, 0.0)
    assert result.agreement == 1.0
    public = (tmp_path / "blind" / "blind_packets" / "manifest.json").read_text()
    assert "scientistos" not in public.casefold()
