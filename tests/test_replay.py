from datetime import UTC, datetime
from zipfile import ZIP_DEFLATED, ZipFile

from scientistos.models import RunManifest
from scientistos.modules.replay import build_replay_package, verify_replay_package


def _run() -> RunManifest:
    now = datetime.now(UTC)
    return RunManifest(
        experiment_id="exp1",
        command=["python", "analysis.py"],
        code_digest="c" * 64,
        input_digests={},
        environment_digest="e" * 64,
        started_at=now,
        completed_at=now,
        exit_code=0,
        stdout_digest="s" * 64,
        stderr_digest="t" * 64,
        output_digests={},
        sandbox="test",
    )


def test_replay_package_roundtrip_and_tamper_detection(tmp_path):
    (tmp_path / "analysis.py").write_text("print(1)\n")
    package = tmp_path / "replay.zip"
    build_replay_package(
        _run(), workspace=tmp_path, include_paths=["analysis.py"], output_zip=package
    )
    assert verify_replay_package(package) == (True, ())

    with ZipFile(package, "r") as src:
        files = {name: src.read(name) for name in src.namelist()}
    files["artifacts/analysis.py"] = b"print(999)\n"
    with ZipFile(package, "w", compression=ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(name, data)
    ok, issues = verify_replay_package(package)
    assert ok is False
    assert any("artifact digest mismatch" in issue for issue in issues)


def test_replay_package_rejects_escape_path(tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret")
    try:
        build_replay_package(
            _run(),
            workspace=tmp_path,
            include_paths=["../outside.txt"],
            output_zip=tmp_path / "x.zip",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("escape path should be rejected")
