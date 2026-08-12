from typer.testing import CliRunner

from scientistos.cli import app

runner = CliRunner()


def test_cli_init_and_verify(tmp_path):
    db = tmp_path / "r.db"
    result = runner.invoke(app, ["init", "Q?", "--db", str(db)])
    assert result.exit_code == 0
    result = runner.invoke(app, ["verify-store", "--db", str(db)])
    assert result.exit_code == 0
    assert "PASS" in result.stdout


def test_falsification_plan_cli():
    result = runner.invoke(app, ["falsification-plan"])
    assert result.exit_code == 0
    assert "confounding" in result.stdout
