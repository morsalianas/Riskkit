import json

from riskkit.cli import main


def test_generate_then_var_and_backtest(tmp_path, capsys):
    path = tmp_path / "prices.csv"
    assert main(["generate-data", "--out", str(path), "--days", "600"]) == 0
    capsys.readouterr()

    assert main(["var", str(path), "--json", "--n-sims", "5000"]) == 0
    results = json.loads(capsys.readouterr().out)
    assert [r["method"] for r in results] == ["historical", "parametric", "monte_carlo"]
    assert all(r["cvar"] >= r["var"] for r in results)

    assert main(["backtest", str(path), "--json", "--window", "100"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["observations"] == 499
    assert 0 <= report["kupiec_p_value"] <= 1


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    path = tmp_path / "prices.csv"
    main(["generate-data", "--out", str(path), "--days", "100"])
    capsys.readouterr()
    assert main(["var", str(path), "--weights", "0.9", "0.9", "0.9"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["var", str(tmp_path / "missing.csv")]) == 2
