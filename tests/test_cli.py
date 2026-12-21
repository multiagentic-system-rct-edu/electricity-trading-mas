from electricity_trading_mas.cli import main
from electricity_trading_mas.config import load_config


def args(tmp_path, *extra):
    sets = [
        f"output.dir={tmp_path}",
        "output.run_id=t",
        "run.days=1",
        "houses.count=4",
        *extra,
    ]
    return [x for s in sets for x in ("--set", s)]


def test_run_writes_outputs(tmp_path, capsys):
    assert main(args(tmp_path)) == 0
    out = tmp_path / "t"
    names = {
        "houses.csv",
        "market.csv",
        "lines.csv",
        "trades.csv",
        "network.csv",
        "config.yaml",
    }
    assert names <= {p.name for p in out.iterdir()}
    assert str(out) in capsys.readouterr().out


def test_saved_config_reloads(tmp_path):
    main(args(tmp_path))
    used = load_config(None, [a for a in args(tmp_path) if a != "--set"])
    assert load_config(tmp_path / "t" / "config.yaml") == used


def test_bad_key_returns_2(tmp_path, capsys):
    assert main(args(tmp_path, "run.sed=1")) == 2
    assert "sed" in capsys.readouterr().err


def test_no_csv(tmp_path):
    assert main(args(tmp_path, "output.write_csv=false")) == 0
    assert not (tmp_path / "t").exists()


def test_training_log_written(tmp_path):
    learn = "strategies=[{name: q_learning, share: 1.0}]"
    assert main(args(tmp_path, "run.train_days=1", learn)) == 0
    assert (tmp_path / "t" / "train" / "houses.csv").exists()
