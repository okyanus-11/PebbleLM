from pebble.cli import main


def test_info_cli_entrypoint_runs(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert "PebbleLM 0.2.0" in output
    assert "Transformer parameters" in output
