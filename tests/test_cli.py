from pebble import __version__
from pebble.cli import main


def test_info_cli_entrypoint_runs(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert f"PebbleLM {__version__}" in output
    assert "Transformer parameters" in output
