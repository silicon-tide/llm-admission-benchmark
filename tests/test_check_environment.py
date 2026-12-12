import json
import runpy
from pathlib import Path


def test_environment_check_prints_json_report(capsys):
    script = Path(__file__).parents[1] / "scripts" / "check_environment.py"
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    report = json.loads(output.split("\n\nGPU serving setup", maxsplit=1)[0])
    assert "platform" in report
    assert "packages" in report
