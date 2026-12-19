import sys

import pytest

from src.utils.shell import run_live


def test_run_live_streams_output(capsys):
    run_live([sys.executable, "-c", "print('hello'); print('world')"])
    assert "hello\nworld" in capsys.readouterr().out


def test_run_live_failure_shows_the_real_error(capsys):
    code = "import sys; print('step 1 ok'); sys.exit('CUDA out of memory (fake)')"
    with pytest.raises(RuntimeError, match="exit code 1"):
        run_live([sys.executable, "-c", code])
    err = capsys.readouterr().err
    assert "CUDA out of memory (fake)" in err and "step 1 ok" in err
