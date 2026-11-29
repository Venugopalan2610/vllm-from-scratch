"""Checks on the report of `./vc test`. It must hide nothing.

Each check here writes a small test file, runs it with run_checks, and reads
the report. The small test files use no model and no GPU.
"""

import re

import pytest

from runner import cli

CONFTEST = """
def pytest_addoption(parser):
    parser.addoption("--backend")
"""


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(source) -> (return code, CheckCounts, the report with no colors)."""
    def run_source(source):
        (tmp_path / "conftest.py").write_text(CONFTEST)
        (tmp_path / "test_stage.py").write_text(source)
        monkeypatch.setattr(cli, "test_dir", lambda stage: tmp_path)
        streamed = []
        return_code, counts, output = cli.run_checks(
            {"id": "probe"}, {"backend": "torch"}, streamed.append)
        assert streamed == output.split("\n")[:-1]
        return return_code, counts, re.sub(r"\033\[\d+m", "", output)

    return run_source


def test_a_check_that_passes_shows_its_name_and_its_measurement(run):
    return_code, counts, report = run(
        "def test_the_decode_speed():\n    print('decode: 10.27 ms')\n")
    assert return_code == 0
    assert counts == cli.CheckCounts(passed=1)
    assert "PASS  the decode speed" in report
    assert "decode: 10.27 ms" in report
    assert counts.summary()[0] == "ALL 1 CHECKS PASSED"


def test_a_skipped_check_never_looks_like_a_pass(run):
    return_code, counts, report = run(
        "import pytest\n"
        "def test_a():\n    pytest.skip('no nvcc')\n")
    assert return_code == 0
    assert counts == cli.CheckCounts(skipped=1)
    assert "SKIP  a" in report and "did not run: no nvcc" in report
    assert "ALL" not in counts.summary()[0]
    assert "1 SKIPPED" in counts.summary()[0]


def test_the_summary_shows_a_skip_next_to_a_pass():
    text, _ = cli.CheckCounts(passed=5, skipped=1).summary()
    assert "5 passed" in text and "1 SKIPPED" in text and "ALL" not in text


def test_the_report_shows_a_setup_error_and_a_failure(run):
    _, counts, report = run(
        "import pytest\n"
        "@pytest.fixture\n"
        "def broken():\n    raise RuntimeError('the setup error')\n"
        "def test_a(broken):\n    pass\n"
        "def test_b():\n    assert 1 == 2, 'the failure'\n")
    assert counts == cli.CheckCounts(failed=2)
    assert "ERROR a" in report and "the setup error" in report
    assert "FAIL  b" in report and "the failure" in report


def test_a_teardown_error_is_not_a_pass(run):
    _, counts, report = run(
        "import pytest\n"
        "@pytest.fixture\n"
        "def broken():\n    yield\n    raise RuntimeError('the teardown error')\n"
        "def test_a(broken):\n    pass\n")
    assert counts == cli.CheckCounts(failed=1)
    assert "ERROR a" in report and "the teardown error" in report


def test_the_report_does_not_cut_long_failures(run):
    _, counts, report = run(
        "import pytest\n"
        "@pytest.mark.parametrize('number', range(6))\n"
        "def test_a(number):\n"
        "    print('x' * 1500)\n"
        "    assert False, f'failure number {number}'\n")
    assert counts == cli.CheckCounts(failed=6)
    for number in range(6):
        assert f"AssertionError: failure number {number}" in report


def test_printed_text_cannot_change_the_counts(run):
    _, counts, _ = run(
        "def test_a():\n    print('99 passed, 7 failed')\n    assert False\n")
    assert counts == cli.CheckCounts(failed=1)


def test_the_report_shows_a_file_that_does_not_import(run):
    return_code, counts, report = run("import a_module_that_does_not_exist\n")
    assert return_code != 0
    assert counts == cli.CheckCounts(failed=1)
    assert "No module named 'a_module_that_does_not_exist'" in report


def test_the_report_shows_the_warnings(run):
    _, counts, report = run(
        "import warnings\n"
        "def test_a():\n    warnings.warn('a slow path')\n")
    assert counts == cli.CheckCounts(passed=1)
    assert "UserWarning: a slow path" in report


def test_a_run_that_stops_early_is_not_a_pass(run, capsys):
    return_code, counts, _ = run("import os\ndef test_a():\n    os._exit(3)\n")
    assert return_code == 3
    assert counts == cli.CheckCounts()
    cli.print_summary(return_code, counts)
    printed = capsys.readouterr().out
    assert "NO CHECKS RAN" in printed and "exit code 3" in printed


# ---------------------------------------------------------------- the gate

@pytest.mark.parametrize("return_code, counts, accepted", [
    (0, cli.CheckCounts(passed=5), True),
    (0, cli.CheckCounts(passed=5, skipped=1), True),
    (0, cli.CheckCounts(skipped=6), False),
    (1, cli.CheckCounts(passed=5, failed=1), False),
    (3, cli.CheckCounts(), False),
])
def test_a_submission_needs_a_check_that_passed(return_code, counts, accepted):
    assert cli.can_submit(return_code, counts) is accepted


@pytest.fixture
def submission(run, monkeypatch):
    """submit(source) -> (return code, completed stages, committed stages).
    It makes no git commit, and it does not write .progress.json."""
    stage = {"id": "01-probe", "name": "Probe", "file": "app/probe.py"}
    progress = {"backend": "torch", "completed": []}
    committed = []
    monkeypatch.setattr(cli, "current_stage",
                        lambda ladder, progress: None if progress["completed"] else stage)
    monkeypatch.setattr(cli, "save_progress", lambda progress: None)
    monkeypatch.setattr(cli, "commit_stage",
                        lambda stage, progress: committed.append(stage["id"]))
    monkeypatch.setattr(cli.momentum, "record_run", lambda *arguments: None)

    class Accepted(Exception):
        """The gate is open. The rest of cmd_submit is not part of this check."""

    def stop(ladder, progress):
        raise Accepted

    monkeypatch.setattr(cli, "progress_counts", stop)

    def submit(source):
        run(source)                   # writes the file, and sets cli.test_dir
        try:
            return_code = cli.cmd_submit([stage], progress)
        except Accepted:
            return_code = 0
        return return_code, progress["completed"], committed

    return submit


def test_submit_refuses_a_stage_when_every_check_skips(submission, capsys):
    result = submission("import pytest\ndef test_a():\n    pytest.skip('no nvcc')\n")
    assert result == (1, [], [])
    printed = capsys.readouterr().out
    assert "NOT SUBMITTED" in printed and "no nvcc" in printed


def test_submit_accepts_a_stage_when_only_some_checks_skip(submission):
    result = submission("import pytest\n"
                        "def test_a():\n    pass\n"
                        "def test_b():\n    pytest.skip('no counters')\n")
    assert result == (0, ["01-probe"], ["01-probe"])


def test_vc_test_does_not_offer_submit_when_every_check_skips(
        submission, monkeypatch, capsys):
    submission("import pytest\ndef test_a():\n    pytest.skip('no nvcc')\n")
    capsys.readouterr()
    stage = {"id": "01-probe", "name": "Probe", "file": "app/probe.py"}
    monkeypatch.setattr(cli, "resolve_or_report", lambda *arguments: stage)
    cli.cmd_test([stage], {"backend": "torch", "completed": []})
    printed = capsys.readouterr().out
    assert "refuses this stage" in printed and "to bank it" not in printed
