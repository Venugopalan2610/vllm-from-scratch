"""The pytest plugin that writes the report of `./vc test`.

It prints one block for each check, when the check ends: the result, the
name, the time, and everything that the check printed. The measurements are
in that text, so a check that passes must show it too.

It also writes the counts to the JSON file that VC_COUNTS_FILE names. The
counts come from the pytest results. They never come from the printed text,
because the code of the learner can print text such as "3 passed".
"""

import json
import os

import pytest

from runner.style import paint

STYLE = {"PASS": ("green",), "FAIL": ("red", "bold"),
         "ERROR": ("red", "bold"), "SKIP": ("yellow", "bold")}


def result_of(reports):
    """One word for the setup, call and teardown reports of one check."""
    for report in reports:
        if report.failed:
            return "FAIL" if report.when == "call" else "ERROR"
    return "SKIP" if any(report.skipped for report in reports) else "PASS"


def skip_reason(report):
    if isinstance(report.longrepr, tuple):       # (file, line, reason)
        return report.longrepr[2].removeprefix("Skipped: ")
    return getattr(report, "wasxfail", "") or str(report.longrepr or "")


def without_load_bars(text):
    """Remove the "Loading weights" progress bars of the model load."""
    return "\n".join(line for line in text.splitlines()
                     if not line.startswith("Loading weights:"))


def indent(text):
    return "\n".join("      " + line if line.strip() else ""
                     for line in text.strip("\n").splitlines())


class CheckReport:
    def __init__(self, terminal):
        self.terminal = terminal
        # failed includes the errors: a check that cannot start did not pass.
        self.counts = {"passed": 0, "failed": 0, "skipped": 0}
        self.reports = {}
        self.not_passed = []             # (result, name)
        self.warnings = {}               # a dict keeps the order, and no repeats

    def write(self, text=""):
        self.terminal.write_line(text)
        self.terminal.flush()

    def write_result(self, result, name, seconds=None):
        duration = "" if seconds is None else paint(f"   {seconds:.1f} s", "dim")
        self.write("  " + paint(f"{result:<5}", *STYLE[result]) + f" {name}{duration}")
        if result != "PASS":
            self.not_passed.append((result, name))

    @pytest.hookimpl(tryfirst=True)
    def pytest_report_teststatus(self, report):
        """Keep the pytest counts, but print no progress dots."""
        if report.when == "call" or not report.passed:
            return report.outcome, "", ""
        return "", "", ""

    def pytest_collectreport(self, report):
        """A test file that pytest cannot import, or that skips as a whole."""
        if report.failed:
            self.counts["failed"] += 1
            self.write_result("ERROR", f"pytest could not load {report.nodeid}")
            self.write(indent(report.longreprtext) + "\n")
        elif report.skipped:
            self.counts["skipped"] += 1
            self.write_result("SKIP", report.nodeid)
            self.write(indent("did not run: " + skip_reason(report)) + "\n")

    def pytest_runtest_logreport(self, report):
        self.reports.setdefault(report.nodeid, []).append(report)
        if report.when == "teardown":
            self.write_check(self.reports.pop(report.nodeid))

    def write_check(self, reports):
        result = result_of(reports)
        if result == "PASS":
            self.counts["passed"] += 1
        elif result == "SKIP":
            self.counts["skipped"] += 1
        else:
            self.counts["failed"] += 1

        name = reports[0].nodeid.split("::", 1)[-1].removeprefix("test_")
        self.write_result(result, name.replace("_", " "),
                          sum(report.duration for report in reports))
        # The teardown report has the text of all three phases. In a check
        # that passes, stderr has only the progress bars of the model load.
        for title, text in reports[-1].sections:
            if "stdout" in title:
                self.write(indent(text))
            elif result in ("FAIL", "ERROR") and without_load_bars(text).strip():
                self.write(indent(f"{title}:\n{without_load_bars(text)}"))
        for report in reports:
            if report.failed:
                self.write(indent(report.longreprtext))
            elif report.skipped:
                self.write(indent("did not run: " + skip_reason(report)))
        self.write()

    def pytest_warning_recorded(self, warning_message):
        text = f"{warning_message.category.__name__}: {warning_message.message}"
        self.warnings[text] = True

    def pytest_sessionfinish(self):
        if self.warnings:
            self.write("  " + paint("WARNINGS", "yellow", "bold"))
            for text in self.warnings:
                self.write(indent(text))
            self.write()
        if self.not_passed:
            self.write("  " + paint("DID NOT PASS", "bold"))
            for result, name in self.not_passed:
                self.write("  " + paint(f"{result:<5}", *STYLE[result]) + f" {name}")
        path = os.environ.get("VC_COUNTS_FILE")
        if path:
            with open(path, "w") as counts_file:
                json.dump(self.counts, counts_file)


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    terminal = config.pluginmanager.get_plugin("terminalreporter")
    config.pluginmanager.register(CheckReport(terminal), "vc-check-report")
