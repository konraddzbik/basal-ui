import json
from pathlib import Path

import pytest

from scripts import release_gate as gate

COMMIT = "a" * 40
TREE = "b" * 40


def _report(profile="cpu", outcome="PASS", proof=True):
    proof_data = {
        "profile": profile,
        "mode": {"cpu": "eager", "mlx": "mlx", "cuda": "eager"}[profile],
        "device": profile,
        "model": "cached/model",
        "revision": "c" * 40,
        "decisions": 1,
        "child_processes_after_shutdown": [],
    }
    return {
        "schema": 1,
        "repo": "owner/repo",
        "commit": COMMIT,
        "tree": TREE,
        "engine": gate.engine.PINNED_RELEASE,
        "profile": profile,
        "python": "3.13",
        "platform": "Darwin test-host",
        "suites": {
            "unit": {
                "cases": {"tests/test_sample.py::test_one": {"outcome": "PASS"}},
                "counts": {"pass": 1, "skip": 0, "fail": 0},
            },
            "e2e": {
                "cases": {
                    gate.NATIVE: {"outcome": outcome},
                    gate.ATTACHED: {"outcome": "PASS"},
                    gate.FINETUNE: {"outcome": "PASS"},
                    "tests/e2e/test_sample.py::test_browser": {"outcome": "PASS"},
                },
                "counts": {
                    "pass": 4 if outcome == "PASS" else 3,
                    "skip": 0,
                    "fail": 1 if outcome == "FAIL" else 0,
                },
            },
        },
        "waivers": {},
        "native_proof": proof_data if proof else None,
        "commands": [{"returncode": 0} for _ in range(5)],
        "package": {"status": "passed"},
        "result": "PASS",
    }


def _raises(report, **kwargs):
    with pytest.raises(ValueError):
        gate.validate_report(report, **kwargs)


def test_report_validator_accepts_complete_profile_evidence():
    assert gate.validate_report(_report())["profile"] == "cpu"


def test_compact_receipt_keeps_unit_counts_and_binds_detailed_cases_by_digest():
    receipt = gate._receipt_payload(_report())

    assert receipt["suites"]["unit"]["counts"] == {"pass": 1, "skip": 0, "fail": 0}
    assert "cases" not in receipt["suites"]["unit"]
    assert len(receipt["suites"]["unit"]["sha256"]) == 64
    assert gate.validate_report(receipt)
    receipt["suites"]["unit"]["sha256"] = "bad"
    _raises(receipt)
    receipt = gate._receipt_payload(_report())
    receipt["suites"]["unit"]["counts"]["fail"] = 1
    _raises(receipt)


def test_report_validator_rejects_foreign_commit_and_profile():
    report = _report()
    report["commit"] = "d" * 40
    _raises(report, commit=COMMIT)
    report = _report("mlx")
    report["native_proof"]["profile"] = "cpu"
    _raises(report)


def test_report_validator_preserves_skips_for_cross_profile_accounting():
    _raises(_report(proof=False))
    report = _report()
    report["suites"]["e2e"]["cases"]["tests/e2e/test_sample.py::test_browser"] = {
        "outcome": "SKIP",
        "reason": "hardware missing",
    }
    report["suites"]["e2e"]["counts"] = {"pass": 3, "skip": 1, "fail": 0}
    assert gate.validate_report(report)


def test_report_validator_requires_all_lifecycle_cases():
    report = _report()
    del report["suites"]["e2e"]["cases"][gate.ATTACHED]
    report["suites"]["e2e"]["counts"] = {"pass": 3, "skip": 0, "fail": 0}
    _raises(report)


def test_failed_incomplete_suites_keep_error_details_in_compact_receipt():
    report = _report()
    for suite in ("unit", "e2e"):
        report["suites"][suite] = {
            "error": "collection/JUnit evidence incomplete",
            "cases": {},
            "counts": {"pass": 0, "skip": 0, "fail": 0},
        }
    _raises(report)
    report.update(result="FAIL", failure="pytest collection did not complete", native_proof=None, package=None)

    receipt = gate._receipt_payload(report)

    assert receipt["suites"]["unit"]["error"] == "collection/JUnit evidence incomplete"
    assert receipt["suites"]["e2e"]["error"] == "collection/JUnit evidence incomplete"
    assert gate.validate_report(report)
    assert gate.validate_report(receipt)


def test_malformed_package_report_still_writes_failed_run_report(tmp_path, monkeypatch):
    output = tmp_path / "gate"

    def run_command(args, env, _log):
        if "--report" in args:
            Path(args[args.index("--report") + 1]).write_text("{")
        elif "pytest" in args:
            proof = {
                "profile": "cpu",
                "mode": "eager",
                "device": "cpu",
                "model": "cached/model",
                "revision": "c" * 40,
                "decisions": 1,
                "child_processes_after_shutdown": [],
            }
            Path(env["BASAL_UI_RELEASE_PROOF"]).write_text(json.dumps(proof))
        return {"returncode": 0}

    suites = {
        "unit": {"tests/test_one.py::test_one": {"outcome": "PASS"}},
        "e2e": {node: {"outcome": "PASS"} for node in gate.MANDATORY_E2E},
    }

    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return COMMIT
        if args == ("rev-parse", "HEAD^{tree}"):
            return TREE
        return "https://github.com/owner/repo.git"

    monkeypatch.setattr(gate, "_clean", lambda: True)
    monkeypatch.setattr(gate, "_git", git)
    monkeypatch.setattr(gate, "_engine_identity", lambda: gate.engine.PINNED_RELEASE)
    monkeypatch.setattr(gate, "_junit", lambda _xml, collection: suites["e2e" if "e2e" in str(collection) else "unit"])
    monkeypatch.setattr(gate, "_run_command", run_command)

    assert not gate.run_gate("cpu", output)

    report = json.loads((output / "report.json").read_text())
    assert report["result"] == "FAIL"
    assert report["package"] is None
    assert "package_error" in report


def test_report_validator_rejects_counts_that_do_not_match_cases():
    report = _report()
    report["suites"]["unit"]["counts"]["pass"] = 0
    _raises(report)


def test_report_validator_accepts_only_explicit_conditional_skip_waivers():
    node = "tests/e2e/test_calibration.py::test_conformal_and_kept_thresholds_on_real_model"
    report = _report()
    report["suites"]["e2e"]["cases"][node] = {"outcome": "SKIP", "reason": "not applicable"}
    report["suites"]["e2e"]["counts"] = {"pass": 4, "skip": 1, "fail": 0}
    report["waivers"] = {node: "No cached calibration model on this host"}
    assert gate.validate_report(report)
    report["waivers"][node] = " "
    _raises(report)


def test_junit_requires_exact_nonempty_collection_and_counts_skips(tmp_path):
    junit = tmp_path / "results.xml"
    collected = tmp_path / "collected.json"
    node = "tests/test_sample.py::test_one"
    junit.write_text('<testsuite><testcase classname="tests.test_sample" name="test_one" /></testsuite>')
    collected.write_text(json.dumps([node]))
    assert gate._junit(junit, collected)[node]["outcome"] == "PASS"
    collected.write_text("[]")
    with pytest.raises(ValueError):
        gate._junit(junit, collected)
    collected.write_text(json.dumps([node, "tests/test_sample.py::test_missing"]))
    with pytest.raises(ValueError):
        gate._junit(junit, collected)


def test_junit_preserves_skip_reason_and_rejects_duplicate_or_partial_cases(tmp_path):
    junit, collected = tmp_path / "results.xml", tmp_path / "collected.json"
    node = "tests/test_sample.py::test_one"
    junit.write_text(
        '<testsuite><testcase classname="tests.test_sample" name="test_one">'
        '<skipped message=" device absent " /></testcase></testsuite>'
    )
    collected.write_text(json.dumps([node]))
    assert gate._junit(junit, collected)[node] == {"outcome": "SKIP", "reason": " device absent "}
    junit.write_text(
        '<testsuite><testcase classname="tests.test_sample" name="test_one" />'
        '<testcase classname="tests.test_sample" name="test_one" /></testsuite>'
    )
    with pytest.raises(ValueError):
        gate._junit(junit, collected)


def test_junit_rejects_missing_blank_or_duplicate_skip_reasons(tmp_path):
    junit, collected = tmp_path / "results.xml", tmp_path / "collected.json"
    collected.write_text(json.dumps(["tests/test_sample.py::test_one"]))
    for skipped in (
        "<skipped />",
        '<skipped message="   " />',
        '<skipped message="first" /><skipped message="second" />',
    ):
        junit.write_text(
            f'<testsuite><testcase classname="tests.test_sample" name="test_one">{skipped}</testcase></testsuite>'
        )
        with pytest.raises(ValueError):
            gate._junit(junit, collected)


def test_latest_failure_overrides_older_success():
    statuses = [
        {"context": gate.CONTEXT.format("cpu"), "state": "success", "created_at": "2026-01-01T00:00:00Z"},
        {"context": gate.CONTEXT.format("cpu"), "state": "failure", "created_at": "2026-01-02T00:00:00Z"},
    ]
    assert gate._latest_status(statuses, gate.CONTEXT.format("cpu"))["state"] == "failure"


def test_latest_release_ci_prefers_a_newer_rerun_of_an_older_run():
    runs = [
        {
            "run_number": 55,
            "run_attempt": 1,
            "updated_at": "2026-11-01T00:00:00Z",
            "status": "completed",
            "conclusion": "success",
        },
        {
            "run_number": 42,
            "run_attempt": 2,
            "updated_at": "2026-11-02T00:00:00Z",
            "status": "completed",
            "conclusion": "failure",
        },
    ]
    assert gate._latest_run(runs)["conclusion"] == "failure"
    runs[1].update(run_attempt=3, updated_at="2026-11-03T00:00:00Z", status="in_progress", conclusion=None)
    assert gate._latest_run(runs)["status"] == "in_progress"
    runs[1]["updated_at"] = runs[0]["updated_at"]
    assert gate._latest_run(runs)["run_attempt"] == 3


def test_verify_fetches_commit_tree_once_and_binds_profile_receipts(monkeypatch):
    calls = []
    seen = []

    def gh(repo, endpoint):
        calls.append((repo, endpoint))
        if endpoint == f"repos/owner/repo/commits/{COMMIT}":
            return {"sha": COMMIT, "commit": {"tree": {"sha": TREE}}}
        return {
            "workflow_runs": [
                {
                    "head_sha": COMMIT,
                    "head_branch": "main",
                    "event": "push",
                    "status": "completed",
                    "conclusion": "success",
                    "run_number": 1,
                    "updated_at": "2026-11-02T00:00:00Z",
                }
            ]
        }

    monkeypatch.setattr(gate, "_issues_block", lambda *_: None)
    monkeypatch.setattr(gate, "_gh", gh)
    monkeypatch.setattr(gate, "_validate_profiles", lambda repo, commit, expected_tree: seen.append(expected_tree))

    gate.verify(COMMIT, "owner/repo")

    assert sum(endpoint == f"repos/owner/repo/commits/{COMMIT}" for _, endpoint in calls) == 1
    assert seen == [TREE]


def test_submit_can_publish_negative_evidence_while_release_blocker_is_open(tmp_path, monkeypatch):
    report = _report()
    report.update(result="FAIL", failure="native profile inference failed", native_proof=None)
    report["suites"]["e2e"]["cases"][gate.NATIVE] = {"outcome": "FAIL", "reason": "inference error"}
    report["suites"]["e2e"]["counts"] = {"pass": 3, "skip": 0, "fail": 1}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    posts = []

    def gh(_repo, endpoint, method="GET", data=None):
        posts.append((endpoint, method, data))
        return {"html_url": "https://github.com/owner/repo/commit/test#commitcomment-1"}

    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return COMMIT
        if args == ("rev-parse", "HEAD^{tree}"):
            return TREE
        return ""

    monkeypatch.setattr(gate, "_clean", lambda: True)
    monkeypatch.setattr(gate, "_git", git)
    monkeypatch.setattr(gate, "_repo_slug", lambda _url: "owner/repo")
    monkeypatch.setattr(gate, "_gh", gh)
    monkeypatch.setattr(gate, "_issues_block", lambda *_: pytest.fail("submit must not check publication blockers"))

    gate.submit(path, "owner/repo")

    assert posts[-1][2]["state"] == "failure"


def test_profile_verification_requires_matching_receipt_and_equal_collections(monkeypatch):
    reports = [_report(profile) for profile in gate.PROFILES]
    comments = []
    statuses = []
    waived = "tests/e2e/test_calibration.py::test_conformal_and_kept_thresholds_on_real_model"
    for index, report in enumerate(reports, 1):
        report["suites"]["e2e"]["cases"][waived] = {"outcome": "SKIP", "reason": "model unavailable"}
        report["suites"]["e2e"]["counts"] = {"pass": 4, "skip": 1, "fail": 0}
        report["waivers"] = {waived: "Calibration model not cached on this profile"}
        body = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(report))}\n```"
        comments.append({"id": index, "body": body, "user": {"login": "operator"}})
        statuses.insert(
            0,
            {
                "context": gate.CONTEXT.format(report["profile"]),
                "state": "success",
                "creator": {"login": "operator"},
                "target_url": f"https://github.com/owner/repo/commit/{COMMIT}#commitcomment-{index}",
            },
        )

    def gh(_repo, endpoint):
        return statuses if "/statuses?" in endpoint else []

    monkeypatch.setattr(gate, "_gh", gh)
    monkeypatch.setattr(gate, "_all_comments", lambda *_: comments)
    assert set(gate._validate_profiles("owner/repo", COMMIT, expected_tree=TREE)) == set(gate.PROFILES)

    reports[0]["tree"] = "f" * 40
    comments[0]["body"] = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(reports[0]))}\n```"
    with pytest.raises(ValueError, match="GitHub commit metadata"):
        gate._validate_profiles("owner/repo", COMMIT, expected_tree=TREE)
    reports[0]["tree"] = TREE
    comments[0]["body"] = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(reports[0]))}\n```"

    reports[2]["tree"] = "f" * 40
    comments[2]["body"] = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(reports[2]))}\n```"
    with pytest.raises(ValueError, match="different commit trees"):
        gate._validate_profiles("owner/repo", COMMIT)
    reports[2]["tree"] = TREE
    comments[2]["body"] = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(reports[2]))}\n```"

    reports[1]["suites"]["e2e"]["cases"].pop("tests/e2e/test_sample.py::test_browser")
    reports[1]["suites"]["e2e"]["counts"] = {"pass": 3, "skip": 1, "fail": 0}
    comments[1]["body"] = f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(reports[1]))}\n```"
    with pytest.raises(ValueError, match="collections differ"):
        gate._validate_profiles("owner/repo", COMMIT)


def test_profile_verification_rejects_globally_uncovered_nonwaivable_skips(monkeypatch):
    reports = [_report(profile) for profile in gate.PROFILES]
    comments, statuses = [], []
    for index, report in enumerate(reports, 1):
        cases = report["suites"]["e2e"]["cases"]
        cases["tests/e2e/test_sample.py::test_browser"] = {"outcome": "SKIP", "reason": "feature missing"}
        report["suites"]["e2e"]["counts"] = {"pass": 3, "skip": 1, "fail": 0}
        comments.append(
            {
                "id": index,
                "body": f"{gate.MARKER}\n```json\n{json.dumps(gate._receipt_payload(report))}\n```",
                "user": {"login": "operator"},
            }
        )
        statuses.append(
            {
                "context": gate.CONTEXT.format(report["profile"]),
                "state": "success",
                "creator": {"login": "operator"},
                "target_url": f"https://github.com/owner/repo/commit/{COMMIT}#commitcomment-{index}",
            }
        )

    monkeypatch.setattr(gate, "_gh", lambda _repo, endpoint: statuses if "/statuses?" in endpoint else [])
    monkeypatch.setattr(gate, "_all_comments", lambda *_: comments)
    with pytest.raises(ValueError, match="never passed or explicitly waived"):
        gate._validate_profiles("owner/repo", COMMIT)
