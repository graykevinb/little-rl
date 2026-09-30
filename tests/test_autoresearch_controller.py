import unittest

from autoresearch.controller import parse_reply, plateau_eligible, promotable, review_passes


class CompletionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = {"plateau_window": 3, "required_bottlenecks": ["rollout", "learner"]}
        self.state = {"accepted_revision": "current", "full_capture_verified": True,
                      "gpu_utilization_verified": True, "coverage": ["rollout", "learner"]}
        self.results = [{"baseline_revision": "current", "verdict": "negligible",
                         "semantic_review_passed": True} for _ in range(3)]

    def test_plateau_requires_capture_telemetry_and_bottleneck_coverage(self):
        self.assertTrue(plateau_eligible(self.state, self.results, self.config))
        for field, missing in [("full_capture_verified", False), ("gpu_utilization_verified", False),
                               ("coverage", ["rollout"])]:
            with self.subTest(field=field):
                state = {**self.state, field: missing}
                self.assertFalse(plateau_eligible(state, self.results, self.config))

    def test_inconclusive_or_semantically_rejected_results_cannot_end_research(self):
        for verdict, approved in [("inconclusive", True), ("failed", True), ("negative", False),
                                  ("improvement", True), ("negative-hypothesis", True)]:
            with self.subTest(verdict=verdict, approved=approved):
                result = {**self.results[-1], "verdict": verdict, "semantic_review_passed": approved}
                self.assertFalse(plateau_eligible(self.state, self.results[:-1] + [result], self.config))

    def test_old_baseline_results_do_not_supply_current_plateau_window(self):
        stale = {**self.results[0], "baseline_revision": "old"}
        self.assertFalse(plateau_eligible(self.state, [stale] + self.results[1:], self.config))

    def test_capture_alone_is_not_a_plateau(self):
        self.assertFalse(plateau_eligible(self.state, self.results[:1], self.config))


class PromotionPolicyTests(unittest.TestCase):
    def candidate(self, **changes):
        record = {"verdict": "improvement", "semantic_review_passed": True,
                  "review": {"full_capture_verified": True, "capture_progress": False,
                             "gpu_utilization_progress": False},
                  "result": {"capture_evidence": {"full_batch_capture_verified": True},
                             "stats": {"lower": 1.04}, "gpu_utilization": {"lower_difference": 0}}}
        record.update(changes)
        return record

    def test_speedup_cannot_regress_established_capture_or_semantics(self):
        record = self.candidate()
        self.assertTrue(promotable(record, True, 0.03))
        record["result"]["capture_evidence"]["full_batch_capture_verified"] = False
        self.assertFalse(promotable(record, True, 0.03))
        self.assertFalse(promotable(self.candidate(semantic_review_passed=False), False, 0.03))

    def test_neutral_capture_progress_requires_nonregression_interval(self):
        record = self.candidate(verdict="negligible")
        record["review"]["capture_progress"] = True
        record["result"]["stats"]["lower"] = 0.99
        self.assertTrue(promotable(record, False, 0.03))
        record["result"]["stats"]["lower"] = 0.90
        self.assertFalse(promotable(record, False, 0.03))
        record["verdict"] = "inconclusive"
        self.assertFalse(promotable(record, False, 0.03))

    def test_utilization_win_needs_measurement_and_nonregressing_throughput(self):
        record = self.candidate(verdict="negligible")
        record["review"]["gpu_utilization_progress"] = True
        record["result"]["stats"]["lower"] = 0.99
        self.assertFalse(promotable(record, True, 0.03))
        record["result"]["gpu_utilization"]["lower_difference"] = 2.0
        self.assertTrue(promotable(record, True, 0.03))
        record["result"]["stats"]["lower"] = 0.9
        self.assertFalse(promotable(record, True, 0.03))

    def test_sane_test_review_requires_all_boolean_gates(self):
        review = {"invariants_preserved": True, "tests_sane": True,
                  "regression_coverage_sufficient": True}
        self.assertTrue(review_passes(review))
        for key in review:
            self.assertFalse(review_passes({**review, key: False}))
            self.assertFalse(review_passes({**review, key: "true"}))

    def test_model_reply_rejects_missing_contract_and_uses_final_complete_object(self):
        self.assertEqual(parse_reply('notice\n{"ok": false}\n{"ok": true}', ("ok",)), {"ok": True})
        with self.assertRaises(ValueError):
            parse_reply('{"unrelated": true}', ("ok",))


if __name__ == "__main__":
    unittest.main()
