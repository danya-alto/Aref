import itertools
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aref_app import ArefApplication  # noqa: E402


class ArefDeterministicTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = ArefApplication(
            ROOT / "documents" / "policies.json",
            llm=None,
            drafts_path=Path(self.temp.name) / "drafts.jsonl",
            audit_path=Path(self.temp.name) / "audit.json",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_dataset_has_twenty_unique_active_records(self):
        self.assertEqual(len(self.app.policies), 20)
        self.assertEqual(len(self.app.active_policies), 20)
        self.assertEqual(len(self.app.policy_by_id), 20)

    def test_original_policy_text_and_metadata_are_present(self):
        p = self.app.policy_by_id["HR-004"]
        self.assertEqual(p["original_text"], "يجوز للموظف العمل عن بُعد بحد أقصى يومين في الأسبوع بعد موافقة المدير المباشر.")
        self.assertEqual(p["scope"], "الوظائف التي يمكن تنفيذ مهامها عن بُعد")
        self.assertEqual(p["status"], "Active")
        self.assertEqual(p["last_updated"], "2026-12-29")

    def test_one_complete_policy_is_one_chunk_with_all_fields(self):
        text = self.app.embedding_text(self.app.policy_by_id["HR-005"])
        self.assertIn("HR-005", text)
        self.assertIn(self.app.policy_by_id["HR-005"]["original_text"], text)
        self.assertIn(self.app.policy_by_id["HR-005"]["scope"], text)
        self.assertIn(self.app.policy_by_id["HR-005"]["conditions"], text)
        self.assertIn(self.app.policy_by_id["HR-005"]["exceptions"], text)
        self.assertNotIn("evaluation", text.lower())
        self.assertNotIn("planted conflict", text.lower())

    def test_cosine_similarity(self):
        self.assertAlmostEqual(self.app.cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(self.app.cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(self.app.cosine([], []), 0.0)

    def test_audit_pair_count_is_190_and_pairs_are_unique(self):
        pairs = list(itertools.combinations(self.app.active_policies, 2))
        ids = [(a["policy_id"], b["policy_id"]) for a, b in pairs]
        self.assertEqual(self.app.expected_pair_count(20), 190)
        self.assertEqual(len(pairs), 190)
        self.assertEqual(len(set(ids)), 190)
        self.assertTrue(all(a < b for a, b in ids))

    def test_audit_without_gemini_keeps_190_failures_and_never_claims_complete(self):
        result = self.app.run_full_audit()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["expected_comparisons"], 190)
        self.assertEqual(result["completed_comparisons"], 0)
        self.assertEqual(result["verified_comparisons"], 0)
        self.assertEqual(len(result["comparisons"]), 190)
        self.assertEqual(len(result["missing_pairs"]), 190)
        self.assertEqual(result["model_request_batches"], 38)

    def test_exact_id_lookup_does_not_invent_or_fuzzily_match(self):
        self.assertEqual(self.app.get_policy_by_id("hr-004")["policy_id"], "HR-004")
        self.assertIn("error", self.app.get_policy_by_id("HR-999"))
        self.assertIn("error", self.app.get_policy_by_id("HR-04"))

    def test_quote_validation_normalizes_whitespace_without_rewording(self):
        policy = self.app.policy_by_id["HR-004"]
        quote = " يجوز للموظف العمل عن بُعد بحد أقصى\nيومين في الأسبوع بعد موافقة المدير المباشر. "
        self.assertTrue(self.app._quote_is_verbatim(quote, policy))
        self.assertFalse(self.app._quote_is_verbatim("يعمل الموظف دائماً عن بُعد", policy))
        self.assertFalse(self.app._quote_is_verbatim("", policy))

    def test_semantic_search_is_not_claimed_without_index(self):
        with self.assertRaises(RuntimeError):
            self.app.search_documents("remote work")

    def test_no_draft_without_explicit_confirmation(self):
        with self.assertRaises(PermissionError):
            self.app.save_draft("missing-review", confirmed=False)
        self.assertEqual(self.app.get_drafts(), [])

    def test_draft_requires_existing_server_side_review(self):
        with self.assertRaises(ValueError):
            self.app.save_draft("forged-review", confirmed=True)

    def test_confirmed_draft_is_separate_and_does_not_modify_active_library(self):
        before = json.dumps(self.app.policies, ensure_ascii=False, sort_keys=True)
        self.app._reviews["review-test"] = {
            "review_id": "review-test", "proposal": "A proposed wording", "replacing_policy_id": None,
            "overall_assessment": "needs_review", "coverage_complete": True,
        }
        draft = self.app.save_draft("review-test", confirmed=True)
        self.assertEqual(draft["status"], "pending_hr_approval")
        self.assertEqual(len(self.app.get_drafts()), 1)
        self.assertEqual(json.dumps(self.app.policies, ensure_ascii=False, sort_keys=True), before)
        self.assertEqual(len(self.app.active_policies), 20)

    def test_incomplete_review_cannot_be_saved_even_after_confirmation(self):
        self.app._reviews["incomplete-review"] = {
            "review_id": "incomplete-review", "proposal": "A proposal", "replacing_policy_id": None,
            "overall_assessment": "needs_review", "coverage_complete": False,
        }
        with self.assertRaisesRegex(ValueError, "comparisons did not complete"):
            self.app.save_draft("incomplete-review", confirmed=True)
        self.assertEqual(self.app.get_drafts(), [])

    def test_assessment_escalates_unverified_findings(self):
        finding = {"policy_id": "HR-004", "relationship": "compatible", "verified": False}
        self.assertEqual(self.app._assessment_from_findings([finding], ["HR-004"]), "needs_review")

    def test_agent_prompt_has_exactly_six_required_headings(self):
        prompt = self.app._system_prompt()
        headings = [line[2:] for line in prompt.splitlines() if line.startswith("# ")]
        self.assertEqual(headings, ["Role", "Task", "Context", "Rules", "Format", "Examples"])

    def test_missing_model_comparisons_remain_visible_and_incomplete(self):
        class EmptyComparisonLLM:
            def ask_json(self, prompt, schema, **kwargs):
                return SimpleNamespace(findings=[])

        self.app.llm = EmptyComparisonLLM()
        result = self.app.review_proposal("Employees may change their schedule.")
        self.assertEqual(result["expected_comparisons"], 20)
        self.assertEqual(result["completed_comparisons"], 0)
        self.assertFalse(result["coverage_complete"])
        self.assertEqual(result["overall_assessment"], "needs_review")
        self.assertEqual(len(result["findings"]), 20)
        self.assertTrue(all(not f["verified"] and not f["model_response_received"] for f in result["findings"]))

    def test_modification_passes_replacement_baseline_but_excludes_it_from_comparison(self):
        class EmptyComparisonLLM:
            def __init__(self):
                self.prompts = []
            def ask_json(self, prompt, schema, **kwargs):
                self.prompts.append(json.loads(prompt))
                return SimpleNamespace(findings=[])

        fake = EmptyComparisonLLM()
        self.app.llm = fake
        result = self.app.review_proposal("Updated remote-work text", replacing_policy_id="HR-005")
        self.assertEqual(result["expected_comparisons"], 19)
        self.assertEqual(result["replacing_policy_id"], "HR-005")
        self.assertEqual(len(result["findings"]), 19)
        self.assertIn("HR-005", fake.prompts[0]["replacement_context_only"])
        self.assertNotIn("HR-005", fake.prompts[0]["required_policy_ids_exactly_once"])

    def test_no_conflict_assessment_is_never_approval(self):
        # The backend audit/review uses a non-approval label and writes no active status.
        self.assertNotIn("approved", self.app._assessment_from_findings([], []))
        self.assertEqual(len(self.app.active_policies), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
