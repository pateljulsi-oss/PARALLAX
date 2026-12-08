"""Zero-dependency Python 3.11 unittest suite verifying all PARALLAX backend rules.

Executes directly with `python3 -m unittest backend/tests/run_stdlib_tests.py`
even when FastAPI/Pydantic/pytest are not installed in the host container.
"""

from __future__ import annotations

import io
import json
import random
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.core.classification_engine import classify_decision_slot
from app.core.decision_slots import load_decision_slots, slots_by_id
from app.core.evidence_verifier import verify_evidence_span, verify_evidence_spans
from app.core.prioritization import build_priority_ranking, compute_priority_score
from app.core.vague_terms import detect_vague_terms
from app.domain.models import (
    CandidateInterpretation,
    DeliverableItem,
    EvidenceSpan,
    QuestionWorkflowStatus,
    RequirementStatus,
    SourceType,
)
from app.services.ai_provider import (
    AIExtractionOutput,
    AIInvalidResponseError,
    AIProvider,
    AIReplyEvaluationOutput,
    AISlotProposal,
    AITimeoutError,
    AIUnavailableError,
)
from app.services.analysis_service import AnalysisService
from app.services.brief_service import generate_project_brief
from app.services.clarification_service import update_question_workflow_status
from app.services.gemini_provider import GeminiProvider
from app.services.serializer import (
    hydrate_session_from_payload,
    serialize_analyze_response,
    serialize_brief_response,
    session_to_frontend_analysis,
)


class _FailingAIProvider(AIProvider):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    @property
    def name(self) -> str:
        return "mock-failing-ai"

    def is_configured(self) -> bool:
        return True

    def extract_candidates(self, raw_request, slots):
        raise self._exc

    def evaluate_reply(self, original_request, client_reply, slot, existing_spans):
        raise self._exc


class _ConfirmedMockAIProvider(AIProvider):
    @property
    def name(self) -> str:
        return "mock-gemini"

    def is_configured(self) -> bool:
        return True

    def extract_candidates(self, raw_request, slots):
        proposals = {}
        if "website" in raw_request.lower():
            idx = raw_request.lower().index("website")
            sp = EvidenceSpan("sp-web", raw_request[idx : idx + 7], idx, idx + 7, "website_purpose", SourceType.ORIGINAL_REQUEST)
            proposals["website_purpose"] = AISlotProposal(
                slot_id="website_purpose",
                spans=[sp],
                candidates=[CandidateInterpretation("c-web", "website_purpose", "Website requested", True, True, ["sp-web"])],
            )
        if "mobile-friendly" in raw_request.lower():
            idx = raw_request.lower().index("mobile-friendly")
            sp = EvidenceSpan("sp-mob", raw_request[idx : idx + 15], idx, idx + 15, "mobile_responsiveness", SourceType.ORIGINAL_REQUEST)
            proposals["mobile_responsiveness"] = AISlotProposal(
                slot_id="mobile_responsiveness",
                spans=[sp],
                candidates=[CandidateInterpretation("c-mob", "mobile_responsiveness", "Mobile responsive", True, True, ["sp-mob"])],
            )
        if "5 pages" in raw_request.lower():
            idx = raw_request.lower().index("5 pages")
            sp = EvidenceSpan("sp-pg", raw_request[idx : idx + 7], idx, idx + 7, "page_count", SourceType.ORIGINAL_REQUEST)
            proposals["page_count"] = AISlotProposal(
                slot_id="page_count",
                spans=[sp],
                candidates=[CandidateInterpretation("c-pg", "page_count", "5 pages", True, True, ["sp-pg"])],
            )
        return AIExtractionOutput(provider_name=self.name, proposals_by_slot=proposals)

    def evaluate_reply(self, original_request, client_reply, slot, existing_spans):
        if slot.slot_id == "page_count" and "5 pages" in client_reply.lower():
            idx = client_reply.lower().index("5 pages")
            sp = EvidenceSpan("rep-pg", client_reply[idx : idx + 7], idx, idx + 7, "page_count", SourceType.CLIENT_REPLY)
            return AIReplyEvaluationOutput(
                provider_name=self.name,
                slot_id="page_count",
                spans=[sp],
                candidates=[CandidateInterpretation("rc-pg", "page_count", "5 pages", True, True, ["rep-pg"])],
            )
        if slot.slot_id == "page_count" and "12 pages" in client_reply.lower():
            idx = client_reply.lower().index("12 pages")
            sp = EvidenceSpan("rep-pg2", client_reply[idx : idx + 8], idx, idx + 8, "page_count", SourceType.CLIENT_REPLY)
            return AIReplyEvaluationOutput(
                provider_name=self.name,
                slot_id="page_count",
                spans=[sp],
                candidates=[CandidateInterpretation("rc-pg2", "page_count", "12 pages", True, True, ["rep-pg2"])],
                conflicts_with_original=True,
            )
        return AIReplyEvaluationOutput(provider_name=self.name, slot_id=slot.slot_id)


class TestClassificationRules(unittest.TestCase):
    def setUp(self):
        self.slots = slots_by_id(load_decision_slots())

    def test_explicit_entailed_confirmed(self):
        text = "Build a modern, mobile-friendly website quickly."
        idx = text.index("website")
        span = EvidenceSpan("s1", "website", idx, idx + 7, "website_purpose", SourceType.ORIGINAL_REQUEST)
        cand = CandidateInterpretation("c1", "website_purpose", "Website requested", True, True, ["s1"])
        status, ev, _, amb = classify_decision_slot(self.slots["website_purpose"], [span], [], [cand], [])
        self.assertEqual(status, RequirementStatus.CONFIRMED)
        self.assertEqual(ev, '"website"')
        self.assertEqual(amb, 1)

    def test_vague_wording_blocks_confirmation(self):
        text = "Build a modern website quickly."
        idx = text.index("modern")
        span = EvidenceSpan("s1", "modern", idx, idx + 6, "design_style", SourceType.ORIGINAL_REQUEST)
        vague = [v for v in detect_vague_terms(text, SourceType.ORIGINAL_REQUEST) if v.slot_id == "design_style"]
        cand = CandidateInterpretation("c1", "design_style", "Minimalist", True, True, ["s1"])
        status, ev, reason, _ = classify_decision_slot(self.slots["design_style"], [span], [], [cand], vague)
        self.assertEqual(status, RequirementStatus.UNCLEAR)
        self.assertEqual(ev, '"modern"')
        self.assertIn("vague", reason.lower())

    def test_no_evidence_is_missing(self):
        status, ev, _, amb = classify_decision_slot(self.slots["page_count"], [], [], [], [])
        self.assertEqual(status, RequirementStatus.MISSING)
        self.assertEqual(ev, "No evidence")
        self.assertEqual(amb, 3)

    def test_multiple_interpretations_is_unclear(self):
        span = EvidenceSpan("s1", "portal or store", 0, 15, "website_purpose", SourceType.ORIGINAL_REQUEST)
        c1 = CandidateInterpretation("c1", "website_purpose", "Portal", True, True, ["s1"])
        c2 = CandidateInterpretation("c2", "website_purpose", "Store", True, True, ["s1"])
        status, _, _, _ = classify_decision_slot(self.slots["website_purpose"], [span], [], [c1, c2], [])
        self.assertEqual(status, RequirementStatus.UNCLEAR)

    def test_conflicting_evidence_is_unclear(self):
        span = EvidenceSpan("s1", "5 pages", 0, 7, "page_count", SourceType.ORIGINAL_REQUEST)
        c1 = CandidateInterpretation("c1", "page_count", "5 pages", True, True, ["s1"])
        status, _, _, _ = classify_decision_slot(
            self.slots["page_count"], [span], [], [c1], [], has_conflicting_evidence=True
        )
        self.assertEqual(status, RequirementStatus.UNCLEAR)

    def test_pass_disagreement_is_unclear(self):
        span = EvidenceSpan("s1", "soon", 0, 4, "deadline", SourceType.ORIGINAL_REQUEST)
        c1 = CandidateInterpretation("c1", "deadline", "2 weeks", True, False, ["s1"])
        status, _, reason, _ = classify_decision_slot(self.slots["deadline"], [span], [], [c1], [])
        self.assertEqual(status, RequirementStatus.UNCLEAR)
        self.assertIn("disagreed", reason.lower())

    def test_related_but_insufficient_evidence_is_unclear(self):
        span = EvidenceSpan("s1", "some animations", 0, 15, "required_features", SourceType.ORIGINAL_REQUEST)
        c1 = CandidateInterpretation("c1", "required_features", "Custom animations", False, False, ["s1"])
        status, _, reason, _ = classify_decision_slot(self.slots["required_features"], [span], [], [c1], [])
        self.assertEqual(status, RequirementStatus.UNCLEAR)
        self.assertIn("insufficient", reason.lower())


class TestEvidenceVerifier(unittest.TestCase):
    def setUp(self):
        self.slots = slots_by_id(load_decision_slots())
        self.orig = "Build a modern, mobile-friendly website quickly."
        self.reply = "We need 5 pages and launch on June 15."

    def test_valid_exact_span(self):
        idx = self.orig.index("website")
        span = EvidenceSpan("sp1", "website", idx, idx + 7, "website_purpose", SourceType.ORIGINAL_REQUEST)
        res = verify_evidence_span(span, {SourceType.ORIGINAL_REQUEST: self.orig}, self.slots)
        self.assertTrue(res.is_valid)

    def test_incorrect_offsets(self):
        span = EvidenceSpan("sp2", "website", 0, 7, "website_purpose", SourceType.ORIGINAL_REQUEST)
        res = verify_evidence_span(span, {SourceType.ORIGINAL_REQUEST: self.orig}, self.slots)
        self.assertFalse(res.is_valid)

    def test_invented_phrase(self):
        span = EvidenceSpan("sp3", "Stripe payments", 0, 15, "integrations", SourceType.ORIGINAL_REQUEST)
        res = verify_evidence_span(span, {SourceType.ORIGINAL_REQUEST: self.orig}, self.slots)
        self.assertFalse(res.is_valid)

    def test_paraphrased_phrase(self):
        idx = self.orig.index("mobile-friendly")
        span = EvidenceSpan("sp4", "responsive layout", idx, idx + 15, "mobile_responsiveness", SourceType.ORIGINAL_REQUEST)
        verified, rejected = verify_evidence_spans([span], {SourceType.ORIGINAL_REQUEST: self.orig}, self.slots)
        self.assertEqual(len(verified), 0)
        self.assertEqual(len(rejected), 1)

    def test_wrong_source_rejected(self):
        idx = self.reply.index("5 pages")
        span = EvidenceSpan("sp5", "5 pages", idx, idx + 7, "page_count", SourceType.ORIGINAL_REQUEST)
        res = verify_evidence_span(
            span,
            {SourceType.ORIGINAL_REQUEST: self.orig, SourceType.CLIENT_REPLY: self.reply},
            self.slots,
        )
        self.assertFalse(res.is_valid)


class TestReplyResolutionAndWorkflow(unittest.TestCase):
    def setUp(self):
        self.fallback_service = AnalysisService(settings=Settings(gemini_api_key=""))
        self.ai_service = AnalysisService(
            settings=Settings(gemini_api_key="dummy"),
            ai_provider=_ConfirmedMockAIProvider(),
        )

    def test_reply_answers_missing_question(self):
        session = self.ai_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        updated, verified_reply, _ = self.ai_service.resolve_reply(
            session, "page_count", "We need 5 pages: Home, About, Services, Work, Contact."
        )
        slot = next(s for s in updated.slots if s.slot_id == "page_count")
        self.assertEqual(slot.status, RequirementStatus.CONFIRMED)
        self.assertIn("5 pages", slot.exact_evidence)
        self.assertGreaterEqual(len(verified_reply), 1)
        clar = next(q for q in updated.clarifications if q.slot_id == "page_count")
        self.assertEqual(clar.workflow_status, QuestionWorkflowStatus.ANSWERED)
        frontend = session_to_frontend_analysis(updated)
        fe_clar = next(q for q in frontend["clarifications"] if q["requirementId"] == "page_count")
        self.assertEqual(fe_clar["status"], "Answered")

    def test_fallback_reply_never_confirms_but_updates_clarification_answered(self):
        session = self.fallback_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        updated, verified_reply, _ = self.fallback_service.resolve_reply(
            session, "page_count", "We need 5 pages: Home, About, Services, Work, Contact."
        )
        slot = next(s for s in updated.slots if s.slot_id == "page_count")
        self.assertEqual(slot.status, RequirementStatus.UNCLEAR)
        self.assertIn("5 pages", slot.exact_evidence)
        self.assertGreaterEqual(len(verified_reply), 1)
        clar = next(q for q in updated.clarifications if q.slot_id == "page_count")
        self.assertEqual(clar.workflow_status, QuestionWorkflowStatus.ANSWERED)

    def test_vague_reply_remains_unclear(self):
        session = self.fallback_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        updated, _, _ = self.fallback_service.resolve_reply(session, "deadline", "We need it asap!")
        slot = next(s for s in updated.slots if s.slot_id == "deadline")
        self.assertEqual(slot.status, RequirementStatus.UNCLEAR)
        clar = next(q for q in updated.clarifications if q.slot_id == "deadline")
        self.assertEqual(clar.workflow_status, QuestionWorkflowStatus.ANSWERED)

    def test_conflicting_reply_is_unclear(self):
        session = self.ai_service.analyze_request("Build a 5 pages website.")
        updated, _, _ = self.ai_service.resolve_reply(session, "page_count", "Actually make it 12 pages.")
        slot = next(s for s in updated.slots if s.slot_id == "page_count")
        self.assertEqual(slot.status, RequirementStatus.UNCLEAR)
        self.assertTrue(slot.has_conflicting_evidence)

    def test_unrelated_reply_does_not_confirm(self):
        session = self.fallback_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        updated, _, _ = self.fallback_service.resolve_reply(session, "content_responsibility", "Sounds great, thanks!")
        slot = next(s for s in updated.slots if s.slot_id == "content_responsibility")
        self.assertEqual(slot.status, RequirementStatus.MISSING)

    def test_working_assumption_never_confirms(self):
        session = self.fallback_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        updated, _, _ = self.fallback_service.resolve_reply(
            session, "hosting_deployment", "", working_assumption="Assume client uses Vercel."
        )
        slot = next(s for s in updated.slots if s.slot_id == "hosting_deployment")
        self.assertEqual(slot.status, RequirementStatus.MISSING)
        self.assertIn("Assume client uses Vercel.", updated.working_assumptions)
        clar = next(q for q in updated.clarifications if q.slot_id == "hosting_deployment")
        self.assertNotEqual(clar.workflow_status, QuestionWorkflowStatus.ANSWERED)

    def test_workflow_transitions_open_asked_answered_deferred(self):
        session = self.fallback_service.analyze_request("Build a modern, mobile-friendly website quickly.")
        q = session.clarifications[0]
        self.assertEqual(q.workflow_status, QuestionWorkflowStatus.OPEN)
        asked = update_question_workflow_status(session.clarifications, q.question_id, QuestionWorkflowStatus.ASKED)
        self.assertEqual(asked[0].workflow_status, QuestionWorkflowStatus.ASKED)
        answered = update_question_workflow_status(asked, q.question_id, QuestionWorkflowStatus.ANSWERED)
        self.assertEqual(answered[0].workflow_status, QuestionWorkflowStatus.ANSWERED)
        deferred = update_question_workflow_status(answered, q.question_id, QuestionWorkflowStatus.DEFERRED)
        self.assertEqual(deferred[0].workflow_status, QuestionWorkflowStatus.DEFERRED)


class TestPrioritizationAndBrief(unittest.TestCase):
    def test_priority_formula_and_brief_rules(self):
        self.assertEqual(compute_priority_score(3, 3, 2), 15)
        self.assertEqual(compute_priority_score(5, 5, 4), 18)
        self.assertEqual(compute_priority_score(1, 1, 1), 2)
        service = AnalysisService(
            settings=Settings(gemini_api_key="dummy"),
            ai_provider=_ConfirmedMockAIProvider(),
        )
        session = service.analyze_request("Build a modern, mobile-friendly website quickly.")
        session.working_assumptions.append("Assume English copy only.")

        ranking = build_priority_ranking(session.slots)
        scores = [item.priority_score for item in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(1 <= item.ambiguity_score <= 3 for item in ranking))
        self.assertTrue(all(1 <= item.scope_impact_score <= 3 for item in ranking))
        self.assertTrue(all(1 <= item.relative_effort_score <= 3 for item in ranking))

        brief = generate_project_brief(
            session,
            edited_deliverables=[
                DeliverableItem("d1", "Website requested", False, "website_purpose", '"website"'),
                DeliverableItem("d2", "Sneaky unconfirmed page count", False, "page_count", ""),
            ],
        )
        confirmed_ids = {s.slot_id for s in brief.confirmed_requirements}
        self.assertEqual(confirmed_ids, {"website_purpose", "mobile_responsiveness"})
        self.assertEqual([d.linked_slot_id for d in brief.deliverables_checklist], ["website_purpose"])
        self.assertEqual(brief.working_assumptions, ["Assume English copy only."])
        self.assertEqual(len(brief.to_be_confirmed), 13)


class TestFallbackAndPass2Shuffling(unittest.TestCase):
    def test_fallback_never_confirms_website_or_mobile_friendly(self):
        service = AnalysisService(settings=Settings(gemini_api_key=""))
        session = service.analyze_request("Build a modern, mobile-friendly website quickly.")
        self.assertTrue(session.ai_fallback_mode)
        by_id = {s.slot_id: s for s in session.slots}
        self.assertNotEqual(by_id["website_purpose"].status, RequirementStatus.CONFIRMED)
        self.assertNotEqual(by_id["mobile_responsiveness"].status, RequirementStatus.CONFIRMED)
        self.assertEqual(by_id["website_purpose"].status, RequirementStatus.UNCLEAR)
        self.assertEqual(by_id["mobile_responsiveness"].status, RequirementStatus.UNCLEAR)
        self.assertEqual(by_id["design_style"].status, RequirementStatus.UNCLEAR)
        self.assertEqual(by_id["deadline"].status, RequirementStatus.UNCLEAR)
        self.assertEqual(by_id["page_count"].status, RequirementStatus.MISSING)
        payload = serialize_analyze_response(session)
        self.assertEqual(payload["summary_counts"]["Confirmed"], 0)
        self.assertEqual(payload["summary_counts"]["Unclear"], 4)
        self.assertEqual(payload["summary_counts"]["Missing"], 11)

    def test_ai_errors_trigger_conservative_fallback_with_zero_confirmed(self):
        for exc in (
            AIUnavailableError("No key"),
            AIInvalidResponseError("Bad JSON"),
            AITimeoutError("Timeout"),
        ):
            service = AnalysisService(
                settings=Settings(gemini_api_key="dummy"),
                ai_provider=_FailingAIProvider(exc),
            )
            session = service.analyze_request("Build a modern, mobile-friendly website quickly.")
            self.assertTrue(session.ai_fallback_mode)
            payload = serialize_analyze_response(session)
            self.assertEqual(payload["summary_counts"]["Confirmed"], 0)
            self.assertEqual(payload["summary_counts"]["Unclear"], 4)
            self.assertEqual(payload["summary_counts"]["Missing"], 11)
            self.assertEqual(len(payload["analysis"]["requirements"]), 15)

    def test_pass2_shuffles_candidates_and_preserves_slot_mapping(self):
        raw = "Build a modern, mobile-friendly website quickly."
        slots = load_decision_slots()

        # Pass 1 emits duplicate candidate_id "c1" across slots to test collision-free slot mapping
        pass1_payload = {
            "slots": [
                {
                    "slot_id": "website_purpose",
                    "has_conflicting_evidence": False,
                    "spans": [{"span_id": "s1", "text": "website", "start_offset": raw.index("website"), "end_offset": raw.index("website") + 7}],
                    "candidates": [{"candidate_id": "c1", "interpretation": "A website is requested", "entailed": True, "supporting_span_ids": ["s1"], "is_assumption": False}],
                },
                {
                    "slot_id": "mobile_responsiveness",
                    "has_conflicting_evidence": False,
                    "spans": [{"span_id": "s2", "text": "mobile-friendly", "start_offset": raw.index("mobile-friendly"), "end_offset": raw.index("mobile-friendly") + 15}],
                    "candidates": [{"candidate_id": "c1", "interpretation": "Mobile responsiveness required", "entailed": True, "supporting_span_ids": ["s2"], "is_assumption": False}],
                },
                {
                    "slot_id": "design_style",
                    "has_conflicting_evidence": False,
                    "spans": [{"span_id": "s3", "text": "modern", "start_offset": raw.index("modern"), "end_offset": raw.index("modern") + 6}],
                    "candidates": [{"candidate_id": "c1", "interpretation": "Minimalist style", "entailed": True, "supporting_span_ids": ["s3"], "is_assumption": False}],
                },
            ]
        }

        def run_with_seed(seed: int):
            captured_orders = []

            def fake_call(system_instruction: str, user_prompt: str):
                data = json.loads(user_prompt)
                if "candidates" in data:
                    cands = data["candidates"]
                    captured_orders.append([c["slot_id"] for c in cands])
                    judgments = []
                    for c in cands:
                        # Entail website_purpose and mobile_responsiveness, reject design_style in Pass 2
                        entailed = c["slot_id"] in ("website_purpose", "mobile_responsiveness")
                        judgments.append({"candidate_id": c["candidate_id"], "slot_id": c["slot_id"], "entailed": entailed})
                    return {"judgments": judgments}
                return pass1_payload

            provider = GeminiProvider(Settings(gemini_api_key="test-key"), rng=random.Random(seed))
            with patch.object(provider, "_call_gemini_json", side_effect=fake_call):
                service = AnalysisService(settings=Settings(gemini_api_key="test-key"), ai_provider=provider)
                session = service.analyze_request(raw)
            return captured_orders[0], {s.slot_id: s.status for s in session.slots}

        order_a, statuses_a = run_with_seed(42)
        order_b, statuses_b = run_with_seed(7)
        # Seed 42 reorders candidates relative to Pass 1 input order
        self.assertNotEqual(order_a, ["website_purpose", "mobile_responsiveness", "design_style"])
        # Different shuffle seeds produce identical final slot classifications
        self.assertEqual(statuses_a, statuses_b)
        self.assertEqual(statuses_a["website_purpose"], RequirementStatus.CONFIRMED)
        self.assertEqual(statuses_a["mobile_responsiveness"], RequirementStatus.CONFIRMED)
        self.assertEqual(statuses_a["design_style"], RequirementStatus.UNCLEAR)

    def test_gemini_provider_handles_invalid_json(self):
        provider = GeminiProvider(Settings(gemini_api_key="test-key"))
        with self.assertRaises(AIInvalidResponseError):
            provider._parse_json_dict("not valid json {")
        with self.assertRaises(AIInvalidResponseError):
            provider._parse_json_dict("[]")

    def test_gemini_provider_handles_timeout(self):
        provider = GeminiProvider(Settings(gemini_api_key="test-key", ai_timeout_seconds=0.1))
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(AITimeoutError):
                provider._call_gemini_rest("sys", "user")

    def test_stateless_session_hydration_and_brief_serialization(self):
        service = AnalysisService(
            settings=Settings(gemini_api_key="dummy"),
            ai_provider=_ConfirmedMockAIProvider(),
        )
        session = service.analyze_request("Build a modern, mobile-friendly website quickly.")
        payload = serialize_analyze_response(session)
        rehydrated = hydrate_session_from_payload(payload["session"], service)
        self.assertEqual(rehydrated.session_id, session.session_id)
        brief_resp = serialize_brief_response(generate_project_brief(rehydrated), rehydrated)
        self.assertEqual(len(brief_resp["confirmed_requirements"]), 2)
        self.assertEqual(brief_resp["to_be_confirmed_label"], "To be confirmed")
        # Ensure JSON-serializable end-to-end
        json.dumps(payload)
        json.dumps(brief_resp)

    def test_gemini_rest_rate_limit_auth_and_503_retry(self):
        from app.services.ai_provider import AIRateLimitError

        provider = GeminiProvider(Settings(gemini_api_key="test-key"))

        def http_err(code: int):
            return urllib.error.HTTPError("https://example.com", code, "err", {}, io.BytesIO(b""))

        with patch("urllib.request.urlopen", side_effect=http_err(429)):
            with self.assertRaises(AIRateLimitError):
                provider._call_gemini_rest("sys", "user")

        with patch("urllib.request.urlopen", side_effect=http_err(403)):
            with self.assertRaises(AIUnavailableError):
                provider._call_gemini_rest("sys", "user")

        class _FakeResp:
            def __init__(self, body):
                self._raw = json.dumps(body).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        calls = {"n": 0}

        def retry_503(req, timeout=25.0):
            del req, timeout
            calls["n"] += 1
            if calls["n"] == 1:
                raise http_err(503)
            return _FakeResp({"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]})

        with patch("urllib.request.urlopen", side_effect=retry_503):
            with patch("time.sleep"):
                self.assertEqual(provider._call_gemini_rest("sys", "user"), {"ok": True})
                self.assertEqual(calls["n"], 2)

    def test_stdlib_http_server_analyze_resolve_brief_roundtrip(self):
        from app.stdlib_server import ParallaxHTTPHandler

        server = ThreadingHTTPServer(("127.0.0.1", 0), ParallaxHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def http_call(method: str, path: str, body=None):
            data = None if body is None else json.dumps(body).encode("utf-8")
            headers = {"Content-Type": "application/json"} if body is not None else {}
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        try:
            st, health = http_call("GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st_bad, _ = http_call("POST", "/api/v1/analyze", {"raw_request": "hi"})
            self.assertEqual(st_bad, 422)

            st_an, analyzed = http_call(
                "POST",
                "/api/v1/analyze",
                {"raw_request": "Build a modern, mobile-friendly website quickly."},
            )
            self.assertEqual(st_an, 200)
            self.assertEqual(analyzed["summary_counts"]["Confirmed"], 0)

            st_404, _ = http_call(
                "POST",
                "/api/v1/resolve",
                {"session": analyzed["session"], "slot_id": "unknown_slot", "client_reply": "Yes"},
            )
            self.assertEqual(st_404, 404)

            st_res, resolved = http_call(
                "POST",
                "/api/v1/resolve",
                {
                    "session": analyzed["session"],
                    "slot_id": "page_count",
                    "client_reply": "We need 5 pages.",
                    "working_assumption": "Assume 5 standard pages.",
                },
            )
            self.assertEqual(st_res, 200)
            self.assertEqual(resolved["updated_workflow_state"]["page_count"], "Answered")

            st_br, brief = http_call("POST", "/api/v1/brief", {"session": resolved["session"]})
            self.assertEqual(st_br, 200)
            self.assertEqual(brief["source"], "api")
            self.assertNotIn("page_count", [q["slot_id"] for q in brief["open_questions"]])

            st_clr, cleared_brief = http_call(
                "POST",
                "/api/v1/brief",
                {
                    "session": resolved["session"],
                    "edited_deliverables": [],
                    "edited_working_assumptions": [],
                },
            )
            self.assertEqual(st_clr, 200)
            self.assertEqual(cleared_brief["working_assumptions"], [])
            self.assertEqual(cleared_brief["deliverables_checklist"], [])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
