import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import httpx

from helpdesk import assistant, github_status
from helpdesk.github_status import ENDPOINT, GitHubStatusError, fetch_github_status
from helpdesk.routing import route_question

from .test_assistant import CONTEXT, SOURCES, reply

SNAPSHOT = {
    "status": {"indicator": "major", "description": "Partial System Outage"},
    "components": [{"name": "Actions", "status": "degraded_performance"}],
    "incidents": [{"name": "Delayed workflow runs", "status": "identified", "impact": "major"}],
    "scheduled_maintenances": [{
        "name": "Pages maintenance", "status": "scheduled", "scheduled_for": "2027-01-03T11:00:00Z",
        "scheduled_until": "2027-01-03T12:00:00Z",
    }],
}
SUPPORTED = reply('{"verdict":"supported","explanation":"The evidence states the claim."}')
UNSUPPORTED = reply('{"verdict":"unsupported","explanation":"The evidence contradicts the claim."}')


def routing_reply(route):
    return reply(json.dumps({
        "unsupported": route == "OUT_OF_SCOPE",
        "internal": route in ("INTERNAL", "BOTH"),
        "external": route in ("EXTERNAL", "BOTH"),
    }))


def api_response(status=200, **kwargs):
    return httpx.Response(status, request=httpx.Request("GET", ENDPOINT), **kwargs)


class RoutingAndStatusTests(unittest.TestCase):
    def run_assistant(
        self, question, route_reply, claims=(), judgments=(), *, external_response=None, failure=None, internal=True,
    ):
        client = Mock()
        answer_reply = reply(json.dumps({"claims": claims}))
        client.chat.side_effect = [route_reply, answer_reply, *judgments]

        internal_context = []
        internal_sources = {}
        if internal:
            internal_context = [{**entry, "source_type": "internal"} for entry in CONTEXT]
            internal_sources = SOURCES.copy()
        if external_response is None:
            external_response = api_response(json=SNAPSHOT)

        output = io.StringIO()
        with (
            patch("sys.argv", ["assistant.py"]),
            patch("builtins.input", return_value=question),
            patch.object(assistant, "local_client", return_value=client),
            patch.object(assistant, "open_collection") as collection,
            patch.object(assistant, "retrieve"),
            patch.object(assistant, "section_context", return_value=(internal_context, internal_sources)),
            patch.object(github_status.httpx, "stream") as request,
            redirect_stdout(output),
        ):
            request.side_effect = failure
            request.return_value.__enter__.return_value = external_response
            assistant.main()
        return output.getvalue(), client.chat.call_args_list, collection.call_count, request

    def test_external_records_have_fixed_citations(self):
        with patch.object(github_status.httpx, "stream") as request:
            request.return_value.__enter__.return_value = api_response(json=SNAPSHOT)
            context, citations = fetch_github_status()
        self.assertIn("Partial System Outage", context[0]["content"])
        self.assertIn("degraded performance", context[1]["content"])
        self.assertIn("Delayed workflow runs", citations["github:incident:1"])
        self.assertIn("Pages maintenance", citations["github:maintenance:1"])
        self.assertIn("2027-01-03T11:00:00+00:00", context[-1]["content"])
        self.assertRegex(citations["github:component:1"], r"GitHub Status .*Component: Actions .*retrieved .*\+00:00$")
        self.assertEqual(request.call_args.args, ("GET", ENDPOINT))
        self.assertFalse(request.call_args.kwargs["follow_redirects"])
        self.assertFalse(request.call_args.kwargs["trust_env"])
        self.assertEqual(request.call_args.kwargs["timeout"], github_status.TIMEOUT)
        for field in ("params", "content", "json", "data"):
            self.assertNotIn(field, request.call_args.kwargs)

    def test_empty_incidents_and_maintenance_are_explicit_evidence(self):
        with patch.object(github_status.httpx, "stream") as request:
            request.return_value.__enter__.return_value = api_response(json={
                **SNAPSHOT, "incidents": [], "scheduled_maintenances": [],
            })
            context, _ = fetch_github_status()
        self.assertIn("lists 0 unresolved incidents", context[-2]["content"])
        self.assertIn("lists 0 upcoming or in-progress maintenance", context[-1]["content"])

    def test_vpn_stays_internal(self):
        output, calls, opened, request = self.run_assistant(
            "How do I configure the company VPN?", routing_reply("INTERNAL"),
            [{"text": "Use vpn.northwindgrove.example.", "source_ids": ["vpn:1"]}], [SUPPORTED],
        )
        self.assertIn(SOURCES["vpn:1"], output)
        self.assertEqual((len(calls), opened), (3, 1))
        request.assert_not_called()

    def test_external_does_not_open_chroma_or_send_question_to_api(self):
        for question, text, key in (
            ("Is GitHub currently experiencing an outage?", "GitHub Status reports a partial outage.", "overall"),
            ("What is the current status of GitHub Actions?", "GitHub Actions has degraded performance.", "component:1"),
            ("Which live incident is affecting GitHub?", "Delayed workflow runs is an identified incident.", "incident:1"),
            ("When is GitHub Pages maintenance?", "Pages maintenance starts at 11:00 UTC.", "maintenance:1"),
        ):
            with self.subTest(question=question):
                output, calls, opened, request = self.run_assistant(
                    question, routing_reply("EXTERNAL"),
                    [{"text": text, "source_ids": [f"github:{key}"]}], [SUPPORTED],
                )
                self.assertIn(text, output)
                self.assertIn(ENDPOINT, output)
                self.assertEqual((len(calls), opened), (3, 0))
                self.assertNotIn(question, str(request.call_args))
                judge_payload = json.loads(calls[-1].kwargs["messages"][1]["content"])
                self.assertEqual(list(judge_payload["sections"]), [f"github:{key}"])

    def test_both_requires_citations_from_both_sources(self):
        internal = {"text": "Call extension 4100.", "source_ids": ["support:1"]}
        external = {"text": "GitHub reports a partial outage.", "source_ids": ["github:overall"]}
        question = "How do I contact IT, and is GitHub currently down?"
        output, calls, _, _ = self.run_assistant(
            question, routing_reply("BOTH"), [internal, external], [SUPPORTED, SUPPORTED],
        )
        self.assertIn(SOURCES["support:1"], output)
        self.assertIn(ENDPOINT, output)
        self.assertEqual(len(calls), 4)
        output, calls, _, _ = self.run_assistant(question, routing_reply("BOTH"), [internal])
        self.assertEqual(output.strip(), assistant.NO_EVIDENCE)
        self.assertEqual(len(calls), 2)

    def test_component_evidence_is_available_for_an_indirect_question(self):
        response = api_response(json={
            **SNAPSHOT,
            "components": [*SNAPSHOT["components"], {"name": "Pages", "status": "operational"}],
        })
        output, calls, _, _ = self.run_assistant(
            "How healthy are GitHub-hosted CI runners?", routing_reply("EXTERNAL"),
            [{"text": "GitHub Actions has degraded performance.", "source_ids": ["github:component:1"]}],
            [SUPPORTED], external_response=response,
        )
        answer_payload = json.loads(calls[1].kwargs["messages"][1]["content"])
        component_ids = [
            item["id"] for item in answer_payload["context"] if item["id"].startswith("github:component:")
        ]
        self.assertEqual(component_ids, ["github:component:1", "github:component:2"])
        self.assertIn("Component: Actions", output)
        self.assertNotIn("Component: Pages", output)

    def test_both_with_no_internal_evidence_abstains_before_external_fetch(self):
        output, calls, opened, request = self.run_assistant(
            "How do I contact IT, and is GitHub currently down?", routing_reply("BOTH"), internal=False,
        )
        self.assertEqual(output.strip(), assistant.NO_EVIDENCE)
        self.assertEqual((len(calls), opened), (1, 1))
        request.assert_not_called()

    def test_out_of_scope_and_invalid_route_skip_both_sources(self):
        for question, route in (
            ("Is Microsoft Teams currently experiencing an outage?", routing_reply("OUT_OF_SCOPE")),
            ("What is the company's annual revenue?", routing_reply("OUT_OF_SCOPE")),
            ("Use GitHub status.", reply(
                '{"unsupported":false,"internal":false,"external":true,"url":"https://example.invalid"}'
            )),
        ):
            output, calls, opened, request = self.run_assistant(question, route)
            self.assertTrue(output.strip())
            self.assertEqual((len(calls), opened), (1, 0))
            request.assert_not_called()

    def test_unavailable_or_malformed_api_abstains_instead_of_reporting_outage(self):
        cases = (
            ("timeout", "EXTERNAL", None, httpx.ReadTimeout("timeout")),
            ("connection failure", "BOTH", None, httpx.ConnectError("unavailable")),
            ("invalid JSON", "BOTH", api_response(content=b"{bad JSON"), None),
            ("missing fields", "EXTERNAL", api_response(json={"status": {"indicator": "none"}}), None),
            ("server error", "EXTERNAL", api_response(503, content=b"down"), None),
            ("redirect", "EXTERNAL", api_response(302, headers={"location": "https://example.invalid"}), None),
        )
        for name, route, response, error in cases:
            with self.subTest(case=name):
                output, calls, _, request = self.run_assistant(
                    "Check GitHub status.", routing_reply(route),
                    external_response=response, failure=error,
                )
                self.assertIn("couldn't retrieve verified GitHub Status data", output)
                self.assertNotIn("outage", output)
                self.assertEqual(len(calls), 1)
                request.assert_called_once()

    def test_unsupported_claim_with_valid_external_citation_is_withheld(self):
        output, calls, _, _ = self.run_assistant(
            "Is GitHub Actions working?", routing_reply("EXTERNAL"),
            [{"text": "GitHub Actions is operational.", "source_ids": ["github:component:1"]}],
            [UNSUPPORTED],
        )
        self.assertEqual(output.strip(), assistant.NO_EVIDENCE)
        self.assertEqual(len(calls), 3)

    def test_router_sends_only_the_question_as_user_data(self):
        client = Mock()
        client.chat.return_value = routing_reply("EXTERNAL")
        self.assertEqual(route_question(client, "GitHub status"), "EXTERNAL")
        client.chat.assert_called_once()
        user_message = client.chat.call_args.kwargs["messages"][1]
        self.assertEqual(json.loads(user_message["content"]), {"question": "GitHub status"})

    def test_unsupported_requirement_overrides_both_supported_requirements(self):
        client = Mock()
        client.chat.return_value = reply('{"unsupported":true,"internal":true,"external":true}')
        self.assertEqual(route_question(client, "Check GitHub and give IT my laptop's location."), "OUT_OF_SCOPE")
        client.chat.assert_called_once()

    def test_empty_or_malformed_routing_requirements_fail_closed(self):
        client = Mock()
        client.chat.return_value = reply('{"unsupported":false,"internal":false,"external":false}')
        self.assertEqual(route_question(client, "What should I do?"), "OUT_OF_SCOPE")
        for content in (
            '{"unsupported":false,"external":true}',
            '{"unsupported":false,"internal":0,"external":true}',
            '{"unsupported":false,"internal":false,"external":"true"}',
            '{"unsupported":false,',
        ):
            with self.subTest(content=content):
                client.chat.return_value = reply(content)
                with self.assertRaises(ValueError):
                    route_question(client, "Check GitHub status.")

    def test_invalid_component_schema_is_rejected(self):
        with patch.object(github_status.httpx, "stream") as request:
            request.return_value.__enter__.return_value = api_response(json={
                **SNAPSHOT, "components": [{"name": "Actions", "status": "unknown"}],
            })
            with self.assertRaises(GitHubStatusError):
                fetch_github_status()

    def test_oversized_stream_abstains_before_generating_an_answer(self):
        response = api_response(json=SNAPSHOT)
        midpoint = len(response.content) // 2
        blocks = iter((response.content[:midpoint], response.content[midpoint:]))
        with (
            patch.object(response, "iter_bytes", return_value=blocks),
            patch.object(github_status, "MAX_BYTES", len(response.content) - 1),
        ):
            output, calls, _, request = self.run_assistant(
                "Check GitHub status.", routing_reply("EXTERNAL"), external_response=response,
            )
        self.assertIn("couldn't retrieve verified GitHub Status data", output)
        self.assertEqual(len(calls), 1)
        request.assert_called_once()

    def test_invalid_maintenance_timezone_is_rejected(self):
        event = {**SNAPSHOT["scheduled_maintenances"][0], "scheduled_for": "2027-01-03T11:00:00"}
        response = api_response(json={**SNAPSHOT, "scheduled_maintenances": [event]})
        with patch.object(github_status.httpx, "stream") as request:
            request.return_value.__enter__.return_value = response
            with self.assertRaises(GitHubStatusError):
                fetch_github_status()


if __name__ == "__main__":
    unittest.main()
