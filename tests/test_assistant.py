import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from ollama import ChatResponse

from helpdesk import assistant

SOURCES = {"vpn:1": "vpn.md | Setup | lines 3-5", "support:1": "support.md | Contact | lines 3-5"}
CONTEXT = [
    {"id": "vpn:1", "content": "The VPN gateway is vpn.northwindgrove.example."},
    {"id": "support:1", "content": "Call extension 4100 from an office phone."},
]


def reply(content):
    return ChatResponse(message={"role": "assistant", "content": content})


class GroundedAnswerTests(unittest.TestCase):
    def run_assistant(self, claims, *judge_replies):
        client = Mock()
        client.chat.side_effect = [reply(json.dumps({"claims": claims})), *judge_replies]
        with (
            patch("sys.argv", ["assistant.py"]),
            patch("builtins.input", return_value="How do I get connected?"),
            patch.object(assistant, "open_collection"),
            patch.object(assistant, "retrieve"),
            patch.object(assistant, "section_context", return_value=(CONTEXT, SOURCES)),
            patch.object(assistant, "local_client", return_value=client),
            patch.object(assistant, "route_question", return_value="INTERNAL"),
            redirect_stdout(io.StringIO()) as output,
        ):
            assistant.main()
        return output.getvalue(), client.chat.call_args_list[1:]

    def test_each_claim_gets_only_its_cited_evidence(self):
        claims = [
            {"text": "Use vpn.northwindgrove.example.", "source_ids": ["vpn:1"]},
            {"text": "Call extension 4100 from an office phone.", "source_ids": ["support:1"]},
        ]
        supported = reply('{"verdict":"supported","explanation":"The section states it."}')
        output, judgments = self.run_assistant(claims, supported, supported)
        payloads = [json.loads(call.kwargs["messages"][1]["content"]) for call in judgments]
        self.assertEqual(payloads, [
            {"claim": claim["text"], "sections": {source["id"]: source["content"]}}
            for claim, source in zip(claims, CONTEXT)
        ])
        self.assertIn(f"{claims[0]['text']} [1]", output)
        self.assertIn(f"[2] {SOURCES['support:1']}", output)

    def test_invalid_citation_prevents_all_judge_calls(self):
        output, judgments = self.run_assistant([
            {"text": "Valid first claim.", "source_ids": ["vpn:1"]},
            {"text": "Invalid second claim.", "source_ids": ["unretrieved:1"]},
        ])
        self.assertEqual(output.strip(), "I couldn't verify the citations for this answer.")
        self.assertEqual(judgments, [])

    def test_unsupported_claim_with_valid_citation_withholds_whole_answer(self):
        output, judgments = self.run_assistant(
            [
                {"text": "Use vpn.northwindgrove.example.", "source_ids": ["vpn:1"]},
                {"text": "Call extension 1234.", "source_ids": ["support:1"]},
            ],
            reply('{"verdict":"supported","explanation":"Matches the gateway."}'),
            reply('{"verdict":"unsupported","explanation":"The extension is 4100."}'),
        )
        self.assertEqual(len(judgments), 2)
        self.assertEqual(output.strip(), assistant.NO_ANSWER)

    def test_empty_claims_abstain_without_calling_the_judge(self):
        output, judgments = self.run_assistant([])
        self.assertEqual(output.strip(), assistant.NO_ANSWER)
        self.assertEqual(judgments, [])

    def test_judge_errors_withhold_answer(self):
        for error in (
            reply("not JSON"),
            reply('{"verdict":"supported"}'),
            reply('{"verdict":"maybe","explanation":"Unclear."}'),
            ConnectionError("Server disconnected"),
            RuntimeError("Unexpected validation failure"),
        ):
            with self.subTest(error=error):
                output, judgments = self.run_assistant(
                    [{"text": "Use vpn.northwindgrove.example.", "source_ids": ["vpn:1"]}], error,
                )
                self.assertEqual(len(judgments), 1)
                self.assertIn("couldn't complete groundedness verification", output)
                self.assertNotIn("vpn.northwindgrove.example", output)


if __name__ == "__main__":
    unittest.main()
