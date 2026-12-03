import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.models.api_planner import plan_apis


class TestAPIPlanner(unittest.TestCase):
    def test_search_feedback_guides_submission_and_filters_fabricated_names(self):
        def chat(messages):
            payload = json.loads(messages[-1]["content"])
            if "instruction" in payload:
                self.assertEqual(payload["initial_apis"], ["lib.initial"])
                return '{"action":"search_apis","query":"resolve"}', {}
            discovered = payload["apis"][0]
            return json.dumps({"action": "submit_apis", "add": [discovered, "invented", discovered]}), {}

        def search(query):
            self.assertEqual(query, "resolve")
            return ["lib.resolve"]

        additions, trace = plan_apis("Resolve an alias", ["lib.initial"], search, chat, max_searches=1)
        self.assertEqual(additions, ["lib.resolve"])
        self.assertEqual(trace["status"], "submitted")

    def test_repeated_search_stops_and_discards_unsubmitted_evidence(self):
        searches = []

        def search(query):
            searches.append(query)
            return ["lib.resolve"]

        def chat(messages):
            return '{"action":"search_apis","query":"resolve"}', {}

        additions, trace = plan_apis("Resolve an alias", [], search, chat, max_searches=1)
        self.assertEqual(searches, ["resolve"])
        self.assertEqual(additions, [])
        self.assertEqual(trace["status"], "no_submit")
        self.assertEqual(len(trace["turns"]), 3)

    def test_together_qwen_disables_reasoning_for_planner_and_generator(self):
        from src.models.agentic_model import TogetherAgenticModel, TogetherMatchedRAGModel

        def response(content):
            return SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
            )

        with patch.dict(os.environ, {"TOGETHER_API_KEY": "test-key"}):
            with patch("src.models.agentic_model.OpenAI") as client:
                complete = client.return_value.chat.completions.create
                complete.side_effect = [
                    response('{"action":"submit_apis","add":[]}'),
                    response("import library"),
                    response("import library"),
                    response(None),
                ]
                model = TogetherAgenticModel("Qwen/Qwen3.5-9B")
                self.assertEqual(model.generate("Import the library", ["library.load"]), "import library")
                control = TogetherMatchedRAGModel("Qwen/Qwen3.5-9B")
                self.assertEqual(control.generate("Import the library", ["library.load"]), "import library")
                self.assertEqual(complete.call_count, 3)
                self.assertEqual(complete.call_args_list[1], complete.call_args_list[2])
                for call in complete.call_args_list:
                    self.assertEqual(call.kwargs["extra_body"], {"reasoning": {"enabled": False}})
                with self.assertRaisesRegex(RuntimeError, "returned no text"):
                    model.generate("Import the library", [])
