from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import types
import unittest
import urllib.error
import wave
from pathlib import Path
from unittest import mock

import torch

from test_smart_h3_llm import h3, llm

api = h3.h3_api
files = sys.modules[h3.read_prompt_file.__module__]


def node_args(**overrides):
    args = {name: spec[1]["default"] for name, spec in h3.SmartH3LLM.INPUT_TYPES()["required"].items()}
    args.update(overrides)
    return args


VALID = ("integrated_multimodal_description: [Shot 1] A static shot.\n\n"
         "overall_soundscape: Quiet room tone.\n\nnon_diegetic_music: N/A")


class ConnectionTests(unittest.TestCase):
    def test_system_prompt_file_edits_reach_all_passes(self):
        config_module = sys.modules[h3.read_system_prompts.__module__]
        config = json.loads(config_module._STYLES_PATH.read_text(encoding="utf-8"))
        args = node_args(backend="API")
        original_key = h3.SmartH3LLM.IS_CHANGED(**args)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "config.json")
            config["system_prompts"].update(analysis=["Observe", "Listen"], generation="Write",
                                             base="Workflow {workflow}", repair="Fix errors")
            path.write_text(json.dumps(config), encoding="utf-8")
            with (mock.patch.object(config_module, "_STYLES_PATH", path),
                  mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "chosen")),
                  mock.patch.object(api, "generate", side_effect=["notes", "bad draft", VALID]) as generate):
                self.assertNotEqual(original_key, h3.SmartH3LLM.IS_CHANGED(**args))
                h3.SmartH3LLM().run(**args)
                self.assertEqual([call.kwargs["system_prompt"] for call in generate.call_args_list],
                                 ["Observe\nListen", "Write\n\nWorkflow T2VA",
                                  "Write\n\nWorkflow T2VA\n\nFix errors"])

    def test_final_replacements_are_literal_ordered_and_allow_deletion(self):
        pairs = h3._parse_output_replacements("{test1},{hello}\r\n\n{hello},{a,b}\n{delete},{}")
        self.assertEqual(h3._apply_output_replacements("test1 test1 Test1 delete", pairs), "a,b a,b Test1 ")
        for rules in ("test1,hello", "{},{hello}", "{test1},{hello}\ninvalid"):
            with self.subTest(rules=rules), self.assertRaisesRegex(ValueError, "find_replace line"):
                h3._parse_output_replacements(rules)

    def test_replacements_apply_after_validation_without_changing_analysis(self):
        args = node_args(backend="API", find_replace="{overall_soundscape:},{audio:}\n{static shot},{moving shot}")
        with (mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "chosen")),
              mock.patch.object(api, "generate", side_effect=["Analysis of a static shot.", VALID]) as generate):
            output, analysis = h3.SmartH3LLM().run(**args)
        self.assertIn("audio: Quiet room tone.", output)
        self.assertIn("moving shot", output)
        self.assertEqual(analysis, "Analysis of a static shot.")
        self.assertEqual(generate.call_count, 2)
        self.assertNotEqual(h3.SmartH3LLM.IS_CHANGED(**args),
                            h3.SmartH3LLM.IS_CHANGED(**{**args, "find_replace": ""}))
        with mock.patch.object(api, "resolve_model") as resolve:
            with self.assertRaisesRegex(ValueError, "find_replace line 1"):
                h3.SmartH3LLM().run(**{**args, "find_replace": "invalid"})
            resolve.assert_not_called()

    def test_http_error_exposes_reason_without_key_prompt_or_validation_input(self):
        secret = "private-api-key"
        prompt = "A private description of the requested scene."
        body = {"error": {"message": f"Model cannot read images. Key {secret}; prompt {prompt}"}}
        error = urllib.error.HTTPError("http://test/v1/chat/completions", 400, "Bad Request", {},
                                       io.BytesIO(json.dumps(body).encode()))
        with mock.patch.object(api.urllib.request, "urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "Model cannot read images") as caught:
                api._request("http://test/v1", "/chat/completions", secret,
                             {"messages": [{"content": [{"type": "text", "text": prompt}]}]})
        self.assertNotIn(secret, str(caught.exception))
        self.assertNotIn(prompt, str(caught.exception))
        for body, expected in (({"detail": [{"msg": "Invalid content type", "input": "private"}]}, "Invalid content type"),
                               (b"<html>proxy error with private text</html>", "no structured error detail")):
            encoded = body if isinstance(body, bytes) else json.dumps(body).encode()
            error = urllib.error.HTTPError("http://test/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(encoded))
            with mock.patch.object(api.urllib.request, "urlopen", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, expected) as caught:
                    api._request("http://test/v1", "/chat/completions", "")
            self.assertNotIn("private", str(caught.exception))

    def test_model_list_normalizes_ids_and_rejects_invalid_response(self):
        with mock.patch.object(api, "_request", return_value={"data": [
            {"id": "first"}, {"id": "second"}, {"id": "first"}, {"id": None}, {},
        ]}) as send:
            self.assertEqual(api.list_models("http://test/proxy/v1", "key"), ["first", "second"])
            send.assert_called_once_with("http://test/proxy/v1", "/models", "key", timeout=30)
        with mock.patch.object(api, "_request", return_value={"models": []}):
            with self.assertRaisesRegex(RuntimeError, "invalid model list"):
                api.list_models("http://test", "")

    def test_unload_uses_resident_checkpoint_and_verifies_absence(self):
        checkpoint = r"C:\APPS\AI\Models\LLM\owner\chosen"
        loaded = {"loaded": [checkpoint], "active_model": "chosen:NVFP4",
                  "model_identifier": checkpoint, "serving": ["owner/chosen:NVFP4"],
                  "serving_checkpoints": [checkpoint]}
        empty = {"loaded": [], "active_model": None, "model_identifier": None}
        with mock.patch.object(api, "_request", side_effect=[loaded, {"status": "unloaded"}, empty]) as send:
            api.unload("http://test/proxy/v1", "owner/chosen", "key")
            self.assertEqual(send.call_args_list, [
                mock.call("http://test/proxy", "/api/inference/status", "key", timeout=30),
                mock.call("http://test/proxy", "/api/inference/unload", "key",
                          {"model_path": checkpoint, "force_cancel_active": False}),
                mock.call("http://test/proxy", "/api/inference/status", "key", timeout=30),
            ])
        with mock.patch.object(api, "_request", side_effect=[loaded, {"status": "unloaded"}, loaded]):
            with self.assertRaisesRegex(RuntimeError, "still resident"):
                api.unload("http://test/v1", "owner/chosen", "key")
        for result in ({}, {"status": "loaded"}, {"_deferred_error": {"status_code": 409}}):
            with self.subTest(result=result), mock.patch.object(api, "_request", side_effect=[loaded, result]):
                with self.assertRaisesRegex(RuntimeError, "API model unload failed"):
                    api.unload("http://test/v1", "owner/chosen", "key")
        # Older status APIs omit serving/checkpoint arrays. Match the owner/model
        # suffix of the local path rather than passing the unrecognized repo ID.
        older = {"loaded": [checkpoint], "model_identifier": checkpoint}
        self.assertEqual(api._resident_targets(older, "owner/chosen"), [checkpoint])

    def test_unload_refuses_wrong_or_ambiguous_models_and_handles_already_absent(self):
        unrelated = {"loaded": ["other/model"], "model_identifier": "other/model"}
        ambiguous = {"loaded": ["one", "two"], "serving": ["owner/chosen:Q4", "owner/chosen:Q8"],
                     "serving_checkpoints": ["one", "two"]}
        for status in (unrelated, ambiguous, {}):
            with self.subTest(status=status), mock.patch.object(api, "_request", return_value=status) as send:
                with self.assertRaises(RuntimeError):
                    api.unload("http://test/v1", "owner/chosen", "key")
                self.assertEqual(send.call_count, 1)  # No unload mutation.
        self.assertEqual(api._resident_targets(ambiguous, "owner/chosen:Q4"), ["one"])
        with mock.patch.object(api, "_request", return_value={"loaded": [], "active_model": None}) as send:
            api.unload("http://test/v1", "owner/chosen", "key")
            self.assertEqual(send.call_count, 1)

    def test_pipeline_unloads_after_all_passes_and_preserves_primary_failure(self):
        events = []
        def generate(*args, **kwargs):
            events.append("generate")
            return "No references." if len(events) == 1 else VALID
        def unload(*args):
            events.append("unload")
        with (mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "chosen")),
              mock.patch.object(api, "generate", side_effect=generate),
              mock.patch.object(api, "unload", side_effect=unload) as cleanup):
            h3.SmartH3LLM().run(**node_args(backend="API", api_key="key", unload_model=True))
            cleanup.assert_called_once_with("http://test/v1", "chosen", "key")
        self.assertEqual(events, ["generate", "generate", "unload"])
        with (mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "chosen")),
              mock.patch.object(api, "generate", side_effect=ValueError("generation failed")),
              mock.patch.object(api, "unload", side_effect=RuntimeError("unload failed")) as cleanup,
              self.assertLogs(h3.logger, level="ERROR")):
            with self.assertRaisesRegex(ValueError, "generation failed"):
                h3.SmartH3LLM().run(**node_args(backend="API", unload_model=True))
            cleanup.assert_called_once()

    def test_successful_generation_reports_unload_failure(self):
        with (mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "chosen")),
              mock.patch.object(api, "generate", side_effect=["No references.", VALID]),
              mock.patch.object(api, "unload", side_effect=RuntimeError("unload failed"))):
            with self.assertRaisesRegex(RuntimeError, "unload failed"):
                h3.SmartH3LLM().run(**node_args(backend="API", unload_model=True))

    def test_api_pipeline_bypasses_local_model_and_preserves_all_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "guide.md").write_text("Use warm lighting.", encoding="utf-8")
            args = node_args(backend="API", max_tokens=0, prompt_folder=folder,
                             prompt_file="guide.md", video=torch.zeros(129, 2, 3, 3))
            with (mock.patch.object(h3, "_load_model") as local,
                  mock.patch.object(api, "resolve_model", return_value=("http://test/v1", "test")),
                  mock.patch.object(api, "generate", side_effect=[
                      "VIDEO\nA static scene.", "integrated_multimodal_description: [Shot 1] A scene.", VALID,
                  ]) as generate):
                output, _ = h3.SmartH3LLM().run(**args)
            local.assert_not_called()
            self.assertEqual(output, VALID)
            self.assertEqual(len(generate.call_args_list[0].kwargs["pil_video"]), 129)
            for call in generate.call_args_list:
                self.assertEqual(call.kwargs["max_tokens"], 0)
                self.assertIn("Use warm lighting.", call.kwargs["system_prompt"])
            self.assertEqual(len(generate.call_args_list), 3)
            self.assertNotIn("pil_video", generate.call_args_list[-1].kwargs)

    def test_markdown_discovery_scope_and_content_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "Guide.MD")
            path.write_text("First", encoding="utf-8-sig")
            Path(folder, "ignored.txt").write_text("ignored")
            self.assertEqual(files.list_prompt_files(folder), ["None", "Guide.MD"])
            args = node_args(prompt_folder=folder, prompt_file="Guide.MD")
            first = h3.SmartH3LLM.IS_CHANGED(**args)
            path.write_text("Other", encoding="utf-8")
            self.assertNotEqual(first, h3.SmartH3LLM.IS_CHANGED(**args))
            with self.assertRaises(ValueError):
                files.read_prompt_file(folder, "../outside.md")
            with self.assertRaises(ValueError):
                files.read_prompt_file(folder, "missing.md")

    def test_api_transport_media_and_zero_token_limit(self):
        image = h3._comfy_image_to_pil(torch.zeros(1, 2, 3, 3))
        response = mock.MagicMock()
        response.__enter__.return_value = io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "result"}, "finish_reason": "stop"}]
        }).encode())
        with mock.patch.object(api.urllib.request, "urlopen", return_value=response) as send:
            result = api.generate("http://test/v1", "model", "key", system_prompt="system",
                                  user_prompt="intent", max_tokens=0, pil_images=[image],
                                  pil_video=[image, image], audio_waveform=torch.zeros(1, 16000))
        self.assertEqual(result, "result")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "http://test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer key")
        payload = json.loads(request.data)
        self.assertNotIn("max_tokens", payload)
        content = payload["messages"][1]["content"]
        self.assertEqual(sum(part["type"] == "image_url" for part in content), 3)
        audio = next(part["input_audio"] for part in content if part["type"] == "input_audio")
        with wave.open(io.BytesIO(base64.b64decode(audio["data"]))) as wav:
            self.assertEqual(wav.getframerate(), 16000)
            self.assertEqual(wav.getnframes(), 16000)

    def test_model_discovery_and_truncation_errors(self):
        with mock.patch.object(api, "_request", return_value={"data": [{"id": "loaded"}]}):
            self.assertEqual(api.resolve_model("http://test", "", ""), ("http://test/v1", "loaded"))
        with mock.patch.object(api, "_request", return_value={"data": []}):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                api.resolve_model("http://test/v1", "", "")
        with mock.patch.object(api, "_request", return_value={"choices": [
            {"message": {"content": "partial"}, "finish_reason": "length"}
        ]}) as send:
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                api.generate("http://test/v1", "model", "", system_prompt="s", user_prompt="u", max_tokens=12)
            self.assertEqual(send.call_args.args[3]["max_tokens"], 12)

    def test_local_unlimited_overrides_default_hf_budget(self):
        model = types.SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
        model.generate = mock.Mock(return_value=torch.tensor([[0, 4, 5]]))
        processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(decode=lambda *a, **k: "result"))
        with (mock.patch.object(llm, "_prepare_processor_inputs", return_value={"input_ids": torch.tensor([[0]])}),
              mock.patch.object(llm, "_generation_stopping_criteria", return_value=None)):
            llm._generate_text(model, processor, "system", "user", 0)
        self.assertIsNone(model.generate.call_args.kwargs["max_new_tokens"])
        self.assertEqual(model.generate.call_args.kwargs["max_length"], sys.maxsize)

    def test_no_video_timing_is_invented_and_sampling_is_disabled(self):
        processor = mock.Mock()
        processor.apply_chat_template.return_value = "chat"
        llm._prepare_processor_inputs(processor, "system", "user", [], pil_video=[object()], video_fps=None)
        video = processor.apply_chat_template.call_args.args[0][1]["content"][0]
        self.assertNotIn("fps", video)
        self.assertNotIn("video_metadata", processor.call_args.kwargs)
        self.assertEqual(processor.call_args.kwargs["videos_kwargs"], {"do_sample_frames": False})
        required = h3.SmartH3LLM.INPUT_TYPES()["required"]
        self.assertNotIn("video_fps", required)
        self.assertNotIn("max_video_frames", required)


if __name__ == "__main__":
    unittest.main()
