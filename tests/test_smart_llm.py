from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from test_smart_h3_llm import _load, h3, llm


def inputs(**overrides):
    values = {key: spec[1]["default"] for key, spec in llm.SmartLLM.INPUT_TYPES()["required"].items()}
    values.update(overrides)
    return values


class SmartLLMTests(unittest.TestCase):
    def test_h3_temperature_controls_local_sampling_and_api_payload(self):
        schema = h3.SmartH3LLM.INPUT_TYPES()
        for removed in ("verbatim_dialogue", "find_replace", "generation_revision", "refresh_token"):
            self.assertNotIn(removed, schema["required"] | schema["optional"])
        self.assertEqual(schema["optional"]["temperature"][1]["default"], 0)
        processor = mock.Mock()
        processor.tokenizer.decode.return_value = "done"
        for temperature in (0, 0.7):
            model = mock.Mock()
            model.parameters.return_value = iter([torch.zeros(1)])
            model.generate.return_value = torch.tensor([[1, 2, 3]])
            with mock.patch.object(llm, "_prepare_processor_inputs", return_value={"input_ids": torch.tensor([[1, 2]])}), mock.patch.object(
                llm, "_generation_stopping_criteria", return_value=None,
            ), mock.patch.object(llm, "_throw_if_interrupted"):
                llm._generate_text(model, processor, "system", "request", 100, temperature=temperature)
            self.assertEqual(model.generate.call_args.kwargs["do_sample"], temperature > 0)
            if temperature > 0:
                self.assertEqual(model.generate.call_args.kwargs["temperature"], temperature)
            else:
                self.assertNotIn("temperature", model.generate.call_args.kwargs)
            response = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
            with mock.patch.object(llm.h3_api, "_request", return_value=response) as request:
                llm.h3_api.generate("http://test/v1", "model", "key", system_prompt="system", user_prompt="request",
                                    max_tokens=100, temperature=temperature)
            self.assertEqual(request.call_args.args[3]["temperature"], temperature)

    def test_clear_vram_before_reusing_local_llm(self):
        key = ("model", "sdpa", "cuda")
        cached = {"model": object(), "processor": object()}
        with (mock.patch.dict(llm._CACHE, {key: cached}, clear=True),
              mock.patch.object(llm, "_release_comfy_vram") as release):
            self.assertEqual(llm._load_model(*key), (cached["model"], cached["processor"]))
            release.assert_not_called()
            self.assertEqual(llm._load_model(*key, clear_vram_before_load=True),
                             (cached["model"], cached["processor"]))
            release.assert_called_once_with()

    def test_clear_vram_before_api_model_resolution(self):
        for module, node in ((llm, llm.SmartLLM), (h3, h3.SmartH3LLM)):
            args = {name: spec[1]["default"] for name, spec in node.INPUT_TYPES()["required"].items()}
            args.update(backend="API", clear_vram_before_load=True)
            with (self.subTest(node=node.DISPLAY_NAME),
                  mock.patch.object(module, "_release_comfy_vram") as release,
                  mock.patch.object(module.h3_api, "resolve_model") as resolve):
                node().run(**args, enabled=False)
                release.assert_not_called()
                resolve.assert_not_called()
                def resolve_after_cleanup(*args):
                    release.assert_called_once_with()
                    raise RuntimeError("stop after model resolution")
                resolve.side_effect = resolve_after_cleanup
                with self.assertRaisesRegex(RuntimeError, "stop after model resolution"):
                    node().run(**args)

    def test_disable_edit_and_regenerate(self):
        stubs = {name: mock.MagicMock() for name in
                 ("comfy", "comfy.sd", "comfy.utils", "folder_paths", "server")}
        with mock.patch.dict(sys.modules, stubs):
            lora = _load("SmartLora").SmartLora()

        generated = "  First shot.\nSecond shot.  "
        received = lora.apply_loras(prompt=generated, prompt_text="old draft")
        self.assertEqual(received["result"][2], generated)
        self.assertEqual(received["ui"]["prompt_text"], [generated])

        for node in (llm.SmartLLM, h3.SmartH3LLM):
            with self.subTest(node=node.DISPLAY_NAME):
                args = {name: spec[1]["default"] for name, spec in node.INPUT_TYPES()["required"].items()}
                changed = {**args, "prompt": "Edited request"} if node is h3.SmartH3LLM else {**args, "generation_revision": 1}
                self.assertNotEqual(node.IS_CHANGED(**args), node.IS_CHANGED(**changed))
                args.update(enabled=False, prompt_file="missing.md", find_replace="invalid")
                self.assertEqual(node.IS_CHANGED(**args), "disabled")
                outputs = node().run(**args)
                self.assertEqual(outputs, (None,) * len(node.RETURN_TYPES))
                for edit in (generated, "Edited\nshot.", ""):
                    self.assertEqual(lora.apply_loras(prompt=outputs[0], prompt_text=edit)[2], edit)

    def test_api_media_markdown_replacements_and_cleanup(self):
        events = []
        def generate(*args, **kwargs):
            events.append("generate")
            return "test1 test1"
        def unload(*args):
            events.append("unload")
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "guide.md").write_text("Extra guidance.", encoding="utf-8")
            waveform = torch.zeros(1, 1, 16000)
            args = inputs(backend="API", system_prompt="My system message.", prompt="My request.",
                          api_key="env:MY_KEY", max_tokens=0, prompt_folder=folder, prompt_file="guide.md",
                          find_replace="{test1},{hello}", unload_model=True,
                          image=torch.zeros(1, 600, 800, 3), image_2=torch.zeros(1, 2, 3, 3),
                          video=torch.zeros(129, 2, 3, 3),
                          audio={"waveform": waveform, "sample_rate": 16000})
            with (mock.patch.object(llm, "_load_model") as local,
                  mock.patch.object(llm.h3_api, "resolve_model", return_value=("http://test/v1", "chosen")) as resolve,
                  mock.patch.object(llm.h3_api, "generate", side_effect=generate) as request,
                  mock.patch.object(llm.h3_api, "unload", side_effect=unload) as cleanup):
                self.assertEqual(llm.SmartLLM().run(**args), ("hello hello",))
            local.assert_not_called()
            resolve.assert_called_once_with(args["api_url"], args["api_key"], "")
            self.assertEqual(events, ["generate", "unload"])
            cleanup.assert_called_once_with("http://test/v1", "chosen", "env:MY_KEY")
            kwargs = request.call_args.kwargs
            self.assertIn("My system message.", kwargs["system_prompt"])
            self.assertIn("Extra guidance.", kwargs["system_prompt"])
            self.assertEqual(kwargs["user_prompt"], "My request.")
            self.assertEqual(kwargs["max_tokens"], 0)
            self.assertEqual(len(kwargs["pil_images"]), 2)
            self.assertEqual([image.size for image in kwargs["pil_images"]], [(632, 474), (3, 2)])
            self.assertEqual(llm._comfy_image_to_pil(args["image"], 0).size, (800, 600))
            self.assertEqual(len(kwargs["pil_video"]), 129)
            self.assertIsNone(kwargs["video_fps"])
            self.assertEqual(tuple(kwargs["audio_waveform"].shape), (1, 16000))
            first = llm.SmartLLM.IS_CHANGED(**args)
            Path(folder, "guide.md").write_text("Edited guidance.", encoding="utf-8")
            self.assertNotEqual(first, llm.SmartLLM.IS_CHANGED(**args))
            self.assertNotEqual(llm.SmartLLM.IS_CHANGED(**args),
                                llm.SmartLLM.IS_CHANGED(**{**args, "find_replace": ""}))

    def test_local_path_preserves_user_prompts_and_unloads_on_failure(self):
        args = inputs(model_folder="model", system_prompt="system", prompt="request", unload_model=True)
        with (mock.patch.object(llm, "_validate_model_folder", return_value="model"),
              mock.patch.object(llm, "_load_model", return_value=("model_object", "processor")),
              mock.patch.object(llm, "_generate_text", return_value="result") as generate,
              mock.patch.object(llm, "_free_cache_entry") as cleanup,
              mock.patch.object(llm.h3_api, "resolve_model") as remote):
            self.assertEqual(llm.SmartLLM().run(**args), ("result",))
            self.assertEqual(generate.call_args.args, ("model_object", "processor"))
            self.assertEqual(generate.call_args.kwargs["system_prompt"], "system")
            self.assertEqual(generate.call_args.kwargs["user_prompt"], "request")
            cleanup.assert_called_once_with(("model", "sdpa", "cuda"))
            remote.assert_not_called()
            cleanup.reset_mock()
            generate.side_effect = RuntimeError("generation failed")
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                llm.SmartLLM().run(**args)
            cleanup.assert_called_once()

    def test_api_cleanup_failure_does_not_mask_generation_error(self):
        with (mock.patch.object(llm.h3_api, "resolve_model", return_value=("http://test/v1", "chosen")),
              mock.patch.object(llm.h3_api, "generate", side_effect=ValueError("generation failed")),
              mock.patch.object(llm.h3_api, "unload", side_effect=RuntimeError("unload failed")),
              self.assertLogs(llm.logger, level="ERROR")):
            with self.assertRaisesRegex(ValueError, "generation failed"):
                llm.SmartLLM().run(**inputs(backend="API", unload_model=True))

    def test_schema_and_invalid_replacements(self):
        schema = llm.SmartLLM.INPUT_TYPES()
        self.assertEqual(schema["required"]["api_model"][0], ["(Auto)"])
        self.assertEqual(list(schema["required"])[-1], "prompt")
        self.assertEqual(schema["required"]["max_tokens"][1]["min"], 0)
        self.assertIn("audio", schema["optional"])
        self.assertNotIn("max_video_frames", schema["required"])
        self.assertNotIn("video_fps", schema["required"])
        with mock.patch.object(llm.h3_api, "resolve_model") as resolve:
            with self.assertRaisesRegex(ValueError, "SmartLLM: find_replace line 1"):
                llm.SmartLLM().run(**inputs(backend="API", find_replace="invalid"))
            resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
