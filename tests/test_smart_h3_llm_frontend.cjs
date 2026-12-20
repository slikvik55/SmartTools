const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function main() {
    let extension;
    let files = ["None", "guide.md"];
    let models = ["first-model", "second-model"];
    let modelError = null;
    const requests = [];
    const app = { registerExtension(value) { extension = value; }, graph: { setDirtyCanvas() {} } };
    const api = { async fetchApi(url, options) {
        requests.push(url);
        if (url.endsWith("/api_models")) {
            const body = JSON.parse(options.body);
            assert.equal(body.api_url, "http://localhost:8888/v1");
            assert.equal(body.api_key, "env:TEST_KEY");
            assert.equal(options.method, "POST");
            assert(!url.includes("TEST_KEY"));
            return { ok: !modelError, async json() { return modelError ? { error: modelError } : { models }; } };
        }
        return { ok: true, async json() { return { files }; } };
    } };
    const source = fs.readFileSync(path.join(__dirname, "../web/smart_h3_llm.js"), "utf8")
        .replace(/^import .*;\r?\n/gm, "");
    vm.runInNewContext(source, { app, api, URLSearchParams, console });
    const names = ["model_folder", "backend", "api_url", "api_model", "api_key", "prompt_folder",
        "prompt_file", "skill", "base_workflow", "ref_image_1_role", "ref_image_2_role",
        "ref_image_3_role", "ref_image_4_role", "ref_video_role", "prompt", "verbatim_dialogue",
        "video_duration", "visual_style", "shot_count", "audio_usage", "max_tokens",
        "attn_implementation", "unload_model", "device_placement", "enable_thinking"];
    class Node {
        constructor() {
            this.widgets = ["enabled", "clear_vram_before_load", "megapixels", "temperature", ...names.filter(name => !["prompt", "verbatim_dialogue"].includes(name)), "max_frames", "prompt"]
                .map(name => name === "api_model"
                    ? { name, value: "(Auto)", options: { values: ["(Auto)"] } }
                    : { name, value: "", options: {} });
            this.inputs = [{ name: "image_1", link: 44 }, { name: "generation_revision" }, { name: "find_replace" }, { name: "verbatim_dialogue" }];
            this.onNodeCreated();
        }
        removeInput(index) { this.inputs.splice(index, 1); }
        addWidget(type, name, value, callback, options) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        }
    }
    await extension.beforeRegisterNodeDef(Node, { name: "SmartH3LLM" });
    const node = new Node();
    const widget = name => node.widgets.find(w => w.name === name);
    const old = ["C:/model", "ref2VA", "FL2VA", "First frame", "Last frame", "Auto from prompt",
        "Subject/reference", "Video editing", "my prompt", "my dialogue", 12, "Cinematic", 2,
        "Ignore", 4096, "sdpa", false, 30, 32, "cuda", false];
    node.onConfigure({ widgets_values: old });
    assert.deepEqual(node.inputs.map(input => input.name), ["image_1"]);
    assert.equal(node.inputs[0].link, 44);
    await node.refreshPromptFiles();
    assert.equal(widget("skill").value, "ref2VA");
    assert(widget("prompt").value.includes("my prompt"));
    assert(widget("prompt").value.includes("my dialogue"));
    assert.equal(widget("device_placement").value, "cuda");
    assert.equal(widget("backend").value, "Local model");
    assert.equal(widget("find_replace"), undefined);
    assert.equal(widget("verbatim_dialogue"), undefined);
    assert.equal(widget("generation_revision"), undefined);
    assert.equal(widget("temperature").value, 0);
    assert.equal(node.widgets.at(-1).name, "prompt");
    assert.equal(widget("enabled").value, true);
    assert.equal(widget("clear_vram_before_load").value, false);
    assert.equal(node.widgets.indexOf(widget("clear_vram_before_load")) + 1, node.widgets.indexOf(widget("unload_model")));
    widget("clear_vram_before_load").value = true;
    assert.equal(widget("refresh_token"), undefined);
    assert.equal(widget("max_frames").value, 0);
    assert.equal(widget("megapixels").value, 0.3);
    widget("megapixels").value = 0.15;
    widget("max_frames").value = 8;

    widget("enabled").value = false;
    widget("temperature").value = 0.7;
    const saved = { widgets_values: node.widgets.map(w => w.options.serialize === false ? null : w.value) };
    node.onSerialize(saved);
    const restored = new Node();
    restored.onConfigure(saved);
    assert.equal(restored.widgets.find(w => w.name === "max_frames").value, 8);
    assert.equal(restored.widgets.find(w => w.name === "megapixels").value, 0.15);
    assert.equal(restored.widgets.find(w => w.name === "temperature").value, 0.7);
    assert(restored.widgets.find(w => w.name === "prompt").value.includes("my dialogue"));
    assert.equal(restored.widgets.find(w => w.name === "enabled").value, false);
    assert.equal(restored.widgets.find(w => w.name === "clear_vram_before_load").value, true);
    assert.equal(restored.widgets.at(-1).name, "prompt");
    widget("prompt_folder").value = "C:/my guides";
    await widget("prompt_folder").callback("C:/my guides");
    await node.refreshPromptFiles();
    assert(requests.at(-1).includes("folder=C%3A%2Fmy+guides"));
    assert.equal(widget("prompt_file").options.values[1], "guide.md");
    widget("prompt_file").value = "guide.md";
    node.onConfigure({ widgets_values: names.map(name => widget(name)?.value ?? "") });
    await node.refreshPromptFiles();
    assert.equal(widget("prompt_file").value, "guide.md");
    files = ["None", "new.md"];
    await node.refreshPromptFiles();
    assert.equal(widget("prompt_file").value, "None");
    assert.equal(widget("Refresh Markdown files").options.serialize, false);
    widget("api_url").value = "http://localhost:8888/v1";
    widget("api_key").value = "env:TEST_KEY";
    await widget("Fetch API models").callback();
    assert.equal(widget("API model list"), undefined);
    const modelList = widget("api_model");
    assert.deepEqual(Array.from(modelList.options.values), ["(Auto)", ...models]);
    modelList.value = "second-model";
    modelList.callback(modelList.value);
    assert.equal(widget("api_model").value, "second-model");
    assert.equal(modelList.value, "second-model");
    node.onConfigure({ widgets_values: names.map(name => widget(name)?.value ?? "") });
    assert.equal(modelList.value, "second-model");
    modelError = "Wrong key";
    await node.fetchApiModels();
    assert.equal(node.apiModelsError, "Wrong key");
    assert.equal(widget("api_model").value, "second-model");
    modelError = null;
    models = [];
    await node.fetchApiModels();
    assert.equal(modelList.value, "second-model");
    modelList.value = "(Auto)";
    modelList.callback(modelList.value);
    assert.equal(widget("api_model").value, "(Auto)");
    assert.notEqual(modelList.options.serialize, false);
    assert.equal(widget("Fetch API models").options.serialize, false);
    class SmartNode {
        constructor() {
            this.widgets = ["enabled", "clear_vram_before_load", "generation_revision", "model_folder", "backend", "api_url", "api_model", "api_key",
                "prompt_folder", "prompt_file", "system_prompt", "max_tokens", "attn_implementation",
                "unload_model", "device_placement", "enable_thinking", "find_replace", "prompt"]
                .map(name => ({ name, value: "", options: {} }));
            this.onNodeCreated();
        }
    }
    SmartNode.prototype.addWidget = Node.prototype.addWidget;
    await extension.beforeRegisterNodeDef(SmartNode, { name: "SmartLLM" });
    const smart = new SmartNode();
    const sw = name => smart.widgets.find(w => w.name === name);
    smart.onConfigure({ widgets_values: ["C:/local-model", "original system", "original prompt",
        1024, "eager", true, 24, 48, "auto", true] });
    assert.equal(sw("system_prompt").value, "original system");
    assert.equal(sw("prompt").value, "original prompt");
    assert.equal(sw("max_tokens").value, 1024);
    assert.equal(sw("unload_model").value, true);
    assert.equal(sw("device_placement").value, "auto");
    assert.equal(sw("backend").value, "Local model");
    assert.equal(smart.widgets.at(-1).name, "prompt");
    sw("api_key").value = "env:TEST_KEY";
    models = ["smart-model"];
    await sw("Fetch API models").callback();
    assert.equal(sw("API model list"), undefined);
    assert.deepEqual(Array.from(sw("api_model").options.values), ["(Auto)", "smart-model"]);
    sw("api_model").value = "smart-model";
    sw("api_model").callback("smart-model");
    assert.equal(sw("api_model").value, "smart-model");
    sw("find_replace").value = "{one},{two}";
    const smartSaved = { widgets_values: smart.widgets.map(w => w.options.serialize === false ? null : w.value) };
    smart.onSerialize(smartSaved);
    const smartRestored = new SmartNode();
    smartRestored.onConfigure(smartSaved);
    assert.equal(smartRestored.widgets.find(w => w.name === "find_replace").value, "{one},{two}");
    assert.equal(smartRestored.widgets.find(w => w.name === "api_model").value, "smart-model");
    assert.equal(smartRestored.widgets.find(w => w.name === "prompt").value, "original prompt");
    assert.equal(smartRestored.widgets.at(-1).name, "prompt");
    console.log("H3 frontend: migration, Markdown refresh, API model fetch/selection/restore/errors passed.");
    console.log("Smart LLM frontend: legacy migration, model selection and saved layout passed.");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
