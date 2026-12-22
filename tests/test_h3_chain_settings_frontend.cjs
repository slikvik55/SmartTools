const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function main() {
    let extension;
    let node;
    let strength = 1;
    let filename = "film";
    let promptText = "editable prompt";
    const app = {
        registerExtension(value) { extension = value; },
        graph: { getNodeById(id) { return id === 1 ? node : undefined; } },
        async graphToPrompt() {
            const inputs = Object.fromEntries(node.widgets.filter(w => w.type !== "button").map(w => [w.name, w.value]));
            return { output: {
                1: { class_type: "SmartH3ChainSettings", inputs },
                2: { class_type: "SmartH3LLM", inputs: { enabled: ["1", 0] } },
                3: { class_type: "SmartLora", inputs: { prompt: ["2", 0], prompt_text: promptText, strength } },
                4: { class_type: "SmartSaveVideo", inputs: { filename_prefix: filename } },
                5: { class_type: "SmartH3ProjectContinuation", inputs: { chain_settings: ["1", 7] } },
            } };
        },
        extensionManager: { toast: { add(value) { throw new Error(value.detail); } } },
    };
    const listeners = new Map();
    let nextJob = 0;
    let promptBeforeResponse = false;
    const emit = (name, id, detail = {}) => listeners.get(name)({ detail: { prompt_id: id, ...detail } });
    const deliver = (id, nodeId = "3", text = "generated prompt") => {
        promptText = text;
        emit("executed", id, { node: nodeId, output: { prompt_text: [text] } });
    };
    const api = {
        addEventListener(name, listener) { listeners.set(name, listener); },
        async queuePrompt() {
            const prompt_id = String(++nextJob);
            if (promptBeforeResponse) { deliver(prompt_id); emit("execution_interrupted", prompt_id); }
            return { prompt_id };
        },
        async fetchApi() { return { ok: true, async json() { return { clips: {} }; } }; },
    };
    const code = fs.readFileSync(path.join(__dirname, "../web/smart_h3_chain_settings.js"), "utf8")
        .replace(/^import .*;\r?\n/gm, "");
    vm.runInNewContext(code, { app, api, console });
    extension.setup();
    class Node {
        constructor() {
            this.id = 1;
            this.widgets = Object.entries({ project_name: "Test", clip_index: 1, clip_name: "opening",
                seed: 123, mode: "regenerate", context_length: 39,
                anchor_clip: 1, action_revision: 0, use_llm: true,
            }).map(([name, value]) => ({ name, value }));
        }
        addWidget(type, name, value, callback) { this.widgets.push({ type, name, value, callback }); }
    }
    extension.beforeRegisterNodeDef(Node, { name: "SmartH3ChainSettings" });
    node = new Node(); node.onNodeCreated();
    node.outputs = Array.from({ length: 8 }, (_, index) => ({ name: String(index) }));
    node.removeOutput = index => node.outputs.splice(index, 1);
    node.onConfigure();
    assert.equal(node.outputs.length, 6, "Old settings-bundle output must be removed on load");
    class OldContinuation {
        constructor() { this.inputs = [{ name: "project_name" }, { name: "chain_settings" }]; }
        removeInput(index) { this.inputs.splice(index, 1); }
    }
    extension.beforeRegisterNodeDef(OldContinuation, { name: "SmartH3ProjectContinuation" });
    const old = new OldContinuation(); old.onConfigure();
    assert.equal(old.inputs.length, 1);
    assert.equal(old.inputs[0].name, "project_name");
    const get = name => node.widgets.find(w => w.name === name);
    assert.equal(get("mode").type, "hidden");
    assert.equal(get("mode").computeSize()[1], -4);
    assert.equal(get("Load saved clip settings"), undefined);
    const first = await app.graphToPrompt();
    const second = await app.graphToPrompt();
    assert.equal(JSON.stringify(first.output), JSON.stringify(second.output), "Unchanged queues must have identical cache inputs");
    assert.equal(second.output[5].inputs.chain_settings, undefined);
    filename = "another filename";
    await app.graphToPrompt();
    assert.equal(get("action_revision").value, 1);
    promptText = "LLM wrote its generated result into Smart LoRA";
    await app.graphToPrompt();
    assert.equal(get("action_revision").value, 1, "Generated prompt display must not cause another render");
    strength = .5;
    await app.graphToPrompt();
    assert.equal(get("action_revision").value, 2);
    await app.graphToPrompt();
    assert.equal(get("action_revision").value, 2);
    await get("Regenerate").callback(); await app.graphToPrompt();
    assert.equal(get("action_revision").value, 3);
    const job = await api.queuePrompt(0, await app.graphToPrompt());
    deliver(job.prompt_id);
    assert.equal(get("mode").value, "rerun", "Receiving the prompt resets the flag before sampling completes");
    emit("execution_interrupted", job.prompt_id);
    assert.equal(get("mode").value, "rerun");
    promptText = "user edited the retained prompt";
    const edit = await app.graphToPrompt();
    assert.equal(get("action_revision").value, 4);
    assert.equal(edit.output[1].inputs.mode, "rerun");
    await get("Continue").callback();
    assert.equal(get("clip_index").value, 2);
    await app.graphToPrompt(); await app.graphToPrompt();
    assert.equal(get("clip_index").value, 2);
    await get("Cut").callback();
    assert.equal(get("clip_index").value, 3);
    assert.equal(get("context_length").value, 0);
    assert.equal(get("anchor_clip").value, 3);
    const cutJob = await api.queuePrompt(0, await app.graphToPrompt());
    deliver(cutJob.prompt_id);
    emit("execution_success", cutJob.prompt_id);
    assert.equal(get("mode").value, "rerun");
    assert.equal(get("context_length").value, 0);
    await get("Continue").callback();
    assert.equal(get("context_length").value, 39);
    assert.equal(get("anchor_clip").value, 3);
    const fixedSeed = get("seed").value;
    for (const action of ["Regenerate", "Continue", "Cut"]) {
        await get(action).callback();
        await app.graphToPrompt();
        assert.equal(get("seed").value, fixedSeed);
    }
    get("New Seed").callback();
    assert.notEqual(get("seed").value, fixedSeed);
    const newSeed = get("seed").value;
    const randomRun = await app.graphToPrompt();
    const cachedRun = await app.graphToPrompt();
    assert.equal(JSON.stringify(randomRun.output), JSON.stringify(cachedRun.output));
    assert.equal(randomRun.output[2].inputs.refresh_token, undefined);
    assert.equal(randomRun.output[2].inputs.generation_revision, undefined);
    await get("Previous Seed").callback();
    assert.equal(get("seed").value, fixedSeed);
    node.onExecuted({ controls: [{ project_name: "Test", clip_index: get("clip_index").value, seed: newSeed, previous_seed: fixedSeed }] });
    get("seed").value = newSeed;
    await get("Previous Seed").callback();
    assert.equal(get("seed").value, fixedSeed);
    node.onConfigure({ widgets_values: ["Test", 2, "car", "random", 987, "rerun", 39, 1, 5] });
    assert.equal(get("seed").value, 987);
    assert.equal(get("mode").value, "rerun");
    assert.equal(get("action_revision").value, 5);
    api.fetchApi = async () => ({ ok: true, async json() { return { clips: {
        3: { clip_name: "gets in car", seed: 321, context_length: 0, anchor_clip: 3 },
    } }; } });
    get("clip_index").value = 3;
    await get("clip_index").callback();
    assert.equal(get("clip_name").value, "gets in car");
    assert.equal(get("context_length").value, 0);
    assert.equal(get("anchor_clip").value, 3);
    assert.equal(get("Rerun"), undefined);
    // Failure leaves the requested LLM run armed for a retry.
    for (const event of ["execution_error", "execution_interrupted"]) {
        await get("Regenerate").callback();
        const failed = await api.queuePrompt(0, await app.graphToPrompt());
        emit(event, failed.prompt_id);
        assert.equal(get("mode").value, "regenerate");
    }
    // An older completed render must not cancel a newly chosen action.
    const oldJob = await api.queuePrompt(0, await app.graphToPrompt());
    await get("Continue").callback();
    const nextIndex = get("clip_index").value;
    deliver(oldJob.prompt_id);
    emit("execution_success", oldJob.prompt_id);
    assert.equal(get("mode").value, "continue");
    const continued = await api.queuePrompt(0, await app.graphToPrompt());
    deliver(continued.prompt_id);
    emit("execution_success", continued.prompt_id);
    assert.equal(get("mode").value, "rerun");
    assert.equal(get("clip_index").value, nextIndex);
    strength = .25;
    const tweak = await app.graphToPrompt();
    assert.equal(tweak.output[1].inputs.mode, "rerun");
    assert.equal(tweak.output[1].inputs.clip_index, nextIndex);
    // Preview-only jobs cannot consume an armed LLM request.
    await get("Regenerate").callback();
    const preview = await api.queuePrompt(0, { output: { 4: { class_type: "SmartSaveVideo", inputs: {} } } });
    emit("execution_success", preview.prompt_id);
    assert.equal(get("mode").value, "regenerate");
    // Prompt delivery can precede the HTTP queue response and later interruption.
    promptBeforeResponse = true;
    await api.queuePrompt(0, await app.graphToPrompt());
    assert.equal(get("mode").value, "rerun");
    promptBeforeResponse = false;
    await get("Regenerate").callback();
    const noPrompt = await api.queuePrompt(0, await app.graphToPrompt());
    emit("execution_success", noPrompt.prompt_id);
    assert.equal(get("mode").value, "regenerate", "Success without a delivered prompt must not consume the request");
    const unrelated = await api.queuePrompt(0, await app.graphToPrompt());
    deliver(unrelated.prompt_id, "999", "unrelated");
    assert.equal(get("mode").value, "regenerate");
    deliver(unrelated.prompt_id, "3", "");
    assert.equal(get("mode").value, "regenerate");
    deliver(unrelated.prompt_id);
    emit("execution_error", unrelated.prompt_id);
    assert.equal(get("mode").value, "rerun", "A video failure after prompt delivery keeps the LLM disabled");
    get("use_llm").value = false;
    for (const action of ["Regenerate", "Continue", "Cut"]) {
        await get(action).callback();
        const manual = await app.graphToPrompt();
        assert.equal(manual.output[1].inputs.use_llm, false);
        const manualJob = await api.queuePrompt(0, manual);
        deliver(manualJob.prompt_id);
        assert.notEqual(get("mode").value, "rerun", "A manual request must not be registered as an LLM job");
        emit("execution_success", manualJob.prompt_id);
    }
    assert.equal(get("use_llm").value, false);
    const saved = { widgets_values: node.widgets.filter(item => item.type !== "button").map(item => item.value) };
    node.onSerialize(saved);
    const restored = new Node(); restored.onNodeCreated(); restored.onConfigure(saved);
    assert.equal(restored.widgets.find(item => item.name === "use_llm").value, false);
    console.log("PASS Manual prompt policy, reset on Smart LoRA delivery, cancellation/retry, queued action isolation, fixed seeds and migration");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
