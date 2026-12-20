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
    const api = { async fetchApi() { return { ok: true, async json() { return { clips: {} }; } }; } };
    const code = fs.readFileSync(path.join(__dirname, "../web/smart_h3_chain_settings.js"), "utf8")
        .replace(/^import .*;\r?\n/gm, "");
    vm.runInNewContext(code, { app, api, console });
    extension.setup();
    class Node {
        constructor() {
            this.id = 1;
            this.widgets = Object.entries({ project_name: "Test", clip_index: 1, clip_name: "opening",
                seed: 123, mode: "regenerate", context_length: 39,
                anchor_clip: 1, action_revision: 0,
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
    await get("Rerun").callback(); await app.graphToPrompt();
    promptText = "user edited the retained prompt";
    const edit = await app.graphToPrompt();
    assert.equal(get("action_revision").value, 5);
    assert.equal(edit.output[1].inputs.mode, "rerun");
    await get("Continue").callback();
    assert.equal(get("clip_index").value, 2);
    await app.graphToPrompt(); await app.graphToPrompt();
    assert.equal(get("clip_index").value, 2);
    await get("Cut").callback();
    assert.equal(get("clip_index").value, 3);
    assert.equal(get("context_length").value, 0);
    assert.equal(get("anchor_clip").value, 3);
    await get("Rerun").callback();
    assert.equal(get("context_length").value, 0);
    await get("Continue").callback();
    assert.equal(get("context_length").value, 39);
    assert.equal(get("anchor_clip").value, 3);
    const fixedSeed = get("seed").value;
    for (const action of ["Regenerate", "Rerun", "Continue", "Cut"]) {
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
    console.log("PASS Unchanged queues cache, actions and LoRA edits refresh, save/display edits cache, seed modes and cuts");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
