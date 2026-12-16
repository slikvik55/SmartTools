const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

test("manual Combine queues the saved project and updates the wired preview", async () => {
    const source = fs.readFileSync(path.join(__dirname, "../web/smart_h3_combine_now.js"), "utf8")
        .replace(/^import .*;\r?\n/gm, "");
    const nodes = new Map(), listeners = {}, alerts = [], requests = [];
    const graph = { getNodeById: id => nodes.get(String(id)) };
    class Combine {
        addWidget(_kind, _title, _value, callback) { return (this.button = { options: {}, callback }); }
        configure(info) { this.savedValues = info.widgets_values; }
    }
    const combine = new Combine();
    const saver = { graph, onExecuted(data) { this.currentVideo = data.ssv_gifs[0]; } };
    nodes.set("3", combine);
    nodes.set("4", saver);
    const node = (class_type, inputs = {}) => ({ class_type, inputs });
    const output = {
        1: node("KSampler"), 2: node("SmartH3MotionContextSaveLatent", { latent: ["1", 0] }),
        3: node("SmartH3CombineLatentsToVideo", {
            enabled: false, saved_latent_path: ["2", 0], video_vae: ["6", 0], audio_vae: ["7", 0],
            project_name: ["8", 0], save_reference_clip: ["2", 0],
        }),
        4: node("SmartSaveVideo", { video_path: ["3", 0], images: ["9", 0], original: ["9", 0],
            audio: ["9", 1], filename_prefix: ["10", 0], autosave: false }),
        5: node("SmartSaveVideo", { images: ["9", 0] }), 6: node("VAELoader"), 7: node("AudioVAELoader"),
        8: node("PrimitiveString", { value: "My Project" }), 9: node("VAEDecode", { samples: ["1", 0] }),
        10: node("PrimitiveString", { value: "video/final" }),
    };
    const snapshot = JSON.stringify(output);
    const app = { rootGraph: graph, graphToPrompt: async () => ({ workflow: { id: "test" }, output }),
        registerExtension: ext => ext.beforeRegisterNodeDef(Combine, { name: "SmartH3CombineLatentsToVideo" }) };
    const api = { clientId: "browser", addEventListener: (name, callback) => { listeners[name] = callback; },
        fetchApi: async (url, options) => {
            assert.equal(url, "/prompt");
            const body = JSON.parse(options.body);
            requests.push(body);
            return { ok: true, json: async () => ({ prompt_id: body.prompt_id, node_errors: {} }) };
        } };
    vm.runInNewContext(source, { app, api, crypto: require("node:crypto"), queueMicrotask, alert: msg => alerts.push(msg) });
    combine.onNodeCreated();
    const saved = { widgets_values: ["Project", 39, 39, "old/prefix", "yuv420p", 19, false, true, false, false, 0.7, false] };
    combine.configure(saved);
    assert.deepEqual(combine.savedValues, ["Project", 39, 39, "yuv420p", 19, false, true, false, 0.7, false]);
    await combine.button.callback();
    assert.deepEqual(alerts, []);
    const { prompt, prompt_id, client_id } = requests[0];
    assert.equal(client_id, "browser");
    assert.deepEqual(Object.keys(prompt), ["3", "4", "6", "7", "8", "10"]);
    assert.equal(prompt[3].inputs.saved_latent_path, "");
    assert.equal(prompt[3].inputs.enabled, true);
    assert.equal(prompt[3].inputs.save_reference_clip, false);
    assert.deepEqual(prompt[4].inputs, { video_path: ["3", 0], filename_prefix: ["10", 0], autosave: false });
    assert.equal(JSON.stringify(output), snapshot);
    const preview = { filename: "combined_00001.mp4", type: "temp" };
    const executed = { prompt_id, node: "4", output: { ssv_gifs: [preview] } };
    listeners.executed({ detail: { ...executed, prompt_id: "other" } });
    await Promise.resolve();
    assert.equal(saver.currentVideo, undefined);
    listeners.executed({ detail: executed });
    await Promise.resolve();
    assert.equal(saver.currentVideo, preview);
    listeners.execution_success({ detail: { prompt_id } });

    output[3].inputs.project_name = ["2", 0];
    await combine.button.callback();
    assert.match(alerts[0], /SmartH3MotionContextSaveLatent/);
    assert.equal(requests.length, 1);
});
