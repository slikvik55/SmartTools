import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const COMBINE = "SmartH3CombineLatentsToVideo";
const SAVE_VIDEO = "SmartSaveVideo";

// Serialized execution IDs may include the path through one or more subgraphs.
function graphNode(graph, id) {
    let node;
    for (const part of String(id).split(":")) {
        node = graph?.getNodeById(part) ?? graph?.getNodeById(Number(part));
        graph = node?.subgraph;
    }
    return node;
}

function manualPrompt(serialized, id, graph) {
    const output = {};
    const source = serialized[id];
    output[id] = { ...source, inputs: { ...source.inputs, enabled: true, saved_latent_path: "", save_reference_clip: false } };
    const previews = new Map();
    for (const [key, node] of Object.entries(serialized)) {
        const path = node.inputs.video_path;
        if (node.class_type !== SAVE_VIDEO || !Array.isArray(path) || String(path[0]) !== id || path[1] !== 0) continue;
        // Only the encoded-file and destination settings are needed. Restore
        // literal defaults for required encoding widgets that were linked.
        const live = graphNode(graph, key);
        const inputs = { ...node.inputs };
        for (const name of ["images", "audio", "original"]) delete inputs[name];
        for (const [name, value] of Object.entries(inputs)) {
            if (!Array.isArray(value) || ["video_path", "filename_prefix", "use_timestamp", "autosave"].includes(name)) continue;
            const spec = live?.constructor.nodeData?.input?.required?.[name];
            const fallback = spec?.[1]?.default ?? (Array.isArray(spec?.[0]) ? spec[0][0] : undefined);
            if (fallback === undefined) throw new Error("Cannot resolve the Smart Save Video setting " + name);
            inputs[name] = fallback;
        }
        output[key] = { ...node, inputs };
        previews.set(key, live);
    }
    function includeDependencies(node) {
        for (const link of Object.values(node.inputs)) {
            if (!Array.isArray(link) || link.length !== 2) continue;
            const [origin, slot] = link;
            if (Object.hasOwn(output, origin)) continue;
            const dependency = serialized[origin];
            const live = graphNode(graph, origin);
            if (!dependency) throw new Error("Missing input node " + origin);
            const def = live?.constructor.nodeData;
            if (def?.output_node || /sampler|save.*latent/i.test(dependency.class_type) ||
                (live?.outputs?.[slot]?.type ?? def?.output?.[slot]) === "LATENT") {
                throw new Error("Combine now needs " + dependency.class_type +
                    " through a linked setting. Connect the VAE or setting independently of the generation branch.");
            }
            output[origin] = dependency;
            includeDependencies(dependency);
        }
    }
    for (const node of Object.values(output)) includeDependencies(node);
    return { output, previews };
}

// Some frontend versions only deliver onExecuted to nodes from jobs submitted
// with the full workflow queue. Route this button's preview to its original node.
const manualPreviews = new Map();
api.addEventListener("executed", ({ detail }) => {
    const target = manualPreviews.get(detail.prompt_id)?.get(String(detail.node));
    if (!target || !detail.output?.ssv_gifs) return;
    queueMicrotask(() => {
        if (target.graph && target.currentVideo !== detail.output.ssv_gifs[0]) target.onExecuted?.(detail.output);
    });
});
for (const event of ["execution_success", "execution_error", "execution_interrupted"]) {
    api.addEventListener(event, ({ detail }) => manualPreviews.delete(detail.prompt_id));
}

app.registerExtension({
    name: "SmartTools.H3CombineNow",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== COMBINE) return;
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info, ...args) {
            // Older versions serialized these two widgets between encoding settings.
            const values = info.widgets_values;
            if (Array.isArray(values) && values.length === 12) {
                info = { ...info, widgets_values: values.filter((_, index) => index !== 3 && index !== 8) };
            }
            return configure.call(this, info, ...args);
        };
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const button = this.addWidget("button", "Combine now", null, async () => {
                if (button.disabled) return;
                button.disabled = true;
                let job;
                try {
                    const graph = app.rootGraph ?? app.graph;
                    const { workflow, output } = await app.graphToPrompt(graph);
                    const ids = Object.keys(output).filter(key => output[key].class_type === COMBINE &&
                        graphNode(graph, key) === this);
                    if (ids.length !== 1) throw new Error("Cannot identify this Combine node in the executable workflow.");
                    const manual = manualPrompt(output, ids[0], graph);
                    // randomUUID is unavailable when the UI is served over LAN HTTP.
                    job = crypto.randomUUID?.() ?? "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, digit => {
                        const nibble = crypto.getRandomValues(new Uint8Array(1))[0] & 15;
                        return (digit === "x" ? nibble : (nibble & 3) | 8).toString(16);
                    });
                    manualPreviews.set(job, manual.previews);
                    const response = await api.fetchApi("/prompt", {
                        method: "POST", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ prompt_id: job, client_id: api.clientId, prompt: manual.output,
                            extra_data: { extra_pnginfo: { workflow } } }),
                    });
                    const result = await response.json();
                    const issues = Object.values(result.node_errors ?? {}).flatMap(node =>
                        (node.errors ?? []).map(error => error.details || error.message));
                    if (!response.ok || !result.prompt_id || issues.length)
                        throw new Error(issues.join("\n") || result.error?.message || "Could not queue Combine now.");
                    if (result.prompt_id !== job) {
                        manualPreviews.delete(job);
                        manualPreviews.set(result.prompt_id, manual.previews);
                    }
                    app.extensionManager?.toast?.add({ severity: "success", summary: "Combine queued", life: 2500 });
                } catch (error) {
                    manualPreviews.delete(job);
                    alert(error.message ?? String(error));
                } finally {
                    button.disabled = false;
                }
            });
            button.serialize = false;
            button.options.serialize = false;
        };
    },
});
