import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const projectLoads = new Map();
const queuedActions = new Map();
const earlyEvents = new Map();
let submitting = 0;

function graphNode(graph, id) {
    let node;
    for (const part of String(id).split(":")) {
        node = graph?.getNodeById?.(Number(part)) ?? graph?._nodes?.find(item => String(item.id) === part);
        graph = node?.subgraph;
    }
    return node;
}

function handleRunEvent(promptId, kind, detail) {
    const actions = queuedActions.get(promptId);
    if (!actions) {
        if (submitting) {
            const events = earlyEvents.get(promptId) ?? [];
            events.push({ kind, detail });
            earlyEvents.set(promptId, events);
        }
        return;
    }
    if (kind === "finished") {
        queuedActions.delete(promptId);
        return;
    }
    const text = detail.output?.prompt_text?.[0];
    if (typeof text !== "string" || !text.trim()) return;
    for (const { node, inputs, loraIds } of actions) {
        if (!loraIds.has(String(detail.node)) ||
            widget(node, "project_name")?.value !== inputs.project_name ||
            widget(node, "clip_index")?.value !== inputs.clip_index ||
            widget(node, "action_revision")?.value !== inputs.action_revision ||
            widget(node, "mode")?.value !== inputs.mode) continue;
        setValue(node, "mode", "rerun");
        node.setDirtyCanvas?.(true, true);
    }
}

function widget(node, name) {
    return node.widgets?.find(item => item.name === name);
}

function setValue(node, name, value) {
    const item = widget(node, name);
    if (item) item.value = value;
}

async function restoreClip(node, selectLatest = false) {
    const project = widget(node, "project_name").value;
    let index = widget(node, "clip_index").value;
    const initialName = widget(node, "clip_name").value;
    const response = await api.fetchApi(`/smart_tools/h3_chain_settings?project_name=${encodeURIComponent(project)}`);
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || "Could not read project settings.");
    if (project !== widget(node, "project_name").value || index !== widget(node, "clip_index").value) return;
    node.properties ??= {};
    if (state.continuation_context_length > 0) {
        node.properties.continuation_context_length = state.continuation_context_length;
    }
    if (selectLatest) {
        setValue(node, "mode", "regenerate");
        index = state.selected_clip || 1;
        setValue(node, "clip_index", index);
        if (!state.selected_clip) {
            if (widget(node, "clip_name").value === initialName) setValue(node, "clip_name", "");
            setValue(node, "context_length", 39);
            setValue(node, "anchor_clip", 1);
        }
    }
    if (state.previous_seed !== undefined || state.last_seed !== undefined) node.properties.previous_seed = state.previous_seed ?? state.last_seed;
    else if (selectLatest) delete node.properties.previous_seed;
    const clip = state.clips?.[String(index)];
    if (clip) {
        for (const name of ["clip_name", "seed", "context_length", "anchor_clip"]) {
            if (clip[name] !== undefined && (name !== "clip_name" || widget(node, name).value === initialName)) {
                setValue(node, name, clip[name]);
            }
        }
    }
    node.setDirtyCanvas?.(true, true);
}

function chooseAction(node, mode) {
    const context = widget(node, "context_length").value;
    node.properties ??= {};
    if ((mode === "continue" || mode === "cut") && widget(node, "clip_index").value >= 9999) {
        throw new Error("The maximum clip index is 9999.");
    }
    if (context > 0) node.properties.continuation_context_length = context;
    if (mode === "continue" || mode === "cut") {
        const index = widget(node, "clip_index").value;
        if (index >= 9999) throw new Error("The maximum clip index is 9999.");
        setValue(node, "clip_index", index + 1);
        setValue(node, "clip_name", "");
        setValue(node, "context_length", mode === "cut" ? 0 : (node.properties.continuation_context_length || 39));
        if (mode === "cut") setValue(node, "anchor_clip", index + 1);
    }
    setValue(node, "mode", mode);
    setValue(node, "action_revision", widget(node, "action_revision").value + 1);
    node._chainActionPending = true;
    node.setDirtyCanvas?.(true, true);
}

function isGeneratedPrompt(item, key, output) {
    if (item.class_type !== "SmartLora" || key !== "prompt_text" || !Array.isArray(item.inputs.prompt)) return false;
    const llm = output[item.inputs.prompt[0]];
    if (llm?.class_type !== "SmartH3LLM") return false;
    const enabled = llm.inputs.enabled;
    if (!Array.isArray(enabled)) return enabled === true;
    const chain = output[enabled[0]];
    return chain?.class_type === "SmartH3ChainSettings" && chain.inputs.use_llm !== false && chain.inputs.mode !== "rerun";
}

function generationSignature(output) {
    const finishing = new Set(["SmartSaveVideo", "SmartH3CombineLatentsToVideo", "SmartH3MotionContextSaveLatent", "PreviewAny", "PreviewImage"]);
    return JSON.stringify(Object.keys(output).sort().filter(id => !finishing.has(output[id].class_type)).map(id => {
        const item = output[id];
        const inputs = Object.keys(item.inputs).sort().filter(key => key !== "action_revision" && key !== "generation_revision" && key !== "chain_settings" && !isGeneratedPrompt(item, key, output));
        return [id, item.class_type, inputs.map(key => [key, item.inputs[key]])];
    }));
}

app.registerExtension({
    name: "SmartTools.H3ChainSettings",
    setup() {
        for (const event of ["execution_success", "execution_error", "execution_interrupted"]) {
            api.addEventListener(event, ({ detail }) => handleRunEvent(detail.prompt_id, "finished", detail));
        }
        api.addEventListener("executed", ({ detail }) => {
            if (detail.output?.prompt_text) handleRunEvent(detail.prompt_id, "prompt", detail);
        });
        const queue = api.queuePrompt;
        api.queuePrompt = async function (number, prompt, ...options) {
            const output = prompt.output ?? {};
            const actions = new Map();
            const graph = app.rootGraph ?? app.graph;
            for (const [loraId, item] of Object.entries(output)) {
                const promptLink = item.inputs.prompt;
                if (item.class_type !== "SmartLora" || !Array.isArray(promptLink) || promptLink[1] !== 0) continue;
                const llm = output[promptLink[0]];
                const link = llm?.inputs.enabled;
                if (llm?.class_type !== "SmartH3LLM" || !Array.isArray(link) || link[1] !== 0) continue;
                const source = output[link[0]];
                if (source?.class_type !== "SmartH3ChainSettings" || source.inputs.mode === "rerun" || source.inputs.use_llm === false) continue;
                const node = graphNode(graph, link[0]);
                if (!node) continue;
                const action = actions.get(link[0]) ?? { node, inputs: { ...source.inputs }, loraIds: new Set() };
                action.loraIds.add(loraId);
                actions.set(link[0], action);
            }
            submitting++;
            try {
                const result = await queue.call(this, number, prompt, ...options);
                if (result.prompt_id && actions.size) {
                    queuedActions.set(result.prompt_id, [...actions.values()]);
                    if (earlyEvents.has(result.prompt_id)) {
                        const events = earlyEvents.get(result.prompt_id);
                        earlyEvents.delete(result.prompt_id);
                        for (const event of events) handleRunEvent(result.prompt_id, event.kind, event.detail);
                    }
                }
                return result;
            } finally {
                submitting--;
                if (!submitting) earlyEvents.clear();
            }
        };
        const original = app.graphToPrompt;
        app.graphToPrompt = async function (...args) {
            await Promise.all(projectLoads.values());
            let result = await original.apply(this, args);
            let output = result.output ?? {};
            const graph = args[0] ?? app.rootGraph ?? app.graph;
            const changed = [];
            for (const [id, item] of Object.entries(output)) {
                if (item.class_type !== "SmartH3ChainSettings") continue;
                const node = graph?.getNodeById?.(Number(id)) ?? graph?._nodes?.find(node => String(node.id) === id);
                if (!node) continue;
                const signature = generationSignature(output);
                if (node._chainActionPending || node.properties.generation_signature !== signature) {
                    if (!node._chainActionPending) {
                        setValue(node, "action_revision", widget(node, "action_revision").value + 1);
                    }
                    item.inputs.seed = widget(node, "seed").value;
                    item.inputs.action_revision = widget(node, "action_revision").value;
                    node._chainActionPending = false;
                    changed.push(node);
                }
            }
            const signature = generationSignature(output);
            for (const node of changed) node.properties.generation_signature = signature;
            if (changed.length) {
                result = await original.apply(this, args);
                output = result.output ?? {};
            }
            for (const item of Object.values(output)) {
                if (item.class_type === "SmartH3LLM") {
                    delete item.inputs.generation_revision;
                    delete item.inputs.refresh_token;
                }
                if (item.class_type === "SmartH3ProjectContinuation") delete item.inputs.chain_settings;
                if (item.class_type === "SmartH3ProjectClip") {
                    const link = item.inputs.clip_number;
                    const project = item.inputs.project_name;
                    if (Array.isArray(link) && link[1] === 3 && output[link[0]]?.class_type === "SmartH3ChainSettings" &&
                        Array.isArray(project) && String(project[0]) === String(link[0]) && project[1] === 1) {
                        item.inputs.context_length = [link[0], 4];
                    }
                }
            }
            return result;
        };
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "SmartH3ProjectContinuation") {
            const configure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const result = configure?.apply(this, arguments);
                const index = this.inputs?.findIndex(input => input.name === "chain_settings");
                if (index >= 0) this.removeInput(index);
                return result;
            };
            return;
        }
        if (nodeData.name !== "SmartH3ChainSettings") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            this.properties ??= {};
            widget(this, "use_llm").label = "Use LLM";
            const mode = widget(this, "mode");
            mode.type = "hidden";
            mode.computeSize = () => [0, -4];
            const revision = widget(this, "action_revision");
            revision.type = "hidden";
            revision.computeSize = () => [0, -4];
            this.addWidget("button", "New Seed", null, () => {
                const current = widget(this, "seed").value;
                this.properties.previous_seed = current;
                let next = Math.floor(Math.random() * 9007199254740992);
                if (next === current) next = (current + 1) % 9007199254740992;
                setValue(this, "seed", next);
                this.setDirtyCanvas?.(true, true);
            }, { serialize: false });
            this.addWidget("button", "Previous Seed", null, async () => {
                try {
                    const pending = projectLoads.get(this);
                    if (pending) await pending;
                    if (this.properties.previous_seed === undefined) {
                        const project = widget(this, "project_name").value;
                        const response = await api.fetchApi(`/smart_tools/h3_chain_settings?project_name=${encodeURIComponent(project)}`);
                        const state = await response.json();
                        if (!response.ok) throw new Error(state.error || "Could not read previous seed.");
                        if (project !== widget(this, "project_name").value) return;
                        this.properties.previous_seed = state.previous_seed ?? state.last_seed;
                    }
                    if (this.properties.previous_seed === undefined) throw new Error("This project has no previous seed.");
                    setValue(this, "seed", this.properties.previous_seed);
                    this.setDirtyCanvas?.(true, true);
                } catch (error) {
                    app.extensionManager.toast.add({ severity: "error", summary: "Smart Chain Settings", detail: error.message });
                }
            }, { serialize: false });
            for (const mode of ["regenerate", "continue", "cut"]) {
                this.addWidget("button", mode[0].toUpperCase() + mode.slice(1), null, async () => {
                    try {
                        const pending = projectLoads.get(this);
                        if (pending) await pending;
                        chooseAction(this, mode);
                    } catch (error) {
                        app.extensionManager.toast.add({ severity: "error", summary: "Smart Chain Settings", detail: error.message });
                    }
                }, { serialize: false });
            }
            for (const [name, latest] of [["clip_index", false], ["project_name", true]]) {
                const input = widget(this, name);
                const callback = input.callback;
                input.callback = (...args) => {
                    callback?.apply(input, args);
                    const pending = restoreClip(this, latest);
                    projectLoads.set(this, pending);
                    pending.catch(error => console.warn("Smart Chain Settings", error));
                    return pending;
                };
            }
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const result = configure?.apply(this, arguments);
            const values = info?.widgets_values;
            const legacyNames = ["project_name", "clip_index", "clip_name", "seed_mode", "seed", "mode", "context_length", "anchor_clip", "action_revision"];
            const names = info?.smart_chain_widget_names ?? (Array.isArray(values) && typeof values[3] === "string" ? legacyNames : null);
            for (const item of this.widgets || []) {
                const index = names?.indexOf(item.name) ?? -1;
                if (Array.isArray(values) && index >= 0 && index < values.length) item.value = values[index];
                else if (info?.widgets_values_named?.[item.name] !== undefined) item.value = info.widgets_values_named[item.name];
            }
            const revision = widget(this, "action_revision");
            if (!Number.isSafeInteger(revision.value)) revision.value = 0;
            const useLLM = widget(this, "use_llm");
            if (typeof useLLM.value !== "boolean") useLLM.value = true;
            while (this.outputs?.length > 6) this.removeOutput(6);
            this.setSize?.([this.size[0], this.computeSize()[1]]);
            return result;
        };
        const serialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            const result = serialize?.apply(this, arguments);
            info.smart_chain_widget_names = this.widgets.filter(item => item.type !== "button").map(item => item.name);
            return result;
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            projectLoads.delete(this);
            return removed?.apply(this, arguments);
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            executed?.apply(this, arguments);
            const settings = message?.controls?.[0];
            if (settings && settings.project_name === widget(this, "project_name").value && settings.clip_index === widget(this, "clip_index").value) {
                if (settings.previous_seed != null) this.properties.previous_seed = settings.previous_seed;
            }
        };
    },
});
