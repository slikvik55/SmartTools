import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "SmartTools.LLMConnections",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["SmartH3LLM", "SmartLLM"].includes(nodeData.name)) return;
        const isH3 = nodeData.name === "SmartH3LLM";
        const label = isH3 ? "Smart H3 LLM" : "Smart LLM";
        const savedNamesKey = isH3 ? "smart_h3_widget_names" : "smart_llm_widget_names";
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const enabled = this.widgets?.find(w => w.name === "enabled");
            const generationRevision = !isH3 && this.widgets?.find(w => w.name === "generation_revision");
            if (enabled) {
                this.widgets.splice(this.widgets.indexOf(enabled), 1);
                this.widgets.unshift(enabled);
            }
            if (enabled && generationRevision) {
                generationRevision.type = "hidden";
                generationRevision.computeSize = () => [0, -4];
                const changed = enabled.callback;
                enabled.callback = (...args) => {
                    changed?.apply(enabled, args);
                    if (args[0]) generationRevision.value = Math.max(Date.now(), generationRevision.value + 1);
                };
            }
            const clearVram = this.widgets?.find(w => w.name === "clear_vram_before_load");
            const unload = this.widgets?.find(w => w.name === "unload_model");
            if (clearVram && unload) {
                this.widgets.splice(this.widgets.indexOf(clearVram), 1);
                this.widgets.splice(this.widgets.indexOf(unload), 0, clearVram);
            }
            const apiModel = this.widgets?.find(w => w.name === "api_model");
            const apiUrl = this.widgets?.find(w => w.name === "api_url");
            const apiKey = this.widgets?.find(w => w.name === "api_key");
            if (apiModel && apiUrl && apiKey) {
                let modelRevision = 0;
                const automatic = "(Auto)";
                this.syncApiModelList = () => {
                    const selected = apiModel.value || automatic;
                    if (!apiModel.options.values?.includes(selected)) {
                        apiModel.options.values = [...(apiModel.options.values || []), selected];
                    }
                    if (apiModel.value !== selected) apiModel.value = selected;
                };
                const modelChanged = apiModel.callback;
                apiModel.callback = (...args) => {
                    modelChanged?.apply(apiModel, args);
                    this.syncApiModelList();
                };
                for (const widget of [apiUrl, apiKey]) {
                    const changed = widget.callback;
                    widget.callback = (...args) => {
                        changed?.apply(widget, args);
                        ++modelRevision;
                        apiModel.options.values = [automatic];
                        this.syncApiModelList();
                    };
                }
                this.fetchApiModels = async () => {
                    const current = ++modelRevision;
                    const url = String(apiUrl.value || "");
                    const key = String(apiKey.value || "");
                    try {
                        const response = await api.fetchApi("/smart_tools/h3/api_models", {
                            method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ api_url: url, api_key: key }),
                        });
                        const data = await response.json();
                        if (current !== modelRevision) return;
                        if (!response.ok) throw new Error(data.error || "Cannot fetch API models.");
                        if (!Array.isArray(data.models)) throw new Error("Invalid API model list.");
                        apiModel.options.values = [automatic, ...data.models];
                        this.syncApiModelList();
                        this.apiModelsError = null;
                        if (!data.models.length) {
                            app.extensionManager?.toast?.add({ severity: "info", summary: label,
                                detail: "The API returned no models. Load a model on the server and fetch again." });
                        }
                        app.graph?.setDirtyCanvas(true, true);
                    } catch (error) {
                        if (current !== modelRevision) return;
                        this.apiModelsError = error.message;
                        app.extensionManager?.toast?.add({ severity: "error", summary: label,
                            detail: error.message });
                    }
                };
                this.addWidget("button", "Fetch API models", null, () => this.fetchApiModels(),
                    { serialize: false });
            }
            const folder = this.widgets?.find(w => w.name === "prompt_folder");
            const selector = this.widgets?.find(w => w.name === "prompt_file");
            if (!folder || !selector) return result;
            let revision = 0;
            this.refreshPromptFiles = async () => {
                const current = ++revision;
                const selected = selector.value || "None";
                const query = new URLSearchParams({ folder: String(folder.value || "") });
                try {
                    const response = await api.fetchApi(`/smart_tools/h3/prompt_files?${query}`);
                    const data = await response.json();
                    if (current !== revision) return;
                    if (!response.ok) throw new Error(data.error || "Cannot list Markdown files.");
                    selector.options.values = data.files;
                    selector.value = data.files.includes(selected) ? selected : "None";
                    this.promptFilesError = null;
                    app.graph?.setDirtyCanvas(true, true);
                } catch (error) {
                    if (current !== revision) return;
                    this.promptFilesError = error.message;
                    // Retain saved selections during transient discovery failures.
                    console.warn(`${label}:`, error.message);
                    app.extensionManager?.toast?.add({
                        severity: "error", summary: label, detail: error.message,
                    });
                }
            };
            const changed = folder.callback;
            folder.callback = (...args) => {
                changed?.apply(folder, args);
                this.refreshPromptFiles();
            };
            this.addWidget("button", "Refresh Markdown files", null, () => this.refreshPromptFiles(),
                { serialize: false });
            // Keep the resizable creative prompt below every control and button.
            const prompt = this.widgets.find(w => w.name === "prompt");
            if (prompt) {
                this.widgets.splice(this.widgets.indexOf(prompt), 1);
                this.widgets.push(prompt);
            }
            return result;
        };
        const serialized = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            const result = serialized?.apply(this, arguments);
            const widgets = this.widgets || [];
            // LiteGraph versions either retain null slots for nonserializing
            // widgets or omit them; record names in the matching value order.
            const savedWidgets = info.widgets_values?.length === widgets.length
                ? widgets : widgets.filter(widget => widget.options?.serialize !== false);
            info[savedNamesKey] = savedWidgets.map(widget => widget.name);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const result = configured?.apply(this, arguments);
            const values = info?.widgets_values;
            if (Array.isArray(values)) {
                const originalNames = [
                    "model_folder", "skill", "base_workflow", "ref_image_1_role",
                    "ref_image_2_role", "ref_image_3_role", "ref_image_4_role", "ref_video_role",
                    "prompt", "verbatim_dialogue", "video_duration", "visual_style", "shot_count",
                    "audio_usage", "max_tokens", "attn_implementation", "unload_model",
                    "video_fps", "max_video_frames", "device_placement", "enable_thinking",
                ];
                const apiNames = ["model_folder", "backend", "api_url", "api_model", "api_key",
                    "prompt_folder", "prompt_file", "skill", "base_workflow", "ref_image_1_role",
                    "ref_image_2_role", "ref_image_3_role", "ref_image_4_role", "ref_video_role",
                    "prompt", "verbatim_dialogue", "video_duration", "visual_style", "shot_count",
                    "audio_usage", "max_tokens", "attn_implementation", "unload_model",
                    "device_placement", "enable_thinking"];
                const smartLLMNames = ["model_folder", "system_prompt", "prompt", "max_tokens",
                    "attn_implementation", "unload_model", "video_fps", "max_video_frames",
                    "device_placement", "enable_thinking"];
                const legacyNames = Array.isArray(info[savedNamesKey])
                    ? info[savedNamesKey]
                    : !isH3 ? smartLLMNames
                    : ["base", "ref2VA"].includes(values[1]) ? originalNames : apiNames;
                const defaults = { enabled: true, generation_revision: 0, temperature: 0, clear_vram_before_load: false, backend: "Local model", api_url: "http://localhost:8888/v1",
                    api_model: "", api_key: "", prompt_folder: "", prompt_file: "None", find_replace: "", max_frames: 0, megapixels: 0.3 };
                for (const widget of this.widgets || []) {
                    const index = legacyNames.indexOf(widget.name);
                    if (index >= 0 && index < values.length) widget.value = values[index];
                    else if (Object.hasOwn(defaults, widget.name)) widget.value = defaults[widget.name];
                }
                if (isH3) {
                    const dialogue = values[legacyNames.indexOf("verbatim_dialogue")];
                    const prompt = this.widgets?.find(widget => widget.name === "prompt");
                    if (prompt && typeof dialogue === "string" && dialogue.trim()) {
                        prompt.value += `\n\nDialogue or lyrics to preserve exactly:\n${dialogue}`;
                    }
                }
            }
            if (isH3) {
                for (let index = (this.inputs?.length ?? 0) - 1; index >= 0; index--) {
                    if (["generation_revision", "refresh_token", "verbatim_dialogue", "find_replace"].includes(this.inputs[index].name)) {
                        this.removeInput(index);
                    }
                }
            }
            this.syncApiModelList?.();
            this.refreshPromptFiles?.();
            return result;
        };
    },
});
