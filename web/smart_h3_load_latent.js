import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "SmartTools.H3LoadLatent",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SmartH3MotionContextLoadLatent") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = original?.apply(this, args);
            const node = this;
            const button = node.addWidget("button", "Select Latent", null, () => {
                const picker = document.createElement("input");
                picker.type = "file";
                picker.accept = ".safetensors";
                picker.onchange = async () => {
                    const file = picker.files?.[0];
                    if (!file) return;
                    const body = new FormData();
                    body.append("image", file);
                    body.append("type", "input");
                    try {
                        const response = await api.fetchApi("/upload/image", { method: "POST", body });
                        if (!response.ok) throw new Error(`Upload failed (${response.status}): ${await response.text()}`);
                        const uploaded = await response.json();
                        const widget = node.widgets?.find(w => w.name === "selected_latent");
                        if (!widget) throw new Error("Selected latent input is unavailable.");
                        widget.value = [uploaded.subfolder, uploaded.name].filter(Boolean).join("/");
                        widget.callback?.(widget.value);
                        node.setDirtyCanvas?.(true, true);
                    } catch (error) {
                        alert(error?.message || String(error));
                    }
                };
                picker.click();
            });
            button.serialize = false;
            button.options ??= {};
            button.options.serialize = false;
            return result;
        };
    },
});
