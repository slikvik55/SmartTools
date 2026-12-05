// Ported from ComfyUI-H3-Motion-Context-MultiRef (GPL-3.0, Copyright (C) 2026 NikoDemon80 and
// contributors; see h3_context/LICENSE-GPL-3.0). MODIFIED: unchanged except the extension is renamed
// so it cannot clash with the original pack.
import { app } from "../../scripts/app.js";

// Keep saved widget order, but remove editable clocks from Update 9 examples.
const CLOCKS = new Set(["fps", "frame_rate", "source_fps", "start_fps", "end_fps", "force_rate"]);
function lockClocks(node) {
    if ((node?.comfyClass ?? node?.type) !== "SmartH3StreamAVExtensionsToVHS") return;
    for (const widget of node.widgets ?? []) {
        if (!CLOCKS.has(widget.name) || widget._h3FixedClock) continue;
        widget._h3FixedClock = true;
        widget.value = 24;
        widget.options ??= {};
        widget.options.min = 24;
        widget.options.max = 24;
        widget.disabled = true;
        const original = widget.beforeQueued;
        widget.beforeQueued = function (...args) {
            const result = original?.apply(this, args);
            this.value = 24;
            return result;
        };
    }
}
app.registerExtension({
    name: "SmartTools.H3FixedFPS",
    nodeCreated(node) { queueMicrotask(() => lockClocks(node)); },
    afterConfigureGraph() {
        for (const node of app.graph?._nodes ?? []) lockClocks(node);
    },
});
