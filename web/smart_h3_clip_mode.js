import { app } from "../../scripts/app.js";

const legacyModes = { full: "Full Anchor", contrast_only: "Contrast Only", disabled: "Disabled" };

app.registerExtension({
    name: "SmartTools.H3ClipMode",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SmartH3ProjectContinuation") return;
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            configure?.apply(this, arguments);
            const index = this.widgets?.findIndex(widget => widget.name === "clip_mode") ?? -1;
            const mode = info.widgets_values?.[index];
            if (index >= 0 && Object.hasOwn(legacyModes, mode)) {
                this.widgets[index].value = legacyModes[mode];
            }
        };
    },
});
