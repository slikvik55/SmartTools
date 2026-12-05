const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function main() {
    const extensions = [];
    const app = { registerExtension(ext) { extensions.push(ext); }, graph: { _nodes: [] } };
    for (const file of ["smart_h3_fixed_fps.js", "smart_h3_stream_inputs.js"]) {
        const source = fs.readFileSync(path.join(__dirname, "../web", file), "utf8")
            .replace(/^import .*;\r?\n/gm, "");
        vm.runInNewContext(source, { app, queueMicrotask });
    }
    assert.equal(new Set(extensions.map(ext => ext.name)).size, 2);
    assert(extensions.every(ext => ext.name.startsWith("SmartTools.")));
    const dynamic = extensions.find(ext => ext.beforeRegisterNodeDef);
    class Original {}
    await dynamic.beforeRegisterNodeDef(Original, { name: "MiniMaxH3StreamLiveExtensionAVToVHS" });
    assert.equal(Original.prototype.onNodeCreated, undefined);

    class Smart {
        constructor() {
            this.comfyClass = "SmartH3StreamAVExtensionsToVHS";
            this.inputs = [{ name: "video_vae" }, { name: "extension_1", link: 123 }];
            this.widgets = [{ name: "input_count", value: 3 }, { name: "source_fps", value: 12 }];
        }
        addInput(name, type) { this.inputs.push({ name, type }); }
        removeInput(index) { this.inputs.splice(index, 1); }
        disconnectInput(index) { this.inputs[index].link = null; }
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback };
            this.widgets.push(widget);
            return widget;
        }
    }
    await dynamic.beforeRegisterNodeDef(Smart, { name: "SmartH3StreamAVExtensionsToVHS" });
    const smart = new Smart();
    smart.onNodeCreated();
    assert.equal(smart.inputs.length, 4);
    assert.equal(smart.inputs[1].link, 123);
    assert.equal(smart.widgets.filter(w => w.name === "Update inputs").length, 1);
    smart.widgets[0].value = 1;
    smart.widgets.find(w => w.name === "Update inputs").callback();
    assert.equal(smart.inputs.length, 2);
    assert.equal(smart.inputs[1].link, 123);
    smart.widgets[0].value = 64;
    smart.onConfigure({});
    assert.equal(smart.inputs.length, 65);

    const fps = extensions.find(ext => ext.nodeCreated);
    const original = { type: "MiniMaxH3StreamLiveExtensionAVToVHS", properties: { h3_fixed_fps: true }, widgets: [{ name: "source_fps", value: 12 }] };
    fps.nodeCreated(original);
    fps.nodeCreated(smart);
    await new Promise(resolve => queueMicrotask(resolve));
    assert.equal(original.widgets[0].value, 12);
    assert.equal(original.widgets[0].disabled, undefined);
    const clock = smart.widgets.find(w => w.name === "source_fps");
    assert.equal(clock.value, 24);
    assert.equal(clock.disabled, true);
    clock.value = 60;
    clock.beforeQueued();
    assert.equal(clock.value, 24);
    console.log("PASS Smart H3 dynamic sockets, workflow restore, fixed fps, and original-node isolation");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
