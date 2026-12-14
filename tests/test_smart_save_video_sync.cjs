const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(require("node:path").join(__dirname, "../web/smart_save_video.js"), "utf8");
const syncCode = source.slice(source.indexOf("            function syncFollowerTime()"), source.indexOf("            function setPreviewSource("));

class Video {
    constructor() { this.handlers = {}; this._time = 0; this.duration = 10; this.src = "video"; this.paused = true; this.seeks = 0; }
    addEventListener(name, handler) { (this.handlers[name] ??= []).push(handler); }
    emit(name) { for (const handler of this.handlers[name] ?? []) handler(); }
    get currentTime() { return this._time; }
    set currentTime(value) { this._time = value; this.seeks++; }
    play() { this.paused = false; this.emit("play"); return Promise.resolve(); }
    pause() { this.paused = true; this.emit("pause"); }
}
const videoEl = new Video();
const origVideoEl = new Video();
vm.runInNewContext(`let compareMode = true, syncing = false, followerSeekPending = false; const SYNC_EPS = 0.15;\n${syncCode}`, { videoEl, origVideoEl });

videoEl._time = 2;
videoEl.play();
assert.equal(origVideoEl.currentTime, 2);
origVideoEl.emit("seeked"); // A browser delivers this after the correction.
assert.equal(videoEl.seeks, 0, "a follower correction must not seek the master");
origVideoEl._time = 4;
origVideoEl.emit("seeked");
assert.equal(videoEl.currentTime, 4, "a user scrub on the original must still work");
videoEl.emit("seeked");
videoEl.pause();
assert.equal(origVideoEl.paused, true);
origVideoEl.play();
assert.equal(videoEl.paused, false);
console.log("Smart Save Video synchronization checks passed");

const preview = {
    videoEl: { removeAttribute() { this.src = ""; }, load() {} },
    origVideoEl: { removeAttribute() { this.src = ""; }, load() {} },
    newPanel: { label: { style: {} } }, origPanel: { panel: { style: {} } },
    previewWidget: {}, saveBtn: {}, fitHeight() {}, api: { apiURL: path => path },
    URLSearchParams, isAutoSave: () => false, node: {},
};
const setSrc = source.slice(source.indexOf("            function setVideoSrc("), source.indexOf("            function syncFollowerTime()"));
const executed = source.slice(source.indexOf("            function setPreviewSource("), source.lastIndexOf("        };"));
vm.runInNewContext(`(function(){ let compareMode, syncing, followerSeekPending, lastSavedKey; ${setSrc}\n${executed} }).call(node)`, preview);
preview.node.onExecuted({ ssv_gifs: [{ filename: "combined.mp4", type: "temp", subfolder: "video" }] });
assert.match(preview.videoEl.src, /combined\.mp4/);
assert.equal(preview.saveBtn.disabled, false);
preview.node.onExecuted({ ssv_gifs: [] });
assert.equal(preview.node.currentVideo, null);
assert.equal(preview.videoEl.src, "");
assert.equal(preview.origVideoEl.src, "");
assert.equal(preview.saveBtn.disabled, true);
