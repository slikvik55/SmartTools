import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const IMAGE_PREVIEW_EXT = new Set(["gif", "webp", "avif"]);
function extensionOf(filename) {
    const i = String(filename || "").lastIndexOf(".");
    return i >= 0 ? filename.slice(i + 1).toLowerCase() : "";
}

function inputViewUrl(filename) {
    const ext = extensionOf(filename);
    const kind = IMAGE_PREVIEW_EXT.has(ext) ? "image" : "video";
    const params = new URLSearchParams({
        filename,
        type: "input",
        format: `${kind}/${ext || "mp4"}`,
        t: String(Date.now()),
    });
    return api.apiURL("/view?" + params);
}

function pathViewUrl(path) {
    const params = new URLSearchParams({
        path,
        t: String(Date.now()),
    });
    return api.apiURL("/smart_tools/load_video/view?" + params);
}

const SOURCE_ARROW = "\u21FD";

function roundToPrecision(num, precision) {
    const strnum = Number(num).toFixed(precision);
    const deci = strnum.indexOf(".");
    if (deci > 0) {
        let i = strnum.length - 1;
        while (i > deci && strnum[i] === "0") i--;
        if (i === deci) i--;
        return strnum.slice(0, i + 1);
    }
    return strnum;
}

function fitText(ctx, text, maxLength) {
    text = String(text);
    if (maxLength <= 0) return ["", 0];
    const fullLength = ctx.measureText(text).width;
    if (fullLength < maxLength) return [text, fullLength];
    const cutoff = ((maxLength / fullLength) * text.length) | 0;
    const shortened = text.slice(0, Math.max(0, cutoff - 2)) + "…";
    return [shortened, ctx.measureText(shortened).width];
}

function widgetReset(widget) {
    if (widget?.options?.reset !== undefined) return widget.options.reset;
    if (widget?.slvReset !== undefined) return widget.slvReset;
    return undefined;
}

function widgetDisable(widget) {
    return widget?.options?.disable ?? 0;
}

function buttonAction(widget) {
    const reset = widgetReset(widget);
    const disable = widgetDisable(widget);
    if (reset === undefined && disable === undefined) {
        return "None";
    }
    if (reset !== undefined && widget.value != reset) {
        return "Reset";
    }
    if (disable !== undefined && widget.value != disable) {
        return "Disable";
    }
    if (reset !== undefined) {
        return "No Reset";
    }
    return "No Disable";
}

function drawAnnotated(ctx, node, widget_width, y, H) {
    const litegraph_base = globalThis.LiteGraph || {};
    const show_text =
        litegraph_base.vueNodesMode ||
        app.canvas.ds.scale >= (app.canvas.low_quality_zoom_threshold ?? 0.5);
    const margin = 15;
    ctx.strokeStyle = litegraph_base.WIDGET_OUTLINE_COLOR || "#666";
    ctx.fillStyle = litegraph_base.WIDGET_BGCOLOR || "#222";
    ctx.beginPath();
    if (show_text) ctx.roundRect(margin, y, widget_width - margin * 2, H, [H * 0.5]);
    else ctx.rect(margin, y, widget_width - margin * 2, H);
    ctx.fill();
    if (!show_text) return;

    if (!this.disabled) ctx.stroke();
    const button = buttonAction(this);
    if (button !== "None") {
        ctx.save();
        const active = !button.startsWith("No ");
        ctx.fillStyle = active
            ? litegraph_base.WIDGET_TEXT_COLOR || "#ddd"
            : litegraph_base.WIDGET_OUTLINE_COLOR || "#666";
        ctx.strokeStyle = ctx.fillStyle;
        ctx.beginPath();
        if (button.endsWith("Reset")) {
            ctx.arc(widget_width - margin - 26, y + H / 2, 4, Math.PI * 1.5, Math.PI);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(widget_width - margin - 26, y + H / 2 - 1.5);
            ctx.lineTo(widget_width - margin - 26, y + H / 2 - 6.5);
            ctx.lineTo(widget_width - margin - 30, y + H / 2 - 3.5);
            ctx.fill();
        } else {
            ctx.arc(widget_width - margin - 26, y + H / 2, 4, (Math.PI * 2) / 3, (Math.PI * 8) / 3);
            ctx.moveTo(widget_width - margin - 26 - 8 ** 0.5, y + H / 2 + 8 ** 0.5);
            ctx.lineTo(widget_width - margin - 26 + 8 ** 0.5, y + H / 2 - 8 ** 0.5);
            ctx.stroke();
        }
        ctx.restore();
    }

    const textColor = litegraph_base.WIDGET_TEXT_COLOR || "#ddd";
    const secondary = litegraph_base.WIDGET_SECONDARY_TEXT_COLOR || "#999";
    ctx.fillStyle = textColor;
    if (!this.disabled) {
        ctx.beginPath();
        ctx.moveTo(margin + 16, y + 5);
        ctx.lineTo(margin + 6, y + H * 0.5);
        ctx.lineTo(margin + 16, y + H - 5);
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(widget_width - margin - 16, y + 5);
        ctx.lineTo(widget_width - margin - 6, y + H * 0.5);
        ctx.lineTo(widget_width - margin - 16, y + H - 5);
        ctx.fill();
    }

    let freeWidth = widget_width - (40 + margin * 2 + 20);
    const [valueText, valueWidth] = fitText(ctx, this.displayValue?.() ?? "", freeWidth);
    freeWidth -= valueWidth;

    ctx.textAlign = "left";
    ctx.fillStyle = secondary;
    if (freeWidth > 20) {
        const [name, nameWidth] = fitText(ctx, this.label || this.name, freeWidth);
        freeWidth -= nameWidth;
        ctx.fillText(name, margin * 2 + 5, y + H * 0.7);
    }

    let value_offset = margin * 2 + 20;
    ctx.textAlign = "right";
    ctx.fillStyle = textColor;
    ctx.fillText(valueText, widget_width - value_offset, y + H * 0.7);

    let annotation = "";
    if (this.annotation) annotation = this.annotation(this.value, freeWidth) || "";
    if (annotation) {
        ctx.fillStyle = litegraph_base.WIDGET_OUTLINE_COLOR || "#666";
        const [annoDisplay] = fitText(ctx, annotation, freeWidth);
        ctx.fillText(annoDisplay, widget_width - 5 - valueWidth - value_offset, y + H * 0.7);
    }
}

function widgetHit(widget, x, node) {
    const widget_width = widget.width || node.size[0];
    const margin = 15;
    if (x > margin + 6 && x < margin + 16) return -1;
    if (x > widget_width - margin - 16 && x < widget_width - margin - 6) return 1;
    if (x > widget_width - margin - 34 && x < widget_width - margin - 18) return 2;
    return 0;
}

function applyResetOrDisable(widget) {
    const action = buttonAction(widget);
    if (action === "Reset") {
        widget.value = Number(widgetReset(widget));
        return true;
    }
    if (action === "Disable") {
        widget.value = Number(widgetDisable(widget));
        return true;
    }
    return false;
}

function mouseAnnotated(event, [x, y], node) {
    const old_value = this.value;
    const isButton = widgetHit(this, x, node);

    const applyBounds = () => {
        if (this.options.min != null && this.value < this.options.min) this.value = this.options.min;
        if (this.options.max != null && this.value > this.options.max) this.value = this.options.max;
    };

    if (event.type === "pointerup") {
        this._slvIgnoreDrag = false;
    }

    if (event.type === "pointermove") {
        if (!this._slvIgnoreDrag && event.deltaX) {
            this.value += event.deltaX * (this.options.step || 1);
            applyBounds();
        }
    } else if (event.type === "pointerdown") {
        if (isButton === 2) {
            this._slvIgnoreDrag = true;
            applyResetOrDisable(this);
        } else {
            this._slvIgnoreDrag = false;
            this.value += isButton * (this.options.step || 1);
            applyBounds();
        }
    } else if (event.type === "pointerup" && event.click_time < 200 && !isButton) {
        const d_callback = (v) => {
            this.value = Number(v);
            this.callback?.(this.value, app.canvas, node, event);
        };
        app.canvas.prompt("Value", this.value, d_callback, event);
    }

    if (old_value != this.value) {
        setTimeout(() => this.callback?.(this.value, app.canvas, node, event), 20);
    }
    return true;
}

function h3FrameCount(count) {
    const n = Math.max(5, count);
    return n + (5 - n % 17 + 17) % 17;
}

// Match the loader's Python round() for half frames and half pixels.
function roundEven(value) {
    const lower = Math.floor(value);
    return value - lower === 0.5 ? lower + lower % 2 : Math.round(value);
}

function aspectRatio(width, height) {
    let a = width, b = height;
    while (b) [a, b] = [b, a % b];
    return (width / a) + ":" + (height / a);
}

function makeAnnotated(widget, { integer = false } = {}) {
    if (!widget) return;
    widget.options = widget.options || {};
    widget.options.disable = 0;
    widget.computeSize = (width) => [width, 20];
    widget.displayValue = integer
        ? function () {
              return this.value | 0;
          }
        : function () {
              return roundToPrecision(this.value, this.options.precision ?? 3);
          };
    widget.draw = drawAnnotated;
    widget.mouse = mouseAnnotated;
    widget.type = "SLV.ANNOTATED";
    widget.options.canvasOnly = true;
    widget.onPointerDown = function (pointer, node, canvas) {
        const down = pointer?.eDown;
        const pos = pointerPos(down, node, canvas);
        if (widgetHit(this, pos[0], node) !== 2) return false;
        if (!applyResetOrDisable(this)) return false;
        this._slvIgnoreDrag = true;
        pointer.onDrag = undefined;
        pointer.onClick = undefined;
        setTimeout(() => this.callback?.(this.value, app.canvas, node, down), 20);
        app.graph?.setDirtyCanvas?.(true, true);
        return true;
    };
}

function pointerPos(event, node, canvas) {
    if (event && event.offsetX != null && event.offsetY != null) {
        return [event.offsetX, event.offsetY];
    }
    const mouse = canvas?.graph_mouse;
    if (mouse && node?.pos) {
        return [mouse[0] - node.pos[0], mouse[1] - node.pos[1]];
    }
    return [0, 0];
}

function setWidgetReset(widget, value) {
    if (!widget) return;
    widget.options = widget.options || {};
    if (value == null) {
        delete widget.options.reset;
        delete widget.slvReset;
        return;
    }
    widget.options.reset = value;
    widget.slvReset = value;
}

function createSlvWidget(node, inputName, inputData, integer) {
    const opts = Object.assign({}, inputData?.[1] || {});
    const widget = {
        name: inputName,
        type: "SLV.ANNOTATED",
        value: opts.default ?? 0,
        options: opts,
        config: inputData,
        callback(v) {
            if (this.options.max != null && v > this.options.max) v = this.options.max;
            if (this.options.min != null && v < this.options.min) v = this.options.min;
            this.value = integer ? Math.round(v) : v;
        },
    };
    makeAnnotated(widget, { integer });
    if (!node.widgets) node.widgets = [];
    node.widgets.push(widget);
    return widget;
}

function replaceNumberWidget(node, widget, integer) {
    if (!widget) return widget;
    if (widget.type === "SLV.ANNOTATED" && widget.mouse === mouseAnnotated) {
        makeAnnotated(widget, { integer });
        return widget;
    }
    const replacement = {
        name: widget.name,
        type: "SLV.ANNOTATED",
        value: widget.value,
        options: Object.assign({}, widget.options),
        config: widget.config,
        callback: widget.callback,
        label: widget.label,
    };
    makeAnnotated(replacement, { integer });
    const idx = node.widgets?.indexOf(widget) ?? -1;
    if (idx >= 0) node.widgets[idx] = replacement;
    return replacement;
}

function droppedFilePath(transfer, file) {
    if (file.path && /^(?:[A-Za-z]:[\\/]|[\\/]{2}|\/)/.test(file.path)) return file.path;
    const uri = (transfer.getData("text/uri-list") || "").split(/\r?\n/).find(line => /^file:\/\//i.test(line));
    if (!uri) return "";
    try {
        const url = new URL(uri);
        const path = decodeURIComponent(url.pathname);
        if (path.split("/").pop() !== file.name) return "";
        if (url.hostname && url.hostname !== "localhost") return '//' + url.hostname + path;
        return path.replace(/^\/([A-Za-z]:\/)/, "$1");
    } catch {
        return "";
    }
}

app.registerExtension({
    name: "SmartTools.SmartLoadVideo",

    getCustomWidgets() {
        return {
            SLVINT(node, inputName, inputData) {
                return createSlvWidget(node, inputName, inputData, true);
            },
        };
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SmartLoadVideo") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);

            const self = this;
            const getWidget = (name) => self.widgets?.find((w) => w.name === name);
            const videoWidget = getWidget("video");
            const pathWidget = getWidget("video_path");
            if (videoWidget) {
                videoWidget.type = "hidden";
                videoWidget.computeSize = () => [0, -4];
            }
            const rateWidget = getWidget("force_rate");
            const widthWidget = getWidget("custom_width");
            const heightWidget = getWidget("custom_height");
            const multipleWidget = getWidget("multiple");
            const rotationWidget = getWidget("rotation");
            const h3Widget = getWidget("h3_compatible");
            if (h3Widget) h3Widget.label = "H3 Compatible";
            const capSecondsWidget = getWidget("cap_seconds");
            const capWidget = replaceNumberWidget(this, getWidget("frame_load_cap"), true);
            const startWidget = getWidget("start_time");
            const sliceWidget = getWidget("slice_index");
            const overlapWidget = getWidget("overlap_frames");
            const h3Enabled = () => h3Widget?.value === true;
            const info = document.createElement("div");
            info.style.cssText = "display:grid;grid-template-columns:1fr 1fr;gap:2px 8px;padding:4px 10px;font:12px sans-serif;color:var(--input-text,#ddd)";
            const labels = ["Input frames", "Total frames", "FPS", "Width", "Height", "Aspect ratio"];
            const fields = labels.map(() => info.appendChild(document.createElement("span")));

            function updateInfo() {
                const source = self.video_query?.source;
                const fps = loadedFps();
                const { total } = previewWindow();
                const w = Number(widthWidget?.value) || 0;
                const h = Number(heightWidget?.value) || 0;
                const multiple = Number(multipleWidget?.value) || 1;
                const snap = n => Math.ceil(Math.max(1, roundEven(n)) / multiple) * multiple;
                let width = snap(w || (h ? source?.width * h / source?.height : source?.width));
                let height = snap(h || (w ? source?.height * w / source?.width : source?.height));
                if (rotationDegrees() % 180) [width, height] = [height, width];
                const values = [
                    source?.frames ? "≈" + source.frames : null, source?.duration ? "≈" + total : null,
                    fps ? roundToPrecision(fps, 3) : null, width || null, height || null,
                    width && height ? aspectRatio(width, height) : null,
                ];
                fields.forEach((field, i) => { field.textContent = labels[i] + ": " + (values[i] ?? "—"); });
            }

            function loadedFps() {
                const force = Number(rateWidget?.value);
                if (force > 0) return force;
                return Number(self.video_query?.source?.fps) || 0;
            }

            function snapCapWidget() {
                if (!capWidget) return;
                const seconds = Number(capSecondsWidget?.value);
                if (seconds > 0) {
                    applyCapFromSeconds();
                    return;
                }
                const current = Number(capWidget.value);
                if (current > 0) {
                    const next = h3Enabled() ? h3FrameCount(current) : current;
                    if (Number(capWidget.value) !== next) capWidget.value = next;
                }
                applyPreviewWindow();
            }

            function applyCapFromSeconds() {
                if (!capWidget) return;
                const seconds = Number(capSecondsWidget?.value);
                const fps = h3Enabled() ? 24 : loadedFps();
                if (seconds > 0 && fps > 0) {
                    const raw = roundEven(seconds * fps);
                    const next = h3Enabled() ? h3FrameCount(raw) : raw;
                    if (Number(capWidget.value) !== next) capWidget.value = next;
                }
                applyPreviewWindow();
            }
            this.applyCapFromSeconds = applyCapFromSeconds;
            this.snapCapWidget = snapCapWidget;

            function applyH3Settings() {
                if (!h3Enabled()) return;
                if (rateWidget && rateWidget.value !== 24) rateWidget.value = 24;
                if (multipleWidget && multipleWidget.value !== 32) multipleWidget.value = 32;
            }

            function watchCapInput(widget) {
                if (!widget) return;
                const original = widget.callback;
                widget.callback = function (value) {
                    const result = original?.apply(this, arguments);
                    applyH3Settings();
                    applyCapFromSeconds();
                    app.graph?.setDirtyCanvas?.(true, true);
                    return result;
                };
            }

            function updateCap() {
                applyH3Settings();
                const frames = self.video_query?.source?.frames;
                setWidgetReset(capWidget, frames ? (h3Enabled() ? h3FrameCount(frames) : frames) : undefined);
                if (capWidget) {
                    capWidget.options.step = h3Enabled() ? 17 : 1;
                    capWidget.options.mod = h3Enabled() ? 5 : 0;
                    capWidget.annotation = value => !value && frames ? widgetReset(capWidget) + SOURCE_ARROW : undefined;
                }
                snapCapWidget();
                app.graph?.setDirtyCanvas?.(true, true);
            }

            function setVideoPath(path) {
                if (!path || !pathWidget) return;
                if (videoWidget) videoWidget.value = "";
                pathWidget.value = path;
                pathWidget.callback?.(path);
                self.graph?.change();
                self.setDirtyCanvas(true, true);
            }

            async function browseVideoPath() {
                app.canvas.node_widget = null;
                const resp = await api.fetchApi("/smart_tools/load_video/browse_file", { method: "POST" });
                if (resp.status === 204) return;
                if (!resp.ok) throw new Error("Video path picker failed: " + await resp.text());
                setVideoPath((await resp.json()).path);
            }

            const browseWidget = this.addWidget("button", "browse video path", "", () =>
                browseVideoPath().catch(err => alert(err.message)));
            browseWidget.options.serialize = false;

            const infoWidget = this.addDOMWidget("video_info", "info", info, { serialize: false });
            infoWidget.computeSize = width => [width, 60];

            const previewRoot = document.createElement("div");
            previewRoot.style.width = "100%";
            previewRoot.style.height = "100%";
            const videoEl = document.createElement("video");
            videoEl.controls = true;
            videoEl.loop = false;
            videoEl.muted = true;
            videoEl.playsInline = true;
            videoEl.style.width = "100%";
            videoEl.style.display = "block";
            let previewSeeking = false;
            let previewStart = 0;
            let previewEnd = Infinity;
            const imgEl = document.createElement("img");
            imgEl.style.width = "100%";
            imgEl.style.display = "none";
            previewRoot.appendChild(videoEl);
            previewRoot.appendChild(imgEl);

            function rotationDegrees() {
                const deg = Number(rotationWidget?.value);
                return deg === 90 || deg === 180 || deg === 270 ? deg : 0;
            }

            function previewMediaSize() {
                if (videoEl.style.display !== "none" && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
                    return { w: videoEl.videoWidth, h: videoEl.videoHeight };
                }
                if (imgEl.style.display !== "none" && imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0) {
                    return { w: imgEl.naturalWidth, h: imgEl.naturalHeight };
                }
                return null;
            }

            function resetMediaLayout(el) {
                el.style.position = "";
                el.style.left = "";
                el.style.top = "";
                el.style.width = "100%";
                el.style.height = "";
                el.style.transform = "";
                el.style.transformOrigin = "";
            }

            function applySwappedLayout(el, deg, natW, natH) {
                const srcAspect = natW / natH;
                el.style.position = "absolute";
                el.style.left = "50%";
                el.style.top = "50%";
                el.style.width = `${srcAspect * 100}%`;
                el.style.height = `${(1 / srcAspect) * 100}%`;
                el.style.transformOrigin = "center center";
                el.style.transform = `translate(-50%, -50%) rotate(${deg}deg)`;
            }

            function applyPreviewRotation() {
                const deg = rotationDegrees();
                const swap = deg === 90 || deg === 270;
                const size = previewMediaSize();
                previewRoot.style.position = swap ? "relative" : "";
                previewRoot.style.overflow = swap ? "hidden" : "";
                const visible =
                    videoEl.style.display !== "none"
                        ? videoEl
                        : imgEl.style.display !== "none"
                          ? imgEl
                          : null;
                for (const el of [videoEl, imgEl]) {
                    if (el !== visible || !swap) {
                        resetMediaLayout(el);
                        if (el === visible && deg === 180) {
                            el.style.transform = "rotate(180deg)";
                        }
                    } else if (size) {
                        applySwappedLayout(el, deg, size.w, size.h);
                    }
                }
                if (size) {
                    previewWidget.aspectRatio = swap ? size.h / size.w : size.w / size.h;
                    fitHeight();
                }
            }

            let fittingHeight = false;
            function fitHeight() {
                if (fittingHeight) return;
                fittingHeight = true;
                try {
                    const w = self.size?.[0];
                    if (!(w > 0) || typeof self.computeSize !== "function") return;
                    const next = self.computeSize([w, self.size[1]]);
                    if (Array.isArray(next) && next[1] > 0) {
                        self.setSize([w, next[1]]);
                    }
                    app.graph?.setDirtyCanvas?.(true, true);
                } catch (_) {
                } finally {
                    fittingHeight = false;
                }
            }

            const previewWidget = this.addDOMWidget("videopreview", "preview", previewRoot, {
                serialize: false,
                hideOnZoom: false,
            });
            previewWidget.aspectRatio = 0;
            previewWidget.computeSize = function (width) {
                const w = width || self.size?.[0] || 210;
                if (!this.aspectRatio) {
                    return [w, 0];
                }
                const height = (w - 20) / this.aspectRatio + 10;
                return [w, Math.max(80, height)];
            };

            function previewWindow() {
                const start = Math.max(0, Number(startWidget?.value) || 0);
                const slice = Math.max(0, Number(sliceWidget?.value) || 0);
                const cap = Math.max(0, Number(capWidget?.value) || 0);
                const overlap = Math.max(0, Number(overlapWidget?.value) || 0);
                if (overlap > 0 && overlap >= cap) return { seek: start, duration: 0, total: 0 };
                const fps = loadedFps();
                const seek =
                    slice > 0 && cap > 0 && fps > 0 ? start + slice * (cap - overlap) / fps : start;
                const sourceDuration = self.video_query?.source?.duration;
                const available = Math.max(0, roundEven((sourceDuration - seek) * fps));
                let total = cap > 0 ? Math.min(cap, available) : available;
                if (h3Enabled()) total = total < 5 ? 0 : total - (total - 5) % 17;
                const frames = h3Enabled() && sourceDuration > 0 ? total : cap;
                const duration = fps > 0 && (frames > 0 || (h3Enabled() && sourceDuration > 0))
                    ? frames / fps : Infinity;
                return { seek, duration, total };
            }

            function applyPreviewWindow() {
                updateInfo();
                const { seek, duration } = previewWindow();
                previewStart = seek;
                previewEnd = seek + duration;
                if (videoEl.readyState < 1 || !videoEl.duration) return;
                const end = Number.isFinite(previewEnd)
                    ? Math.min(previewEnd, videoEl.duration)
                    : videoEl.duration;
                if (!(end > previewStart)) return;
                if (videoEl.currentTime < previewStart || videoEl.currentTime >= end) {
                    previewSeeking = true;
                    videoEl.currentTime = previewStart;
                }
            }

            function clampPreviewTime() {
                if (previewSeeking || videoEl.readyState < 1 || !videoEl.duration) return;
                const end = Number.isFinite(previewEnd)
                    ? Math.min(previewEnd, videoEl.duration)
                    : videoEl.duration;
                if (!(end > previewStart)) return;
                if (videoEl.currentTime < previewStart - 0.02) {
                    previewSeeking = true;
                    videoEl.currentTime = previewStart;
                    return;
                }
                if (videoEl.currentTime >= end - 0.05) {
                    previewSeeking = true;
                    videoEl.currentTime = previewStart;
                    if (videoEl.paused) videoEl.play().catch(() => {});
                }
            }

            videoEl.addEventListener("loadedmetadata", () => {
                applyPreviewRotation();
                applyPreviewWindow();
            });
            videoEl.addEventListener("timeupdate", clampPreviewTime);
            videoEl.addEventListener("seeking", clampPreviewTime);
            videoEl.addEventListener("seeked", () => {
                previewSeeking = false;
            });
            videoEl.addEventListener("ended", () => {
                if (!(videoEl.duration > previewStart)) return;
                previewSeeking = true;
                videoEl.currentTime = previewStart;
                videoEl.play().catch(() => {});
            });
            imgEl.addEventListener("load", () => {
                applyPreviewRotation();
            });

            let queryVersion = 0;
            this.updatePreview = function () {
                queryVersion++;
                self.video_query = null;
                updateCap();
                const diskPath = String(pathWidget?.value || "").trim();
                const name = diskPath || videoWidget?.value;
                if (!name) {
                    videoEl.removeAttribute("src");
                    imgEl.removeAttribute("src");
                    videoEl.style.display = "none";
                    imgEl.style.display = "none";
                    previewWidget.aspectRatio = 0;
                    applyPreviewRotation();
                    self.video_query = null;
                    updateCap();
                    fitHeight();
                    return;
                }
                const url = diskPath ? pathViewUrl(diskPath) : inputViewUrl(name);
                const ext = extensionOf(name);
                if (IMAGE_PREVIEW_EXT.has(ext)) {
                    videoEl.pause();
                    videoEl.removeAttribute("src");
                    videoEl.style.display = "none";
                    imgEl.style.display = "block";
                    imgEl.src = url;
                } else {
                    imgEl.removeAttribute("src");
                    imgEl.style.display = "none";
                    videoEl.style.display = "block";
                    videoEl.src = url;
                }
                applyPreviewRotation();
                self.refreshVideoQuery?.();
            };

            this.refreshVideoQuery = async function () {
                const diskPath = String(pathWidget?.value || "").trim();
                const filename = videoWidget?.value;
                if (!diskPath && !filename) {
                    self.video_query = null;
                    return;
                }
                const version = queryVersion;
                const params = diskPath
                    ? { path: diskPath }
                    : { filename, type: "input" };
                try {
                    const resp = await api.fetchApi(
                        "/smart_tools/load_video/query?" + new URLSearchParams(params)
                    );
                    const data = resp.ok ? await resp.json() : {};
                    if (version !== queryVersion) return;
                    self.video_query = data?.source ? data : null;
                    updateCap();
                } catch (_) {
                    if (version !== queryVersion) return;
                    self.video_query = null;
                    updateCap();
                }
            };

            if (videoWidget) {
                const original = videoWidget.callback;
                videoWidget.callback = function (value) {
                    const result = original?.call(this, value);
                    self.updatePreview();
                    return result;
                };
            }
            if (pathWidget) {
                const original = pathWidget.callback;
                pathWidget.callback = function (value) {
                    const result = original?.call(this, value);
                    self.updatePreview();
                    return result;
                };
            }
            if (h3Widget) {
                const original = h3Widget.callback;
                h3Widget.callback = function (value) {
                    const result = original?.call(this, value);
                    updateCap();
                    return result;
                };
            }
            for (const widget of [rateWidget, widthWidget, heightWidget, multipleWidget]) watchCapInput(widget);
            watchCapInput(capSecondsWidget);
            if (capWidget) {
                const original = capWidget.callback;
                capWidget.callback = function (value) {
                    const result = original?.apply(this, arguments);
                    snapCapWidget();
                    app.graph?.setDirtyCanvas?.(true, true);
                    return result;
                };
            }
            for (const widget of [startWidget, sliceWidget, overlapWidget]) {
                if (!widget) continue;
                const original = widget.callback;
                widget.callback = function (value) {
                    const result = original?.apply(this, arguments);
                    applyPreviewWindow();
                    return result;
                };
            }
            if (rotationWidget) {
                const original = rotationWidget.callback;
                rotationWidget.callback = function (value) {
                    const result = original?.apply(this, arguments);
                    applyPreviewRotation();
                    updateInfo();
                    return result;
                };
            }

            const prevWidgetChanged = this.onWidgetChanged;
            this.onWidgetChanged = function (name, value, oldValue, widget) {
                const result = prevWidgetChanged?.apply(this, arguments);
                if (name === "h3_compatible") updateCap();
                else if (name === "force_rate" || name === "multiple" || name === "cap_seconds") {
                    applyH3Settings();
                    applyCapFromSeconds();
                    app.graph?.setDirtyCanvas?.(true, true);
                } else if (name === "frame_load_cap") {
                    snapCapWidget();
                    app.graph?.setDirtyCanvas?.(true, true);
                } else if (name === "start_time" || name === "slice_index" || name === "overlap_frames") {
                    applyPreviewWindow();
                } else if (name === "rotation") {
                    applyPreviewRotation();
                }
                updateInfo();
                return result;
            };

            this.onDragOver = (e) => !!e?.dataTransfer?.types?.includes?.("Files");
            this.onDragDrop = function (e) {
                const file = e?.dataTransfer?.files?.[0];
                if (!file) return false;
                const path = droppedFilePath(e.dataTransfer, file);
                if (path) {
                    setVideoPath(path);
                } else {
                    const details = { name: file.name, size: file.size, lastModified: file.lastModified };
                    (async () => {
                        const resp = await api.fetchApi("/smart_tools/load_video/dropped_path", {
                            method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify(details),
                        });
                        if (resp.ok && resp.status !== 204) {
                            const data = await resp.json();
                            if (data.path) return setVideoPath(data.path);
                        }
                        await browseVideoPath();
                    })().catch(err => alert(err.message));
                }
                return true;
            };

            updateCap();
            this.updatePreview();
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            const h3 = this.widgets?.find(widget => widget.name === "h3_compatible");
            if (typeof h3?.value === "string") h3.value = h3.value === "H3";
            this.updatePreview?.();
            this.applyCapFromSeconds?.();
            return result;
        };
    },
});
