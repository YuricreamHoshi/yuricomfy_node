import { app } from "../../../scripts/app.js";

const NODE_NAME = "artist_mixer_with_drag";
const CONFIG_WIDGET = "router_items";
const STYLE_ID = "artist-mixer-with-drag-styles";
const DEFAULT_ITEM = {
    enable: true,
    weight: 1,
    artist_name: "",
    layer_router: [0, 63],
    time_router: [0, 1],
};

function installStyles() {
    if (document.getElementById(STYLE_ID)) {
        return;
    }
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .artist-mixer-editor {
            box-sizing: border-box;
            width: 100%;
            min-height: 46px;
            overflow: hidden;
            pointer-events: none;
            padding: 7px 8px 8px;
            color: #e5e7eb;
            background: #20252d;
            font: 13px sans-serif;
        }
        .dom-widget:has(.artist-mixer-editor) {
            pointer-events: none !important;
        }
        .artist-mixer-toolbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            min-height: 30px;
            margin-bottom: 5px;
            border-bottom: 1px solid #3c4654;
            padding: 0 1px 5px;
        }
        .artist-mixer-toolbar-title {
            color: #d9e2ee;
            font-weight: 600;
            letter-spacing: .1px;
        }
        .artist-mixer-button {
            pointer-events: auto;
            border: 1px solid #566273;
            border-radius: 4px;
            padding: 4px 9px;
            color: #f4f7fb;
            background: #334154;
            cursor: pointer;
            font: inherit;
        }
        .artist-mixer-button:hover { background: #40536b; }
        .artist-mixer-button:disabled {
            opacity: .45;
            cursor: default;
        }
        .artist-mixer-button:focus-visible,
        .artist-mixer-handle:focus-visible,
        .artist-mixer-input:focus-visible {
            outline: 2px solid #65a9ff;
            outline-offset: 1px;
        }
        .artist-mixer-row {
            margin-top: 5px;
            border: 1px solid #3b4654;
            border-radius: 4px;
            padding: 7px 8px 8px;
            background: #252c35;
        }
        .artist-mixer-row-header {
            display: grid;
            grid-template-columns: auto minmax(110px, 1fr) 82px 30px 26px;
            align-items: center;
            gap: 6px;
            margin-bottom: 5px;
        }
        .artist-mixer-row-label {
            flex: 0 0 auto;
            color: #c6d0dd;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }
        .artist-mixer-field {
            display: flex;
            align-items: center;
            gap: 4px;
            min-width: 0;
        }
        .artist-mixer-field-label {
            color: #9eabb9;
            font-size: 10px;
            white-space: nowrap;
        }
        .artist-mixer-input {
            box-sizing: border-box;
            width: 100%;
            min-width: 0;
            pointer-events: auto;
            height: 26px;
            border: 1px solid #566273;
            border-radius: 4px;
            padding: 4px 7px;
            color: #f3f4f6;
            background: #151a20;
            font: inherit;
        }
        .artist-mixer-weight {
            padding-right: 4px;
            text-align: right;
        }
        .artist-mixer-enable {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 26px;
            pointer-events: auto;
            border: 0;
            padding: 0;
            color: #aeb9c6;
            background: transparent;
            cursor: pointer;
            font: inherit;
        }
        .artist-mixer-switch {
            position: relative;
            box-sizing: border-box;
            width: 30px;
            height: 16px;
            border: 1px solid #5b6674;
            border-radius: 8px;
            background: #343c46;
        }
        .artist-mixer-switch::after {
            content: "";
            position: absolute;
            top: 2px;
            left: 2px;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #a9b4c1;
            transition: left .12s ease, background .12s ease;
        }
        .artist-mixer-enable[aria-pressed="true"] { color: #dceaff; }
        .artist-mixer-enable[aria-pressed="true"] .artist-mixer-switch {
            border-color: #4d91dc;
            background: #2568ae;
        }
        .artist-mixer-enable[aria-pressed="true"] .artist-mixer-switch::after {
            left: 16px;
            background: #f0f7ff;
        }
        .artist-mixer-row.is-disabled { opacity: .62; }
        .artist-mixer-remove {
            width: 26px;
            height: 26px;
            padding: 0;
            color: #e5e7eb;
            background: #3a2528;
        }
        .artist-mixer-remove:hover { background: #583034; }
        .artist-mixer-range {
            margin: 6px 0 0;
        }
        .artist-mixer-range-header,
        .artist-mixer-range-endpoints {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .artist-mixer-range-header {
            margin-bottom: 3px;
            font-size: 12px;
        }
        .artist-mixer-range-label,
        .artist-mixer-range-value,
        .artist-mixer-range-endpoints { color: #b9c5d3; }
        .artist-mixer-range-value { color: #e5e7eb; font-variant-numeric: tabular-nums; }
        .artist-mixer-track {
            position: relative;
            pointer-events: auto;
            height: 14px;
            margin: 0 8px;
            border: 1px solid #687586;
            border-radius: 5px;
            background: #3a424d;
            cursor: pointer;
            touch-action: none;
        }
        .artist-mixer-selection {
            position: absolute;
            top: 0;
            bottom: 0;
            min-width: 2px;
            background: #3288ed;
            pointer-events: none;
        }
        .artist-mixer-handle {
            position: absolute;
            top: 50%;
            z-index: 1;
            width: 14px;
            height: 20px;
            margin: -10px 0 0 -7px;
            border: 1px solid #c7e1ff;
            border-radius: 4px;
            padding: 0;
            background: #e5f2ff;
            box-shadow: 0 0 0 1px #1c2026;
            cursor: ew-resize;
            touch-action: none;
        }
        .artist-mixer-handle:hover { background: #ffffff; }
        .artist-mixer-range-endpoints {
            margin-top: 2px;
            padding: 0 1px;
            font-size: 9px;
            font-variant-numeric: tabular-nums;
        }
    `;
    document.head.appendChild(style);
}

function copyDefaultItem() {
    return {
        enable: DEFAULT_ITEM.enable,
        weight: DEFAULT_ITEM.weight,
        artist_name: DEFAULT_ITEM.artist_name,
        layer_router: [...DEFAULT_ITEM.layer_router],
        time_router: [...DEFAULT_ITEM.time_router],
    };
}

function finiteNumber(value, fallback) {
    const number = Number(value);
    return Number.isFinite(number) ? number : fallback;
}

function normaliseRange(value, min, max, step, defaults) {
    let left = defaults[0];
    let right = defaults[1];
    if (Array.isArray(value) && value.length >= 2) {
        left = value[0];
        right = value[1];
    } else if (value && typeof value === "object") {
        left = value.left ?? value.start ?? left;
        right = value.right ?? value.end ?? right;
    }
    const quantise = (raw, fallback) => {
        const number = finiteNumber(raw, fallback);
        const stepped = min + Math.round((number - min) / step) * step;
        return Number(Math.max(min, Math.min(max, stepped)).toFixed(step < 1 ? 2 : 0));
    };
    left = quantise(left, defaults[0]);
    right = quantise(right, defaults[1]);
    return left <= right ? [left, right] : [right, left];
}

function normaliseItem(value) {
    const item = value && typeof value === "object" ? value : {};
    const rawEnable = item.enable ?? true;
    const enable = typeof rawEnable === "string"
        ? !["", "0", "false", "no", "off"].includes(rawEnable.trim().toLowerCase())
        : Boolean(rawEnable);
    return {
        enable,
        weight: finiteNumber(item.weight, 1),
        artist_name: String(item.artist_name ?? "").replace(/[\r\n]+/g, " ").trim(),
        layer_router: normaliseRange(item.layer_router, 0, 63, 1, [0, 63]),
        time_router: normaliseRange(item.time_router, 0, 1, 0.01, [0, 1]),
    };
}

function parseItems(value) {
    let parsed;
    try {
        parsed = JSON.parse(String(value || ""));
    } catch (_error) {
        parsed = null;
    }
    if (!Array.isArray(parsed) || parsed.length === 0) {
        return [copyDefaultItem()];
    }
    return parsed.map(normaliseItem);
}

function isArtistMixerNode(node) {
    return node?.constructor?.comfyClass === NODE_NAME
        || node?.comfyClass === NODE_NAME
        || node?.type === NODE_NAME;
}

function formatRangeValue(value, step) {
    return step < 1 ? Number(value).toFixed(2) : String(Math.round(value));
}

function createRangeSlider({ label, min, max, step, values, onChange }) {
    const wrapper = document.createElement("div");
    wrapper.className = "artist-mixer-range";
    let activeDrag = null;

    const header = document.createElement("div");
    header.className = "artist-mixer-range-header";
    const labelElement = document.createElement("span");
    labelElement.className = "artist-mixer-range-label";
    labelElement.textContent = label;
    const valueElement = document.createElement("span");
    valueElement.className = "artist-mixer-range-value";
    header.append(labelElement, valueElement);

    const track = document.createElement("div");
    track.className = "artist-mixer-track";
    const selection = document.createElement("div");
    selection.className = "artist-mixer-selection";
    const handles = [0, 1].map((index) => {
        const handle = document.createElement("button");
        handle.type = "button";
        handle.className = "artist-mixer-handle";
        handle.setAttribute("aria-label", `${label} ${index === 0 ? "left" : "right"} boundary`);
        handle.addEventListener("pointerdown", (event) => startDrag(index, event));
        handle.addEventListener("keydown", (event) => {
            let delta = 0;
            if (event.key === "ArrowLeft" || event.key === "ArrowDown") delta = -step;
            if (event.key === "ArrowRight" || event.key === "ArrowUp") delta = step;
            if (!delta) return;
            event.preventDefault();
            event.stopPropagation();
            updateValue(index, values[index] + delta);
        });
        track.appendChild(handle);
        return handle;
    });
    track.appendChild(selection);
    handles.forEach((handle) => track.appendChild(handle));

    const endpoints = document.createElement("div");
    endpoints.className = "artist-mixer-range-endpoints";
    const minElement = document.createElement("span");
    const maxElement = document.createElement("span");
    minElement.textContent = formatRangeValue(min, step);
    maxElement.textContent = formatRangeValue(max, step);
    endpoints.append(minElement, maxElement);
    wrapper.append(header, track, endpoints);

    function updateValue(index, rawValue) {
        const stepped = min + Math.round((finiteNumber(rawValue, values[index]) - min) / step) * step;
        const next = Number(Math.max(min, Math.min(max, stepped)).toFixed(step < 1 ? 2 : 0));
        if (index === 0) values[index] = Math.min(next, values[1]);
        else values[index] = Math.max(next, values[0]);
        render();
        onChange();
    }

    function updateFromClientX(index, clientX) {
        const rect = track.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        updateValue(index, min + ratio * (max - min));
    }

    function finishDrag(event) {
        if (!activeDrag) return;
        if (event?.pointerId != null && event.pointerId !== activeDrag.pointerId) return;
        const drag = activeDrag;
        activeDrag = null;
        window.removeEventListener("pointermove", drag.move);
        window.removeEventListener("pointerup", drag.end, true);
        window.removeEventListener("pointercancel", drag.end, true);
        document.removeEventListener("mouseup", drag.mouseEnd);
        window.removeEventListener("blur", drag.blurEnd);
        document.removeEventListener("visibilitychange", drag.visibilityEnd);
        drag.pointerTarget?.removeEventListener("lostpointercapture", drag.lostCapture);
        if (drag.pointerTarget?.releasePointerCapture && drag.pointerTarget.hasPointerCapture?.(drag.pointerId)) {
            drag.pointerTarget.releasePointerCapture(drag.pointerId);
        }
    }

    function startDrag(index, event) {
        if (!event.isPrimary || event.button !== 0) {
            finishDrag();
            return;
        }
        event.preventDefault();
        event.stopPropagation();
        const move = (moveEvent) => {
            if (!activeDrag || moveEvent.pointerId !== activeDrag.pointerId) return;
            moveEvent.preventDefault();
            updateFromClientX(index, moveEvent.clientX);
        };
        const end = (endEvent) => finishDrag(endEvent);
        const mouseEnd = () => finishDrag();
        const blurEnd = () => finishDrag();
        const visibilityEnd = () => {
            if (document.hidden) finishDrag();
        };
        const lostCapture = () => finishDrag();
        finishDrag();
        activeDrag = {
            pointerId: event.pointerId,
            pointerTarget: event.currentTarget,
            move,
            end,
            mouseEnd,
            blurEnd,
            visibilityEnd,
            lostCapture,
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", end, true);
        window.addEventListener("pointercancel", end, true);
        document.addEventListener("mouseup", mouseEnd);
        window.addEventListener("blur", blurEnd);
        document.addEventListener("visibilitychange", visibilityEnd);
        event.currentTarget?.addEventListener?.("lostpointercapture", lostCapture);
        if (event.currentTarget?.setPointerCapture && event.pointerId != null) {
            event.currentTarget.setPointerCapture(event.pointerId);
        }
        updateFromClientX(index, event.clientX);
    }

    track.addEventListener("pointerdown", (event) => {
        if (event.target !== track && event.target !== selection) return;
        const rect = track.getBoundingClientRect();
        const value = min + Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * (max - min);
        const index = Math.abs(values[0] - value) <= Math.abs(values[1] - value) ? 0 : 1;
        startDrag(index, event);
    });

    function render() {
        const leftPercent = ((values[0] - min) / (max - min)) * 100;
        const rightPercent = ((values[1] - min) / (max - min)) * 100;
        handles[0].style.left = `${leftPercent}%`;
        handles[1].style.left = `${rightPercent}%`;
        selection.style.left = `${leftPercent}%`;
        selection.style.width = `${Math.max(0, rightPercent - leftPercent)}%`;
        valueElement.textContent = `${formatRangeValue(values[0], step)} - ${formatRangeValue(values[1], step)}`;
    }

    render();
    return wrapper;
}

function hideConfigWidget(widget) {
    if (!widget) return;
    widget.options = { ...(widget.options || {}), serialize: true };
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) widget.inputEl.style.display = "none";
}

function setupNode(node) {
    if (node.__artistMixerEditor) return;
    installStyles();

    const configWidget = node.widgets?.find((widget) => widget.name === CONFIG_WIDGET);
    if (!configWidget || typeof node.addDOMWidget !== "function") return;
    hideConfigWidget(configWidget);

    const root = document.createElement("div");
    root.className = "artist-mixer-editor";
    root.addEventListener("contextmenu", (event) => {
        const graphCanvas = app.canvas;
        if (typeof graphCanvas?.processContextMenu !== "function") return;
        event.preventDefault();
        event.stopPropagation();
        graphCanvas.adjustMouseEvent?.(event);
        graphCanvas.selectNode?.(node);
        graphCanvas.bringToFront?.(node);
        graphCanvas.processContextMenu(node, event);
    });
    let editorHeight = 46;
    const domWidget = node.addDOMWidget("artist_mixer_editor", "artist_mixer_with_drag", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => editorHeight,
        getHeight: () => editorHeight,
    });
    const measureEditorHeight = () => {
        const rootStyle = getComputedStyle(root);
        let height = parseFloat(rootStyle.paddingTop) + parseFloat(rootStyle.paddingBottom);
        for (const child of root.children) {
            const style = getComputedStyle(child);
            height += child.offsetHeight;
            height += parseFloat(style.marginTop) + parseFloat(style.marginBottom);
        }
        return Math.max(46, Math.ceil(height + 2));
    };
    const updateDomWidgetSize = () => {
        if (!root.isConnected) return false;
        const domHost = root.closest(".dom-widget");
        if (domHost) domHost.style.pointerEvents = "none";
        const height = measureEditorHeight();
        editorHeight = height;
        root.style.setProperty("height", `${height}px`, "important");
        if (domWidget) domWidget.computeSize = () => [420, height];
        return true;
    };

    const editor = {
        items: parseItems(configWidget.value),
        resizeFrame: 0,
        sync() {
            for (const item of this.items) {
                const normalised = normaliseItem(item);
                item.enable = normalised.enable;
                item.weight = normalised.weight;
                item.artist_name = normalised.artist_name;
                item.layer_router.splice(0, item.layer_router.length, ...normalised.layer_router);
                item.time_router.splice(0, item.time_router.length, ...normalised.time_router);
            }
            configWidget.value = JSON.stringify(this.items);
            node.graph?.setDirtyCanvas(true, true);
        },
        resize() {
            if (this.resizeFrame) cancelAnimationFrame(this.resizeFrame);
            this.resizeFrame = requestAnimationFrame(() => {
                this.resizeFrame = 0;
                if (!updateDomWidgetSize()) return;
                const computed = node.computeSize();
                node.setSize([
                    Math.max(420, computed[0]),
                    Math.max(90, computed[1]),
                ]);
                node.graph?.setDirtyCanvas(true, true);
            });
        },
        render(shouldSync = true) {
            root.replaceChildren();
            const toolbar = document.createElement("div");
            toolbar.className = "artist-mixer-toolbar";
            const title = document.createElement("span");
            title.className = "artist-mixer-toolbar-title";
            title.textContent = "Artist routers";
            const addButton = document.createElement("button");
            addButton.type = "button";
            addButton.className = "artist-mixer-button";
            addButton.textContent = "+ Add artist";
            addButton.title = "Add an artist router";
            addButton.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                this.sync();
                this.items.push(copyDefaultItem());
                this.render(false);
                this.sync();
            });
            toolbar.append(title, addButton);
            root.appendChild(toolbar);

            this.items.forEach((item, itemIndex) => {
                const row = document.createElement("section");
                row.className = "artist-mixer-row";
                row.classList.toggle("is-disabled", !item.enable);
                const rowHeader = document.createElement("div");
                rowHeader.className = "artist-mixer-row-header";
                const rowLabel = document.createElement("span");
                rowLabel.className = "artist-mixer-row-label";
                rowLabel.textContent = `Artist ${itemIndex + 1}`;

                const enableButton = document.createElement("button");
                enableButton.type = "button";
                enableButton.className = "artist-mixer-enable";
                enableButton.setAttribute("aria-pressed", String(item.enable));
                enableButton.title = "Enable or disable this artist";
                const switchElement = document.createElement("span");
                switchElement.className = "artist-mixer-switch";
                switchElement.setAttribute("aria-hidden", "true");
                enableButton.setAttribute("aria-label", item.enable ? "Disable artist" : "Enable artist");
                enableButton.appendChild(switchElement);
                enableButton.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    item.enable = !item.enable;
                    row.classList.toggle("is-disabled", !item.enable);
                    enableButton.setAttribute("aria-pressed", String(item.enable));
                    enableButton.setAttribute("aria-label", item.enable ? "Disable artist" : "Enable artist");
                    this.sync();
                });

                const removeButton = document.createElement("button");
                removeButton.type = "button";
                removeButton.className = "artist-mixer-button artist-mixer-remove";
                removeButton.textContent = "x";
                removeButton.title = "Remove this artist router";
                removeButton.disabled = this.items.length <= 1;
                removeButton.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (this.items.length <= 1) return;
                    this.sync();
                    this.items.splice(itemIndex, 1);
                    this.render(false);
                    this.sync();
                });
                const artistField = document.createElement("label");
                artistField.className = "artist-mixer-field";
                const input = document.createElement("input");
                input.type = "text";
                input.className = "artist-mixer-input";
                input.value = item.artist_name;
                input.placeholder = "artist_name";
                input.title = "Artist name";
                input.setAttribute("aria-label", "artist_name");
                input.addEventListener("input", () => {
                    item.artist_name = input.value;
                    this.sync();
                });
                artistField.appendChild(input);

                const weightField = document.createElement("label");
                weightField.className = "artist-mixer-field";
                const weightLabel = document.createElement("span");
                weightLabel.className = "artist-mixer-field-label";
                weightLabel.textContent = "W";
                weightLabel.title = "Weight";
                const weightInput = document.createElement("input");
                weightInput.type = "number";
                weightInput.step = "0.01";
                weightInput.className = "artist-mixer-input artist-mixer-weight";
                weightInput.value = String(item.weight);
                weightInput.title = "Artist weight";
                weightInput.setAttribute("aria-label", "weight");
                weightInput.addEventListener("input", () => {
                    if (Number.isFinite(weightInput.valueAsNumber)) {
                        item.weight = weightInput.valueAsNumber;
                        this.sync();
                    }
                });
                weightInput.addEventListener("change", () => {
                    item.weight = finiteNumber(weightInput.value, 1);
                    weightInput.value = String(item.weight);
                    this.sync();
                });
                weightField.append(weightLabel, weightInput);
                rowHeader.append(rowLabel, artistField, weightField, enableButton, removeButton);

                row.appendChild(rowHeader);
                row.appendChild(createRangeSlider({
                    label: "layer_router",
                    min: 0,
                    max: 63,
                    step: 1,
                    values: item.layer_router,
                    onChange: () => this.sync(),
                }));
                row.appendChild(createRangeSlider({
                    label: "time_router",
                    min: 0,
                    max: 1,
                    step: 0.01,
                    values: item.time_router,
                    onChange: () => this.sync(),
                }));
                root.appendChild(row);
            });
            if (shouldSync) this.sync();
            this.resize();
        },
        load() {
            this.items = parseItems(configWidget.value);
            this.render(false);
        },
    };
    node.__artistMixerEditor = editor;
    const resizeObserver = new ResizeObserver(() => editor.resize());
    resizeObserver.observe(root);
    const originalRemoved = node.onRemoved;
    node.onRemoved = function () {
        resizeObserver.disconnect();
        if (editor.resizeFrame) cancelAnimationFrame(editor.resizeFrame);
        return originalRemoved?.apply(this, arguments);
    };
    editor.render(false);
}

app.registerExtension({
    name: "yuri.artist_mixer_with_drag",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME || nodeType.prototype.__artistMixerPatched) return;
        nodeType.prototype.__artistMixerPatched = true;

        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalCreated?.apply(this, arguments);
            setupNode(this);
            return result;
        };

        const originalConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function () {
            const result = originalConfigure?.apply(this, arguments);
            this.__artistMixerEditor?.load();
            return result;
        };
    },
    nodeCreated(node) {
        if (isArtistMixerNode(node)) setupNode(node);
    },
    loadedGraphNode(node) {
        if (!isArtistMixerNode(node)) return;
        setupNode(node);
        node.__artistMixerEditor?.load();
    },
});
