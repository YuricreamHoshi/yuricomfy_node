import { app } from "../../scripts/app.js";

const legacyNames = ["image", "image2"];
const nodeType = "YuriCloudGenerateText";
let supportsDynamicImages = false;

function isLegacyGenerator(node) {
    return node.type === nodeType && node.inputs?.some((input) => legacyNames.includes(input.name));
}

function graphNeedsMigration(graph) {
    return graph?.nodes?.some(isLegacyGenerator) || graph?.definitions?.subgraphs?.some(graphNeedsMigration);
}

function migrateGraph(graph) {
    const links = new Map((graph.links ?? []).map((link) => [Array.isArray(link) ? link[0] : link.id, link]));

    for (const node of graph.nodes ?? []) {
        if (!isLegacyGenerator(node)) continue;

        const connected = legacyNames
            .map((name) => node.inputs.find((input) => input.name === name))
            .filter((input) => input?.link != null);
        node.inputs = node.inputs.flatMap((input) => {
            if (!legacyNames.includes(input.name)) return [input];
            const index = connected.indexOf(input);
            if (index < 0) return [];
            const label = `image${index + 1}`;
            return [{ ...input, name: `images.${label}`, localized_name: label }];
        });

        for (const [index, input] of node.inputs.entries()) {
            const link = links.get(input.link);
            if (!link) continue;
            if (Array.isArray(link)) link[4] = index;
            else link.target_slot = index;
        }
    }

    for (const subgraph of graph.definitions?.subgraphs ?? []) migrateGraph(subgraph);
}

function trimSpareImageInputs(graph) {
    for (const node of graph.nodes) {
        if (node.type !== nodeType) continue;

        const lastConnected = node.inputs.findLastIndex((input, index) =>
            input.name.startsWith("images.") && node.getInputLink(index) != null,
        );
        const spareSlots = node.inputs.flatMap((input, index) =>
            index > lastConnected && input.name.startsWith("images.") ? [index] : [],
        );
        for (const index of spareSlots.slice(1).reverse()) node.removeInput(index);
    }
}

app.registerExtension({
    name: "Yuri.CloudGenerateText.ImageInputs",
    beforeRegisterNodeDef(_nodeClass, definition) {
        if (definition.name === nodeType) {
            supportsDynamicImages = definition.input.optional?.images?.[0] === "COMFY_AUTOGROW_V3";
        }
    },
    init() {
        const loadGraphData = app.loadGraphData;
        app.loadGraphData = async function (data, ...args) {
            if (!supportsDynamicImages) return loadGraphData.call(this, data, ...args);

            // Subgraphs are configured before the beforeConfigureGraph hook.
            if (graphNeedsMigration(data)) {
                data = structuredClone(data);
                migrateGraph(data);
            }
            const result = await loadGraphData.call(this, data, ...args);
            if (result !== false) {
                // Restoring adjacent text links can make Autogrow create an extra spare socket.
                trimSpareImageInputs(app.rootGraph);
                for (const subgraph of app.rootGraph.subgraphs.values()) trimSpareImageInputs(subgraph);
            }
            return result;
        };
    },
});
