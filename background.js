let session = null;
let modelLoaded = false;
let modelReadyPromise = null;


console.log("SERVICE WORKER STARTED");

importScripts(chrome.runtime.getURL("model/ort.min.js"));

ort.env.wasm.wasmPaths = chrome.runtime.getURL("model/");
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

console.log("ORT TYPE:", typeof ort);

async function loadModel() {
    if (modelLoaded) return;
    if (session) return;

    const modelPath = chrome.runtime.getURL("model/phone_model.onnx");

    session = await ort.InferenceSession.create(modelPath);

    modelLoaded = true;
    console.log("ONNX model loaded");
}

function ensureModelLoaded() {
    if (!modelReadyPromise) {
        modelReadyPromise = loadModel();
    }
    return modelReadyPromise;
}

// function preprocessImage(image) {
//     const TARGET_HEIGHT = 32;

//     const canvas = new OffscreenCanvas(image.width, image.height);
//     const ctx = canvas.getContext("2d");
//     ctx.drawImage(image, 0, 0);

//     const ratio = TARGET_HEIGHT / image.height;
//     const newWidth = Math.floor(image.width * ratio);

//     const resizeCanvas = new OffscreenCanvas(newWidth, TARGET_HEIGHT);
//     const resizeCtx = resizeCanvas.getContext("2d");
//     resizeCtx.drawImage(canvas, 0, 0, newWidth, TARGET_HEIGHT);

//     const imgData = resizeCtx.getImageData(0, 0, newWidth, TARGET_HEIGHT);
//     const data = imgData.data;

//     const floatData = new Float32Array(TARGET_HEIGHT * newWidth);

//     for (let i = 0; i < TARGET_HEIGHT; i++) {
//         for (let j = 0; j < newWidth; j++) {
//             const idx = (i * newWidth + j) * 4;
//             const r = data[idx];
//             const g = data[idx + 1];
//             const b = data[idx + 2];

//             const gray = (r + g + b) / 3.0;
//             floatData[i * newWidth + j] = gray / 255.0;
//         }
//     }

//     return {
//         data: floatData,
//         width: newWidth
//     };
// }



function preprocessImage(imageBitmap) {
    const TARGET_HEIGHT = 32;
    const PADDING = 4; // add slight padding like training glyph margins

    const canvas = new OffscreenCanvas(imageBitmap.width, imageBitmap.height);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(imageBitmap, 0, 0);

    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imgData.data;

    let minX = canvas.width, minY = canvas.height;
    let maxX = 0, maxY = 0;

    // Detect dark pixels
    for (let y = 0; y < canvas.height; y++) {
        for (let x = 0; x < canvas.width; x++) {
            const idx = (y * canvas.width + x) * 4;
            const gray = (data[idx] + data[idx+1] + data[idx+2]) / 3;

            if (gray < 220) {
                minX = Math.min(minX, x);
                minY = Math.min(minY, y);
                maxX = Math.max(maxX, x);
                maxY = Math.max(maxY, y);
            }
        }
    }

    // Add padding
    minX = Math.max(0, minX - PADDING);
    minY = Math.max(0, minY - PADDING);
    maxX = Math.min(canvas.width - 1, maxX + PADDING);
    maxY = Math.min(canvas.height - 1, maxY + PADDING);

    const cropWidth = maxX - minX + 1;
    const cropHeight = maxY - minY + 1;

    const cropCanvas = new OffscreenCanvas(cropWidth, cropHeight);
    const cropCtx = cropCanvas.getContext("2d");

    cropCtx.drawImage(
        canvas,
        minX, minY, cropWidth, cropHeight,
        0, 0, cropWidth, cropHeight
    );

    // Resize to match training
    const ratio = TARGET_HEIGHT / cropHeight;
    const newWidth = Math.floor(cropWidth * ratio);

    const resizeCanvas = new OffscreenCanvas(newWidth, TARGET_HEIGHT);
    const resizeCtx = resizeCanvas.getContext("2d");
    resizeCtx.drawImage(cropCanvas, 0, 0, newWidth, TARGET_HEIGHT);

    const resizedData = resizeCtx.getImageData(0, 0, newWidth, TARGET_HEIGHT).data;
    const floatData = new Float32Array(TARGET_HEIGHT * newWidth);

    for (let i = 0; i < TARGET_HEIGHT; i++) {
        for (let j = 0; j < newWidth; j++) {
            const idx = (i * newWidth + j) * 4;
            const gray = (resizedData[idx] + resizedData[idx+1] + resizedData[idx+2]) / 3;
            floatData[i * newWidth + j] = gray / 255.0;
        }
    }

    return { data: floatData, width: newWidth };
}

function greedyDecode(logits) {
    const chars = ["0","1","2","3","4","5","6","7","8","9","+","-"];
    const blankIdx = 12;

    const T = logits.dims[0];
    const C = logits.dims[2];
    const data = logits.data;

    let result = "";
    let prev = -1;

    for (let t = 0; t < T; t++) {

        let maxIdx = 0;
        let maxVal = -Infinity;

        for (let c = 0; c < C; c++) {
            const val = data[t * C + c];
            if (val > maxVal) {
                maxVal = val;
                maxIdx = c;
            }
        }

        if (maxIdx !== blankIdx && maxIdx !== prev) {
            result += chars[maxIdx];
        }

        prev = maxIdx;
    }

    return result;
}

// chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {

//     if (message.type === "run-inference") {

//         (async () => {

//             await loadModel();

//             const img = new Image();
//             img.src = message.imageBase64;

//             img.onload = async () => {

//                 const processed = preprocessImage(img);

//                 const inputTensor = new ort.Tensor(
//                     "float32",
//                     processed.data,
//                     [1, 1, 32, processed.width]
//                 );

//                 const feeds = { input: inputTensor };

//                 const results = await session.run(feeds);

//                 const outputName = session.outputNames[0];
//                 const logits = results[outputName];

//                 const text = greedyDecode(logits);
//                 console.log("Logits dims:", logits.dims);
//                 console.log("First 20 values:", logits.data.slice(0, 20));

//                 sendResponse({ text: text });
//             };

//         })();

//         return true;
//     }
// });


// chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {

//     if (message.type === "run-inference") {

//         (async () => {

//             await loadModel();

//             const response = await fetch(message.imageBase64);
//             const blob = await response.blob();
//             const imageBitmap = await createImageBitmap(blob);

//             const processed = preprocessImage(imageBitmap);

//             const inputTensor = new ort.Tensor(
//                 "float32",
//                 processed.data,
//                 [1, 1, 32, processed.width]
//             );

//             const results = await session.run({ input: inputTensor });

//             const logits = results["logits"];

//             console.log("Logits dims:", logits.dims);

//             const text = greedyDecode(logits);

//             sendResponse({ text });

//         })();

//         return true;
//     }
// });

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {

    if (message.type === "run-inference") {

        handleInference(message)
            .then(result => sendResponse({ text: result }))
            .catch(err => {
                console.error(err);
                sendResponse({ text: "ERROR" });
            });

        return true;  // keep message channel open
    }
});

async function handleInference(message) {

    await ensureModelLoaded();

    const response = await fetch(message.imageBase64);
    const blob = await response.blob();
    const imageBitmap = await createImageBitmap(blob);

    const processed = preprocessImage(imageBitmap);

    const inputTensor = new ort.Tensor(
        "float32",
        processed.data,
        [1, 1, 32, processed.width]
    );

    const results = await session.run({ input: inputTensor });

    const logits = results["logits"];

    return greedyDecode(logits);
}