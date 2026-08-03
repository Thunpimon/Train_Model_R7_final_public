// const MODEL_PATH = './eff_b0_kfold_add_focal.onnx';
const MODEL_PATH = './eff_b0_kfold_add_focal_r2.onnx';
// const MODEL_PATH = './eff_b0_kfold_add_focal_r3_edit.onnx';
const IMAGE_SIZE = 640;
const CLASS_NAMES = ['Good', 'Out of Focus', 'Tracking Error', 'Over Saturated', 'No Star', 'Satellite'];
const LOW_CONFIDENCE_THRESHOLD = 0.6;

const upload = document.getElementById('upload');
const dropZone = document.getElementById('dropZone');
const runButton = document.getElementById('runButton');
const exportButton = document.getElementById('exportButton');
const clearButton = document.getElementById('clearButton');
const resultsGrid = document.getElementById('resultsGrid');
const modelStatus = document.getElementById('modelStatus');
const queueStatus = document.getElementById('queueStatus');
const processedCount = document.getElementById('processedCount');
const totalImages = document.getElementById('totalImages');
const avgConfidence = document.getElementById('avgConfidence');
const avgLatency = document.getElementById('avgLatency');
const dominantClass = document.getElementById('dominantClass');
const classDistribution = document.getElementById('classDistribution');
const cardTemplate = document.getElementById('resultCardTemplate');
const filterChips = document.getElementById('filterChips');
const filteredCount = document.getElementById('filteredCount');
const imageModal = document.getElementById('imageModal');
const modalImage = document.getElementById('modalImage');
const modalTitle = document.getElementById('modalTitle');
const modalCloseButton = document.getElementById('modalCloseButton');
const modalTopClass = document.getElementById('modalTopClass');
const modalTopConfidence = document.getElementById('modalTopConfidence');
const modalMeta = document.getElementById('modalMeta');
const modalRankList = document.getElementById('modalRankList');

let sessionPromise;
let queuedItems = [];
let inferenceResults = [];
let activeFilter = { type: 'all', value: 'all' };

init();

function init() {
    preloadModel();
    updateFilterChips();
    applyResultFilter();
    upload.addEventListener('change', (event) => addFiles(event.target.files));
    runButton.addEventListener('click', runBatchInference);
    exportButton.addEventListener('click', exportClassifiedImages);
    clearButton.addEventListener('click', clearAll);
    filterChips.addEventListener('click', (event) => {
        const chip = event.target.closest('.filter-chip');
        if (!chip) return;
        activeFilter = {
            type: chip.dataset.filterType,
            value: chip.dataset.filterValue,
        };
        updateFilterChips();
        applyResultFilter();
    });
    modalCloseButton.addEventListener('click', closeImageModal);
    imageModal.addEventListener('click', (event) => {
        if (event.target.matches('[data-close-modal]')) {
            closeImageModal();
        }
    });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && imageModal.classList.contains('is-open')) {
            closeImageModal();
        }
    });

    ['dragenter', 'dragover'].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.add('is-dragging');
        });
    });

    ['dragleave', 'drop'].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.remove('is-dragging');
        });
    });

    dropZone.addEventListener('drop', (event) => addFiles(event.dataTransfer.files));
}

async function preloadModel() {
    try {
        modelStatus.textContent = 'Loading model';
        // sessionPromise = ort.InferenceSession.create(MODEL_PATH);
        // await sessionPromise;
        // กำหนด Options เพื่อเปิดใช้งานการ์ดจอผ่าน WebGL และมี WASM เป็นตัวสำรอง
        const options = { 
            executionProviders: ['webgl', 'wasm'] 
        };
        
        // ใส่ options เข้าไปเป็นพารามิเตอร์ตัวที่ 2
        sessionPromise = ort.InferenceSession.create(MODEL_PATH, options);
        await sessionPromise;

        modelStatus.textContent = 'Model ready';
        modelStatus.classList.add('ready');
    } catch (error) {
        modelStatus.textContent = 'Model load failed';
        modelStatus.classList.add('error');
        showGridMessage(`Could not load model: ${error.message}`);
    }
}

function addFiles(fileList) {
    const imageFiles = Array.from(fileList).filter((file) => file.type.startsWith('image/'));
    if (imageFiles.length === 0) return;

    if (resultsGrid.classList.contains('empty-state')) {
        resultsGrid.classList.remove('empty-state');
        resultsGrid.innerHTML = '';
    }

    const newItems = imageFiles.map((file) => {
        const item = {
            id: crypto.randomUUID(),
            file,
            objectUrl: URL.createObjectURL(file),
            card: null,
            dimensions: null,
            prediction: null,
        };
        item.card = createResultCard(item);
        resultsGrid.appendChild(item.card);
        return item;
    });

    queuedItems = [...queuedItems, ...newItems];
    inferenceResults = [];
    activeFilter = { type: 'all', value: 'all' };
    updateControls();
    updateMetrics();
    updateFilterChips();
    applyResultFilter();
}

function createResultCard(item) {
    const card = cardTemplate.content.firstElementChild.cloneNode(true);
    card.dataset.state = 'queued';
    const thumb = card.querySelector('.thumb');
    thumb.src = item.objectUrl;
    thumb.alt = item.file.name;
    thumb.addEventListener('load', () => {
        item.dimensions = {
            width: thumb.naturalWidth,
            height: thumb.naturalHeight,
        };
        card.querySelector('.dimensions').textContent = formatDimensions(item.dimensions);
    }, { once: true });
    card.querySelector('.thumb-wrap').addEventListener('click', () => openImageModal(item));
    card.querySelector('.file-name').textContent = item.file.name;
    card.querySelector('.size').textContent = formatBytes(item.file.size);
    return card;
}

function openImageModal(item) {
    modalImage.src = item.objectUrl;
    modalImage.alt = item.file.name;
    modalTitle.textContent = item.file.name;
    renderModalPrediction(item);
    imageModal.classList.add('is-open');
    imageModal.setAttribute('aria-hidden', 'false');
    modalCloseButton.focus();
}

function closeImageModal() {
    imageModal.classList.remove('is-open');
    imageModal.setAttribute('aria-hidden', 'true');
    modalImage.removeAttribute('src');
    modalImage.alt = '';
    modalTitle.textContent = 'Image preview';
    modalTopClass.textContent = '-';
    modalTopConfidence.textContent = '-';
    modalMeta.textContent = '-';
    modalRankList.innerHTML = '<p>Run prediction to see all 6 quality groups.</p>';
}

async function runBatchInference() {
    if (queuedItems.length === 0) return;

    runButton.disabled = true;
    runButton.textContent = 'Running...';
    inferenceResults = [];
    queuedItems.forEach((item) => {
        item.card.dataset.state = 'queued';
        delete item.card.dataset.predictedClass;
        delete item.card.dataset.lowConfidence;
        item.card.classList.remove('low-confidence');
        item.prediction = null;
    });
    activeFilter = { type: 'all', value: 'all' };
    updateFilterChips();
    applyResultFilter();

    try {
        const session = await sessionPromise;
        const inputName = session.inputNames[0];
        const outputName = session.outputNames[0];

        for (const item of queuedItems) {
            setCardStatus(item.card, 'Processing', 'running');
            const imageElement = await loadImage(item.objectUrl);
            const tensor = preprocessImage(imageElement);
            const start = performance.now();
            const outputs = await session.run({ [inputName]: tensor });
            const latency = performance.now() - start;
            const scores = Array.from(outputs[outputName].data);
            const ranked = rankPredictions(scores);
            const result = { item, ranked, latency };

            inferenceResults.push(result);
            renderPrediction(result);
            updateMetrics();
            updateFilterChips();
            applyResultFilter();
        }
    } catch (error) {
        showGridMessage(`Inference failed: ${error.message}`);
    } finally {
        runButton.textContent = 'Run prediction';
        exportButton.textContent = 'Download .zip';
        updateControls();
    }
}

async function exportClassifiedImages() {
    const completedItems = getCompletedItems();
    if (completedItems.length === 0) return;

    exportButton.disabled = true;
    exportButton.textContent = 'Preparing .zip...';

    try {
        await downloadClassifiedImagesZip(completedItems);
    } catch (error) {
        alert(`Could not create zip file: ${error.message}`);
    } finally {
        exportButton.textContent = 'Download .zip';
        updateControls();
    }
}

async function downloadClassifiedImagesZip(completedItems) {
    if (!window.JSZip) {
        throw new Error('ZIP library is not available. Please check your internet connection and reload the page.');
    }

    const zip = new JSZip();
    CLASS_NAMES.forEach((className) => zip.folder(safeFolderName(className)));

    completedItems.forEach((item) => {
        const [top] = item.prediction.ranked;
        const folderName = safeFolderName(top.className);
        const fileName = uniqueExportFileName(item, completedItems);
        zip.folder(folderName).file(fileName, item.file);
    });

    zip.file('classification_manifest.csv', toCsv(buildManifestRows(completedItems)));
    const blob = await zip.generateAsync({ type: 'blob' });
    downloadBlob(blob, `astro-classified-${formatDateStamp(new Date())}.zip`);
}

function buildManifestRows(completedItems) {
    const rows = [
        [
            'file_name',
            'predicted_class',
            'top_confidence',
            ...CLASS_NAMES.map((className) => `confidence_${toColumnName(className)}`),
            'latency_ms',
            'width',
            'height',
            'size_bytes',
        ],
    ];

    completedItems.forEach((item) => {
        const { ranked, latency } = item.prediction;
        const [top] = ranked;
        const confidenceByClass = Object.fromEntries(
            ranked.map((prediction) => [prediction.className, prediction.probability]),
        );
        rows.push([
            item.file.name,
            top.className,
            top.probability.toFixed(6),
            ...CLASS_NAMES.map((className) => (confidenceByClass[className] ?? 0).toFixed(6)),
            latency.toFixed(0),
            item.dimensions?.width ?? '',
            item.dimensions?.height ?? '',
            item.file.size,
        ]);
    });

    return rows;
}

function preprocessImage(imageElement) {
    const canvas = document.createElement('canvas');
    canvas.width = IMAGE_SIZE;
    canvas.height = IMAGE_SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.drawImage(imageElement, 0, 0, IMAGE_SIZE, IMAGE_SIZE);

    const { data } = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
    const tensorData = new Float32Array(3 * IMAGE_SIZE * IMAGE_SIZE);
    const mean = [0.353340744972229, 0.353340744972229, 0.353340744972229];
    const std = [0.13850915431976318, 0.13850915431976318, 0.13850915431976318];
    const channelSize = IMAGE_SIZE * IMAGE_SIZE;

    for (let i = 0; i < channelSize; i += 1) {
        const r = data[i * 4] / 255;
        const g = data[i * 4 + 1] / 255;
        const b = data[i * 4 + 2] / 255;

        tensorData[i] = (r - mean[0]) / std[0];
        tensorData[i + channelSize] = (g - mean[1]) / std[1];
        tensorData[i + channelSize * 2] = (b - mean[2]) / std[2];
    }

    return new ort.Tensor('float32', tensorData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

function rankPredictions(scores) {
    const probabilities = softmax(scores);
    return probabilities
        .map((probability, index) => ({
            className: CLASS_NAMES[index] ?? `Class ${index}`,
            probability,
        }))
        .sort((a, b) => b.probability - a.probability)
        .slice(0, 6);
}

function softmax(values) {
    const maxValue = Math.max(...values);
    const exps = values.map((value) => Math.exp(value - maxValue));
    const sum = exps.reduce((total, value) => total + value, 0);
    return exps.map((value) => value / sum);
}

function renderPrediction({ item, ranked, latency }) {
    const [top] = ranked;
    const card = item.card;
    const isLowConfidence = top.probability < LOW_CONFIDENCE_THRESHOLD;
    item.prediction = { ranked, latency };
    card.dataset.state = 'done';
    card.dataset.predictedClass = top.className;
    card.dataset.lowConfidence = isLowConfidence ? 'true' : 'false';
    card.classList.toggle('low-confidence', isLowConfidence);
    card.querySelector('.top-class').textContent = top.className;
    card.querySelector('.top-confidence').textContent = `${formatPercent(top.probability)} confidence`;
    card.querySelector('.latency').textContent = `${latency.toFixed(0)} ms`;
    setCardStatus(card, 'Done', 'done');
}

function renderModalPrediction(item) {
    modalMeta.textContent = `${formatBytes(item.file.size)} | ${formatDimensions(item.dimensions)}`;

    if (!item.prediction) {
        modalTopClass.textContent = '-';
        modalTopConfidence.textContent = 'Prediction not run yet';
        modalRankList.innerHTML = '<p>Run prediction to see all 6 quality groups.</p>';
        return;
    }

    const { ranked, latency } = item.prediction;
    const [top] = ranked;
    modalTopClass.textContent = top.className;
    modalTopConfidence.textContent = `${formatPercent(top.probability)} confidence | ${latency.toFixed(0)} ms`;
    modalRankList.innerHTML = ranked.map((prediction, index) => `
        <div class="rank-row">
            <span>${index + 1}. ${prediction.className}</span>
            <strong>${formatPercent(prediction.probability)}</strong>
            <div class="bar" aria-hidden="true">
                <i style="width: ${Math.max(prediction.probability * 100, 2)}%"></i>
            </div>
        </div>
    `).join('');
}

function updateMetrics() {
    totalImages.textContent = queuedItems.length.toString();
    processedCount.textContent = `${inferenceResults.length} processed`;
    queueStatus.textContent = queuedItems.length === 0
        ? 'No images'
        : `${queuedItems.length} images queued`;

    if (inferenceResults.length === 0) {
        avgConfidence.textContent = '-';
        avgLatency.textContent = '-';
        dominantClass.textContent = '-';
        classDistribution.className = 'distribution empty';
        classDistribution.textContent = 'No predictions yet';
        return;
    }

    const topPredictions = inferenceResults.map((result) => result.ranked[0]);
    const averageConfidence = average(topPredictions.map((prediction) => prediction.probability));
    const averageLatency = average(inferenceResults.map((result) => result.latency));
    const classCounts = countBy(topPredictions, (prediction) => prediction.className);
    const [dominantName] = Object.entries(classCounts).sort((a, b) => b[1] - a[1])[0];

    avgConfidence.textContent = formatPercent(averageConfidence);
    avgLatency.textContent = `${averageLatency.toFixed(0)} ms`;
    dominantClass.textContent = dominantName;
    renderClassDistribution(classCounts);
}

function updateFilterChips() {
    const counts = getFilterCounts();
    const existingClassFilter = activeFilter.type === 'class' ? activeFilter.value : null;
    const classButtons = CLASS_NAMES.map((className) => {
        const count = counts.classes[className] ?? 0;
        const isActive = activeFilter.type === 'class' && activeFilter.value === className;
        return `
            <button class="filter-chip ${isActive ? 'active' : ''}" type="button" data-filter-type="class" data-filter-value="${className}">
                ${className} <span>${count}</span>
            </button>
        `;
    }).join('');

    if (existingClassFilter && !CLASS_NAMES.includes(existingClassFilter)) {
        activeFilter = { type: 'all', value: 'all' };
    }

    filterChips.innerHTML = `
        <button class="filter-chip ${activeFilter.type === 'all' ? 'active' : ''}" type="button" data-filter-type="all" data-filter-value="all">
            All <span>${counts.all}</span>
        </button>
        <button class="filter-chip warning ${activeFilter.type === 'low' ? 'active' : ''}" type="button" data-filter-type="low" data-filter-value="low">
            Low confidence &lt; 60% <span>${counts.low}</span>
        </button>
        ${classButtons}
    `;
}

function getFilterCounts() {
    const counts = {
        all: queuedItems.length,
        low: 0,
        classes: Object.fromEntries(CLASS_NAMES.map((className) => [className, 0])),
    };

    inferenceResults.forEach((result) => {
        const top = result.ranked[0];
        counts.classes[top.className] = (counts.classes[top.className] ?? 0) + 1;
        if (top.probability < LOW_CONFIDENCE_THRESHOLD) {
            counts.low += 1;
        }
    });

    return counts;
}

function applyResultFilter() {
    if (queuedItems.length === 0 || resultsGrid.classList.contains('empty-state')) {
        filteredCount.textContent = '0 shown';
        updateFilterChips();
        return;
    }

    let shown = 0;
    queuedItems.forEach((item) => {
        const shouldShow = matchesActiveFilter(item.card);
        item.card.hidden = !shouldShow;
        if (shouldShow) shown += 1;
    });

    filteredCount.textContent = `${shown} shown`;
    resultsGrid.classList.toggle('has-no-filtered-results', shown === 0);
}

function matchesActiveFilter(card) {
    if (activeFilter.type === 'all') return true;
    if (card.dataset.state !== 'done') return false;
    if (activeFilter.type === 'low') return card.dataset.lowConfidence === 'true';
    if (activeFilter.type === 'class') return card.dataset.predictedClass === activeFilter.value;
    return true;
}

function renderClassDistribution(classCounts) {
    const maxCount = Math.max(...Object.values(classCounts));
    classDistribution.className = 'distribution';
    classDistribution.innerHTML = CLASS_NAMES.map((className) => {
        const count = classCounts[className] ?? 0;
        const width = maxCount === 0 ? 0 : (count / maxCount) * 100;
        return `
            <div class="dist-row">
                <span>${className}</span>
                <strong>${count}</strong>
                <div class="bar" aria-hidden="true"><i style="width: ${width}%"></i></div>
            </div>
        `;
    }).join('');
}

function setCardStatus(card, text, state) {
    const pill = card.querySelector('.status-pill');
    pill.textContent = text;
    pill.dataset.state = state;
}

function updateControls() {
    runButton.disabled = queuedItems.length === 0 || modelStatus.classList.contains('error');
    exportButton.disabled = getCompletedItems().length === 0 || !window.JSZip;
    clearButton.disabled = queuedItems.length === 0;
}

function clearAll() {
    closeImageModal();
    queuedItems.forEach((item) => URL.revokeObjectURL(item.objectUrl));
    queuedItems = [];
    inferenceResults = [];
    activeFilter = { type: 'all', value: 'all' };
    upload.value = '';
    showGridMessage('Upload images to start testing the model');
    updateControls();
    updateMetrics();
    updateFilterChips();
    applyResultFilter();
}

function showGridMessage(message) {
    resultsGrid.className = 'results-grid empty-state';
    resultsGrid.innerHTML = `<p>${message}</p>`;
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('Could not read image'));
        image.src = src;
    });
}

function average(values) {
    return values.reduce((total, value) => total + value, 0) / values.length;
}

function countBy(values, getKey) {
    return values.reduce((counts, value) => {
        const key = getKey(value);
        counts[key] = (counts[key] ?? 0) + 1;
        return counts;
    }, {});
}

function formatPercent(value) {
    return `${(value * 100).toFixed(2)}%`;
}

function formatBytes(bytes) {
    if (bytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    const unitIndex = Math.floor(Math.log(bytes) / Math.log(1024));
    const value = bytes / Math.pow(1024, unitIndex);
    return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unitIndex]}`;
}

function formatDimensions(dimensions) {
    if (!dimensions) return 'Size pending';
    return `${dimensions.width} x ${dimensions.height}px`;
}

function getCompletedItems() {
    return queuedItems.filter((item) => item.prediction);
}

function safeFolderName(value) {
    return value.replace(/[<>:"/\\|?*]+/g, '-').trim();
}

function toColumnName(value) {
    return value.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
}

function uniqueExportFileName(item, allItems) {
    const sameNameIndex = allItems
        .filter((candidate) => candidate.file.name === item.file.name)
        .findIndex((candidate) => candidate.id === item.id);

    if (sameNameIndex <= 0) return item.file.name;

    const dotIndex = item.file.name.lastIndexOf('.');
    if (dotIndex <= 0) return `${item.file.name}-${sameNameIndex + 1}`;

    return `${item.file.name.slice(0, dotIndex)}-${sameNameIndex + 1}${item.file.name.slice(dotIndex)}`;
}

function toCsv(rows) {
    return rows
        .map((row) => row.map((value) => `"${String(value).replace(/"/g, '""')}"`).join(','))
        .join('\n');
}

function downloadBlob(blob, fileName) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}

function formatDateStamp(date) {
    const pad = (value) => String(value).padStart(2, '0');
    return [
        date.getFullYear(),
        pad(date.getMonth() + 1),
        pad(date.getDate()),
        '-',
        pad(date.getHours()),
        pad(date.getMinutes()),
    ].join('');
}
