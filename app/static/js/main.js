'use strict';

const CLASS_COLORS = {
  Benign: '#f59e0b',
  Malignant: '#ef4444',
  Normal: '#22c55e',
};
const CLASS_ICONS = { Benign: 'B', Malignant: 'M', Normal: 'N' };

const $ = id => document.getElementById(id);
const dropZone = $('dropZone');
const fileInput = $('fileInput');
const previewWrap = $('previewWrap');
const previewImg = $('previewImg');
const clearBtn = $('clearBtn');
const analyzeBtn = $('analyzeBtn');
const btnText = $('btnText');
const spinner = $('spinner');
const resultCard = $('resultCard');
const unknownCard = $('unknownCard');
const unknownMsg = $('unknownMsg');
const unknownMetrics = $('unknownMetrics');
const resultBadge = $('resultBadge');
const resultClass = $('resultClass');
const resultConf = $('resultConf');
const doctorNote = $('doctorNote');
const resultImg = $('resultImg');
const heatmapImg = $('heatmapImg');
const overlayImg = $('overlayImg');
const lungWindowImg = $('lungWindowImg');
const pseudoHistoImg = $('pseudoHistoImg');
const edgeMapImg = $('edgeMapImg');
const confBadge = $('confBadge');
const confBadgeIcon = $('confBadgeIcon');
const confBadgeText = $('confBadgeText');
const probBars = $('probBars');
const errorCard = $('errorCard');
const errorMsg = $('errorMsg');
const resetBtn = $('resetBtn');
const downloadBtn = $('downloadBtn');
const errorResetBtn = $('errorResetBtn');
const unknownResetBtn = $('unknownResetBtn');

let selectedFile = null;
let lastResult = null;

fileInput.addEventListener('change', e => handleFile(e.target.files[0]));
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
dropZone.addEventListener('click', e => { if (e.target.tagName !== 'BUTTON') fileInput.click(); });

function handleFile(file) {
  if (!file) return;
  const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp', 'image/tiff', 'image/gif'];
  if (!allowed.includes(file.type) && !/\.(jpe?g|png|bmp|tiff?|gif)$/i.test(file.name)) {
    showError('Invalid file type. Please upload a JPG, PNG, BMP, or TIFF CT image.');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError('File is too large. Maximum upload size is 20 MB.');
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    previewWrap.classList.remove('hidden');
    dropZone.classList.add('hidden');
    analyzeBtn.disabled = false;
    hidePanels();
  };
  reader.readAsDataURL(file);
}

clearBtn.addEventListener('click', resetUpload);
resetBtn.addEventListener('click', resetUpload);
errorResetBtn.addEventListener('click', resetUpload);
unknownResetBtn.addEventListener('click', resetUpload);

function hidePanels() {
  resultCard.classList.add('hidden');
  errorCard.classList.add('hidden');
  unknownCard.classList.add('hidden');
}

function resetUpload() {
  selectedFile = null;
  lastResult = null;
  fileInput.value = '';
  previewImg.src = '';
  previewWrap.classList.add('hidden');
  dropZone.classList.remove('hidden');
  analyzeBtn.disabled = true;
  hidePanels();
}

analyzeBtn.addEventListener('click', analyzeImage);

async function analyzeImage() {
  if (!selectedFile) return;
  setLoading(true, 'Analyzing CT Scan...');
  hidePanels();
  const formData = new FormData();
  formData.append('file', selectedFile);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);
  try {
    const res = await fetch('/predict', { method: 'POST', body: formData, signal: controller.signal });
    clearTimeout(timer);
    const data = await res.json();
    if (!res.ok) return showError(data.error || 'Unexpected server error.');
    if (data.unknown || data.accepted === false) return renderUnknown(data);
    renderResult(data);
  } catch (err) {
    clearTimeout(timer);
    showError(err.name === 'AbortError' ? 'Request timed out. If training/loading is slow, try again.' : 'Server error. Please check the terminal.');
  } finally {
    setLoading(false);
  }
}

function renderUnknown(data) {
  lastResult = data;
  unknownMsg.textContent = `${data.message || 'Unknown image not accepted.'} ${data.rejection_reason ? '(' + data.rejection_reason + ')' : ''}`;
  unknownMetrics.innerHTML = '';
  const metrics = data.validation_metrics || {};
  Object.entries(metrics).forEach(([key, value]) => {
    const item = document.createElement('span');
    item.textContent = `${key.replaceAll('_', ' ')}: ${value}`;
    unknownMetrics.appendChild(item);
  });
  unknownCard.classList.remove('hidden');
  unknownCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderConfBadge(confPct) {
  confBadge.classList.remove('hidden', 'high', 'medium', 'low');
  if (confPct >= 85) {
    confBadge.classList.add('high');
    confBadgeIcon.textContent = 'HIGH CONFIDENCE';
    confBadgeText.textContent = `${confPct.toFixed(1)}% — strong model agreement; confirm clinically.`;
  } else if (confPct >= 60) {
    confBadge.classList.add('medium');
    confBadgeIcon.textContent = 'MODERATE CONFIDENCE';
    confBadgeText.textContent = `${confPct.toFixed(1)}% — review with radiologist/specialist.`;
  } else {
    confBadge.classList.add('low');
    confBadgeIcon.textContent = 'LOW CONFIDENCE';
    confBadgeText.textContent = `${confPct.toFixed(1)}% — uncertain, do not use without expert review.`;
  }
}

function renderResult(data) {
  lastResult = data;
  const cls = data.predicted_class;
  const confPct = data.confidence * 100;
  const color = CLASS_COLORS[cls] || '#6366f1';
  resultCard.className = `card result-card ${cls.toLowerCase()}`;
  resultBadge.textContent = CLASS_ICONS[cls] || 'AI';
  resultBadge.style.borderColor = color;
  resultBadge.style.color = color;
  resultClass.textContent = cls;
  resultConf.textContent = `Confidence: ${confPct.toFixed(1)}%`;
  doctorNote.textContent = data.explanation || '';

  resultImg.src = data.image_url;
  heatmapImg.src = data.heatmap_url;
  overlayImg.src = data.overlay_url;
  lungWindowImg.src = data.lung_window_url;
  pseudoHistoImg.src = data.pseudo_histo_url;
  edgeMapImg.src = data.edge_map_url;

  renderConfBadge(confPct);
  renderProbBars(data.probabilities || {}, cls);
  resultCard.classList.remove('hidden');
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderProbBars(probabilities, selected) {
  probBars.innerHTML = '';
  Object.entries(probabilities).sort((a, b) => b[1] - a[1]).forEach(([name, prob]) => {
    const pct = (prob * 100).toFixed(1);
    const c = CLASS_COLORS[name] || '#6366f1';
    const row = document.createElement('div');
    row.className = 'prob-row';
    row.innerHTML = `
      <span class="prob-label">${name}</span>
      <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:0%;background:${c}"></div></div>
      <span class="prob-value">${pct}%</span>`;
    if (name === selected) row.classList.add('top');
    probBars.appendChild(row);
    setTimeout(() => row.querySelector('.prob-bar-fill').style.width = `${pct}%`, 50);
  });
}

downloadBtn.addEventListener('click', async () => {
  if (!lastResult) return;
  downloadBtn.disabled = true;
  downloadBtn.textContent = 'Generating PDF...';
  try {
    const res = await fetch('/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(lastResult),
    });
    if (!res.ok) {
      const err = await res.json();
      alert(err.error || 'PDF generation failed.');
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'lung_cancer_detection_report.pdf';
    a.click();
    URL.revokeObjectURL(url);
  } catch {
    alert('Failed to generate report. Please try again.');
  } finally {
    downloadBtn.disabled = false;
    downloadBtn.textContent = 'Download PDF Report';
  }
});

function showError(msg) {
  errorMsg.textContent = msg;
  errorCard.classList.remove('hidden');
  errorCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function setLoading(on, label = 'Analyze CT Scan') {
  analyzeBtn.disabled = on;
  btnText.textContent = on ? label : 'Analyze CT Scan';
  spinner.classList.toggle('hidden', !on);
}
