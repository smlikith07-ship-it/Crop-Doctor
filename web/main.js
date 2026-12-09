import appleSample from '../app/samples/apple_healthy.jpg';
import cornSample from '../app/samples/corn_common_rust.jpg';
import tomatoSample from '../app/samples/tomato_late_blight.jpg';
import measures from '../data/disease_measures.json';
import history from '../models/history.json';
import './style.css';

const scanner = document.querySelector('#scan');
const photoInput = document.querySelector('#photo');
const uploadButton = document.querySelector('#upload');
const cameraButton = document.querySelector('#take-photo');
const dropZone = document.querySelector('#drop-zone');
const camera = document.querySelector('#camera');
const cameraStatus = document.querySelector('#camera-status');
const captureButton = document.querySelector('#capture');
const video = camera.querySelector('video');
const preview = document.querySelector('#preview');
const previewImage = preview.querySelector('img');
const result = document.querySelector('#result');
const status = document.querySelector('#status');
const scanButtons = [uploadButton, cameraButton];
const samples = [
  ['Apple — Healthy', appleSample],
  ['Corn — Common Rust', cornSample],
  ['Tomato — Late Blight', tomatoSample],
];

let scanning = false;
let previewUrl;
let cameraRequest = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function percentage(probability, digits = 1) {
  return `${(probability * 100).toFixed(digits)}%`;
}

function showStatus(text, error = false) {
  status.textContent = text;
  status.classList.toggle('error', error);
}

function showNotice(title, detail, className = '') {
  const notice = element('div', '', `notice ${className}`.trim());
  notice.append(element('h3', title), element('p', detail));
  result.replaceChildren(notice);
}

function actionCard(title, steps, listTag) {
  const card = element('article', '', 'panel');
  const list = element(listTag);
  list.append(...steps.map((step) => element('li', step)));
  card.append(element('h3', title), list);
  return card;
}

function showResult(predictions) {
  const [{ name, probability }] = predictions;
  const confidence = percentage(probability);
  if (probability < 0.4) {
    showNotice(`Not a recognizable leaf photo (${confidence} confidence)`, 'Try one sharply focused leaf against a plain background in even daylight.', 'non-leaf');
    return;
  }
  if (probability < 0.6) {
    showNotice(`Low confidence (${confidence})`, 'No treatment steps are shown. Retake the photo in even light or consult a local agronomist.');
    return;
  }
  const entry = measures.classes[name];
  if (!entry) {
    showNotice('Guidance entry unavailable', `The most likely match was ${name} (${confidence}), but no guidance is available.`);
    return;
  }

  const diagnosis = element('div', '', 'diagnosis');
  const matches = element('ol', '', 'predictions');
  for (const match of predictions) {
    const description = `${match.name} — ${percentage(match.probability)}`;
    const row = element('li', description);
    const progress = element('progress');
    progress.max = 1;
    progress.value = match.probability;
    progress.setAttribute('aria-label', description);
    row.append(progress);
    matches.append(row);
  }
  diagnosis.append(
    element('h3', `Diagnosis Result: ${entry.disease_name}`),
    element('p', `Crop: ${entry.crop} · ${confidence} confidence · Severity: ${entry.severity} · Pathogen: ${entry.pathogen_type}`),
    element('strong', 'Top three matches'),
    matches,
  );
  const actions = element('div', '', 'action-grid');
  actions.append(
    actionCard('Do this week', entry.immediate_measures, 'ol'),
    actionCard('Prevent next season', entry.prevention_measures, 'ul'),
  );
  result.replaceChildren(diagnosis, actions);
}

async function decodePhoto(file) {
  if (file.size > 200 * 1024 * 1024) throw new Error('Choose a photo under 200 MB.');
  const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const jpeg = [255, 216, 255].every((byte, index) => byte === bytes[index]);
  const png = [137, 80, 78, 71, 13, 10, 26, 10].every((byte, index) => byte === bytes[index]);
  if (!jpeg && !png) throw new Error('Choose a valid JPG or PNG photo.');

  try {
    return await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none' });
  } catch {
    throw new Error('This photo could not be read. Choose another JPG or PNG.');
  }
}

async function scan(loadPhoto, name) {
  if (scanning) return;
  scanning = true;
  for (const button of scanButtons) button.disabled = true;
  dropZone.classList.remove('is-over');
  result.replaceChildren();
  preview.hidden = true;
  previewImage.removeAttribute('src');
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  showStatus('Reading leaf photo…');

  let bitmap;
  try {
    const file = await loadPhoto();
    bitmap = await decodePhoto(file);
    if (bitmap.width * bitmap.height > 32_000_000) {
      throw new Error('This photo is too large to scan in the browser. Resize it below 32 megapixels and try again.');
    }
    previewUrl = URL.createObjectURL(file);
    previewImage.src = previewUrl;
    preview.querySelector('figcaption').textContent = name;
    preview.hidden = false;
    showStatus('Analyzing leaf photo… The first scan loads the model.');
    try {
      const { predict } = await import('./inference.js');
      showResult(await predict(bitmap));
      showStatus('Analysis complete.');
    } catch {
      showStatus('The model could not analyze this photo. Try again or use a browser with WebAssembly support.', true);
    }
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    bitmap?.close();
    scanning = false;
    for (const button of scanButtons) button.disabled = false;
  }
}

uploadButton.addEventListener('click', () => photoInput.click());
photoInput.addEventListener('change', () => {
  const [file] = photoInput.files;
  photoInput.value = '';
  if (file) scan(() => file, file.name);
});

dropZone.addEventListener('dragover', (event) => {
  event.preventDefault();
  if (!scanning) dropZone.classList.add('is-over');
});
dropZone.addEventListener('dragleave', (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('is-over');
});
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('is-over');
  const [file] = event.dataTransfer.files;
  if (file) scan(() => file, file.name);
});

function stopCamera() {
  for (const track of video.srcObject?.getTracks() ?? []) track.stop();
  video.srcObject = null;
}

cameraButton.addEventListener('click', async () => {
  const request = ++cameraRequest;
  captureButton.disabled = true;
  cameraStatus.textContent = 'Waiting for camera permission…';
  camera.showModal();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } } });
    if (request !== cameraRequest || !camera.open) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    video.srcObject = stream;
    await video.play();
    if (request === cameraRequest && camera.open) {
      captureButton.disabled = false;
      cameraStatus.textContent = '';
    }
  } catch {
    if (request === cameraRequest && camera.open) {
      stopCamera();
      cameraStatus.textContent = 'Camera unavailable. Allow camera access or upload a photo instead.';
    }
  }
});

camera.addEventListener('close', () => {
  cameraRequest += 1;
  stopCamera();
});

captureButton.addEventListener('click', () => {
  const request = cameraRequest;
  captureButton.disabled = true;
  const frame = document.createElement('canvas');
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  frame.getContext('2d').drawImage(video, 0, 0);
  frame.toBlob((photo) => {
    if (request !== cameraRequest || !camera.open) return;
    if (!photo) {
      cameraStatus.textContent = 'Could not take a photo. Try again or upload one instead.';
      captureButton.disabled = false;
      return;
    }
    camera.close();
    scan(() => photo, 'Camera photo');
  }, 'image/jpeg', 0.94);
});

for (const [name, url] of samples) {
  const card = element('article', '', 'sample');
  const image = element('img');
  const body = element('div', '', 'sample-body');
  const button = element('button', 'Scan sample', 'button');
  image.src = url;
  image.alt = name;
  image.loading = 'lazy';
  button.type = 'button';
  button.setAttribute('aria-label', `Scan sample: ${name}`);
  button.addEventListener('click', () => {
    scanner.scrollIntoView();
    scan(async () => {
      const response = await fetch(url).catch(() => null);
      if (!response?.ok) throw new Error('This sample could not be loaded. Try again or choose another photo.');
      return response.blob();
    }, name);
  });
  scanButtons.push(button);
  body.append(element('h3', name), button);
  card.append(image, body);
  document.querySelector('#sample-cards').append(card);
}

document.querySelector('#model-metrics').textContent = `Held-out validation accuracy: ${percentage(history.val_accuracy, 2)} (top three: ${percentage(history.val_top3_accuracy, 2)}).`;
document.querySelector('#review-note').hidden = measures.reviewed;
