import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import modelUrl from './crop-doctor.onnx?url';
import labels from '../models/labels.json';

const imageSize = 224;
const classCount = Object.keys(labels).length;

env.wasm.numThreads = 1;
env.wasm.wasmPaths = { wasm: wasmUrl };

let sessionPromise;

function toTensor(image) {
  const { width, height } = image;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, width, height).data;
  canvas.width = canvas.height = 0;
  const resized = new Float32Array(imageSize * imageSize * 3);

  for (let row = 0; row < imageSize; row += 1) {
    const sourceRow = Math.max(0, Math.min(height - 1, (row + 0.5) * height / imageSize - 0.5));
    const top = Math.floor(sourceRow);
    const bottom = Math.min(top + 1, height - 1);
    const vertical = sourceRow - top;
    for (let column = 0; column < imageSize; column += 1) {
      const sourceColumn = Math.max(0, Math.min(width - 1, (column + 0.5) * width / imageSize - 0.5));
      const left = Math.floor(sourceColumn);
      const right = Math.min(left + 1, width - 1);
      const horizontal = sourceColumn - left;
      const topLeft = (top * width + left) * 4;
      const topRight = (top * width + right) * 4;
      const bottomLeft = (bottom * width + left) * 4;
      const bottomRight = (bottom * width + right) * 4;
      const target = (row * imageSize + column) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const upper = pixels[topLeft + channel] * (1 - horizontal) + pixels[topRight + channel] * horizontal;
        const lower = pixels[bottomLeft + channel] * (1 - horizontal) + pixels[bottomRight + channel] * horizontal;
        resized[target + channel] = (upper * (1 - vertical) + lower * vertical) / 255;
      }
    }
  }
  return new Tensor('float32', resized, [1, imageSize, imageSize, 3]);
}

export async function predict(image) {
  sessionPromise ??= InferenceSession.create(modelUrl, { executionProviders: ['wasm'] }).catch((error) => {
    sessionPromise = undefined;
    throw error;
  });
  const session = await sessionPromise;
  const outputs = await session.run({ [session.inputNames[0]]: toTensor(image) });
  const probabilities = outputs[session.outputNames[0]].data;
  if (probabilities.length !== classCount || !probabilities.every(Number.isFinite)) {
    throw new Error('The model output did not match the class labels.');
  }
  return Array.from(probabilities, (probability, index) => ({ name: labels[index], probability }))
    .sort((first, second) => second.probability - first.probability)
    .slice(0, 3);
}
