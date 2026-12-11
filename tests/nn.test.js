// Run with: node --test tests/
// Checks the browser network (web/nn.js) against Keras and the full drawing pipeline.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const NN = require('../web/nn.js');

const MODEL_DIR = path.join(__dirname, '..', 'web', 'model');
const FIXTURES = path.join(__dirname, 'fixtures.json');
const trained = fs.existsSync(path.join(MODEL_DIR, 'weights.bin')) && fs.existsSync(FIXTURES);
const skip = trained ? false : 'run python train.py first';

function loadModel() {
  const spec = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, 'model.json'), 'utf8'));
  const buf = fs.readFileSync(path.join(MODEL_DIR, 'weights.bin'));
  return NN.makeModel(spec, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
}

const argmax = (a) => a.indexOf(Math.max(...a));
const toUnit = (img) => Float32Array.from(img, (v) => v / 255);

/* Paint a 28x28 MNIST image onto a size x size canvas, scaled up `k` times at (ox, oy). */
function paint(img, size, k, ox, oy) {
  const canvas = new Float32Array(size * size);
  for (let y = 0; y < 28 * k; y++)
    for (let x = 0; x < 28 * k; x++)
      canvas[(oy + y) * size + (ox + x)] = img[Math.floor(y / k) * 28 + Math.floor(x / k)] / 255;
  return canvas;
}

function centreOfMass(img) {
  let m = 0, cx = 0, cy = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const v = img[y * 28 + x]; m += v; cx += v * (x + 0.5); cy += v * (y + 0.5);
  }
  return [cx / m, cy / m];
}

test('preprocess returns null for a blank pad', () => {
  assert.equal(NN.preprocess(new Float32Array(280 * 280), 280, 280), null);
});

test('preprocess scales the drawing to 20px and centres it', () => {
  const g = new Float32Array(280 * 280);
  for (let y = 10; y < 110; y++) for (let x = 200; x < 250; x++) g[y * 280 + x] = 1; // 50 x 100 block in a corner
  const out = NN.preprocess(g, 280, 280);
  const rows = new Set(), cols = new Set();
  out.forEach((v, i) => { if (v > 0.5) { rows.add(Math.floor(i / 28)); cols.add(i % 28); } });
  assert.equal(rows.size, 20);
  assert.equal(cols.size, 10);
  const [cx, cy] = centreOfMass(out);
  assert.ok(Math.abs(cx - 14) <= 0.5 && Math.abs(cy - 14) <= 0.5, `centre of mass ${cx}, ${cy}`);
});

test('resize keeps the average brightness', () => {
  const src = Float32Array.from({ length: 100 * 60 }, (_, i) => (i * 7919) % 13 / 12);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  assert.ok(Math.abs(mean(NN.resize(src, 100, 60, 20, 12)) - mean(src)) < 1e-4);
});

test('makeModel rejects a weights file of the wrong size', () => {
  assert.throws(() => NN.makeModel({ params: 10, layers: [] }, new ArrayBuffer(8)), /Expected 10 weights/);
});

test('JS network gives the same probabilities as Keras', { skip }, () => {
  const model = loadModel(), fx = JSON.parse(fs.readFileSync(FIXTURES, 'utf8'));
  let worst = 0;
  fx.keras_probs.forEach((expected, i) => {
    const got = NN.predict(model, toUnit(fx.images[i]));
    expected.forEach((p, d) => { worst = Math.max(worst, Math.abs(p - got[d])); });
  });
  assert.ok(worst < 1e-4, `max difference ${worst}`);
});

test('JS network is accurate on raw MNIST test digits', { skip }, () => {
  const model = loadModel(), fx = JSON.parse(fs.readFileSync(FIXTURES, 'utf8'));
  const correct = fx.images.filter((img, i) => argmax(NN.predict(model, toUnit(img))) === fx.labels[i]).length;
  assert.ok(correct / fx.images.length >= 0.98, `accuracy ${correct}/${fx.images.length}`);
});

test('full pipeline: big digit drawn on the pad', { skip }, () => {
  const model = loadModel(), fx = JSON.parse(fs.readFileSync(FIXTURES, 'utf8'));
  const correct = fx.images.filter((img, i) =>
    argmax(NN.predict(model, NN.preprocess(paint(img, 280, 10, 0, 0), 280, 280))) === fx.labels[i]).length;
  assert.ok(correct / fx.images.length >= 0.97, `accuracy ${correct}/${fx.images.length}`);
});

test('full pipeline: small digit drawn off-centre', { skip }, () => {
  const model = loadModel(), fx = JSON.parse(fs.readFileSync(FIXTURES, 'utf8'));
  const correct = fx.images.filter((img, i) =>
    argmax(NN.predict(model, NN.preprocess(paint(img, 280, 4, 160, 10), 280, 280))) === fx.labels[i]).length;
  assert.ok(correct / fx.images.length >= 0.96, `accuracy ${correct}/${fx.images.length}`);
});
