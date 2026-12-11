/* Digit Vision neural network: a plain-JavaScript forward pass for the CNN trained in
   train.py, plus MNIST-style preprocessing of a hand-drawn image. No libraries.
   Works in the browser (window.NN) and in Node (require), so tests run the same code. */
(function (root) {
  'use strict';

  const ACT = {
    relu: (a) => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; },
    linear: (a) => a,
    softmax: (a) => {
      let max = -Infinity, sum = 0;
      for (const v of a) max = Math.max(max, v);
      for (let i = 0; i < a.length; i++) sum += (a[i] = Math.exp(a[i] - max));
      for (let i = 0; i < a.length; i++) a[i] /= sum;
      return a;
    },
  };

  const view = (w, ref) => w.subarray(ref.offset, ref.offset + ref.shape.reduce((p, n) => p * n, 1));

  /* Activations are stored row-major as [height][width][channels], matching Keras. */
  function conv2d(a, [h, w, c], L, weights) {
    const [kh, kw, ci, co] = L.kernel.shape;
    if (ci !== c) throw new Error(`conv2d expects ${ci} channels, got ${c}`);
    const K = view(weights, L.kernel), B = view(weights, L.bias);
    const oh = h - kh + 1, ow = w - kw + 1, out = new Float32Array(oh * ow * co);
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const ob = (y * ow + x) * co;
        out.set(B, ob);
        for (let i = 0; i < kh; i++) {
          for (let j = 0; j < kw; j++) {
            const ab = ((y + i) * w + (x + j)) * c, kb = (i * kw + j) * ci;
            for (let k = 0; k < ci; k++) {
              const v = a[ab + k];
              if (v === 0) continue;
              const kk = (kb + k) * co;
              for (let o = 0; o < co; o++) out[ob + o] += v * K[kk + o];
            }
          }
        }
      }
    }
    return [ACT[L.activation](out), [oh, ow, co]];
  }

  function maxpool(a, [h, w, c], L) {
    const s = L.size, oh = Math.floor(h / s), ow = Math.floor(w / s), out = new Float32Array(oh * ow * c);
    for (let y = 0; y < oh; y++)
      for (let x = 0; x < ow; x++)
        for (let k = 0; k < c; k++) {
          let m = -Infinity;
          for (let i = 0; i < s; i++)
            for (let j = 0; j < s; j++) m = Math.max(m, a[((y * s + i) * w + (x * s + j)) * c + k]);
          out[(y * ow + x) * c + k] = m;
        }
    return [out, [oh, ow, c]];
  }

  function dense(a, shape, L, weights) {
    const [n, units] = L.kernel.shape;
    if (n !== a.length) throw new Error(`dense expects ${n} inputs, got ${a.length}`);
    const K = view(weights, L.kernel), out = Float32Array.from(view(weights, L.bias));
    for (let i = 0; i < n; i++) {
      const v = a[i];
      if (v === 0) continue;
      const kb = i * units;
      for (let o = 0; o < units; o++) out[o] += v * K[kb + o];
    }
    return [ACT[L.activation](out), [units]];
  }

  const LAYERS = { conv2d, maxpool, dense, flatten: (a, shape) => [a, [a.length]] };

  /* input: Float32Array(784), 0 = background, 1 = ink. Returns 10 probabilities. */
  function predict(model, input) {
    let a = input, shape = model.spec.input.slice();
    for (const L of model.spec.layers) {
      const fn = LAYERS[L.type];
      if (!fn) throw new Error(`Unknown layer type: ${L.type}`);
      if (L.activation && !ACT[L.activation]) throw new Error(`Unknown activation: ${L.activation}`);
      [a, shape] = fn(a, shape, L, model.weights);
    }
    return a;
  }

  /* Area-average resize (good for both shrinking and enlarging). */
  function resize(src, sw, sh, dw, dh) {
    const out = new Float32Array(dw * dh), fx = sw / dw, fy = sh / dh;
    for (let dy = 0; dy < dh; dy++) {
      const y0 = dy * fy, y1 = y0 + fy;
      for (let dx = 0; dx < dw; dx++) {
        const x0 = dx * fx, x1 = x0 + fx;
        let sum = 0;
        for (let sy = Math.floor(y0); sy < Math.min(sh, Math.ceil(y1)); sy++) {
          const wy = Math.min(y1, sy + 1) - Math.max(y0, sy);
          for (let sx = Math.floor(x0); sx < Math.min(sw, Math.ceil(x1)); sx++)
            sum += src[sy * sw + sx] * wy * (Math.min(x1, sx + 1) - Math.max(x0, sx));
        }
        out[dy * dw + dx] = sum / (fx * fy);
      }
    }
    return out;
  }

  /* Turn a grayscale drawing (values 0-1, ink = 1) of any size into a 28x28 MNIST-style
     image: crop to the ink, scale the longer side to 20px, then centre by centre of mass.
     Returns null when nothing is drawn. */
  function preprocess(gray, width, height) {
    let minX = width, minY = height, maxX = -1, maxY = -1;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++)
        if (gray[y * width + x] > 0.05) {
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
        }
    if (maxX < 0) return null;

    const cw = maxX - minX + 1, ch = maxY - minY + 1;
    const crop = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) crop[y * cw + x] = gray[(minY + y) * width + (minX + x)];

    const scale = 20 / Math.max(cw, ch);
    const tw = Math.max(1, Math.round(cw * scale)), th = Math.max(1, Math.round(ch * scale));
    const patch = resize(crop, cw, ch, tw, th);

    let mass = 0, mx = 0, my = 0;
    for (let y = 0; y < th; y++)
      for (let x = 0; x < tw; x++) {
        const v = patch[y * tw + x];
        mass += v; mx += v * (x + 0.5); my += v * (y + 0.5);
      }
    const ox = Math.round(14 - mx / mass), oy = Math.round(14 - my / mass);

    const out = new Float32Array(784);
    for (let y = 0; y < th; y++)
      for (let x = 0; x < tw; x++) {
        const X = x + ox, Y = y + oy;
        if (X >= 0 && X < 28 && Y >= 0 && Y < 28) out[Y * 28 + X] = Math.min(1, patch[y * tw + x]);
      }
    return out;
  }

  function makeModel(spec, buffer) {
    const weights = new Float32Array(buffer);
    if (weights.length !== spec.params) throw new Error(`Expected ${spec.params} weights, got ${weights.length}`);
    return { spec, weights };
  }

  async function loadModel(base) {
    const [spec, buffer] = await Promise.all([
      fetch(`${base}/model.json`).then((r) => { if (!r.ok) throw new Error(`model.json: HTTP ${r.status}`); return r.json(); }),
      fetch(`${base}/weights.bin`).then((r) => { if (!r.ok) throw new Error(`weights.bin: HTTP ${r.status}`); return r.arrayBuffer(); }),
    ]);
    return makeModel(spec, buffer);
  }

  const api = { predict, preprocess, resize, makeModel, loadModel };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NN = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
