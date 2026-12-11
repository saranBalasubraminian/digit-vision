/* Digit Vision UI: drawing pad, live prediction, confidence bars and the 28x28 preview. */
(function () {
  'use strict';
  const pad = document.getElementById('pad');
  const ctx = pad.getContext('2d', { willReadFrequently: true });
  const preview = document.getElementById('preview').getContext('2d');
  const digitEl = document.getElementById('digit');
  const confEl = document.getElementById('conf');
  const barsEl = document.getElementById('bars');
  const hintEl = document.getElementById('hint');
  const statusEl = document.getElementById('status');

  const bars = [];
  for (let d = 0; d < 10; d++) {
    const li = document.createElement('li');
    li.innerHTML = `<span>${d}</span><span class="track"><span class="fill"></span></span><span class="pct">0%</span>`;
    barsEl.appendChild(li);
    bars.push({ li, fill: li.querySelector('.fill'), pct: li.querySelector('.pct') });
  }

  let model = null, drawing = false, last = null, queued = false;

  function clear() {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, pad.width, pad.height);
    preview.clearRect(0, 0, 28, 28);
    hintEl.classList.remove('gone');
    digitEl.textContent = '?';
    confEl.textContent = model ? 'waiting for ink' : confEl.textContent;
    bars.forEach((b) => { b.fill.style.width = '0'; b.pct.textContent = '0%'; b.li.classList.remove('top'); });
  }

  function point(e) {
    const r = pad.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (pad.width / r.width), y: (e.clientY - r.top) * (pad.height / r.height) };
  }

  function stroke(a, b) {
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 20;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  function schedule() {
    if (queued || !model) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; run(); });
  }

  function run() {
    const { data, width, height } = ctx.getImageData(0, 0, pad.width, pad.height);
    const gray = new Float32Array(width * height);
    for (let i = 0; i < gray.length; i++) gray[i] = data[i * 4] / 255;
    const input = NN.preprocess(gray, width, height);
    if (!input) return;

    const img = preview.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(input[i] * 255);
      img.data.set([v, v, v, 255], i * 4);
    }
    preview.putImageData(img, 0, 0);

    const probs = NN.predict(model, input);
    let best = 0;
    for (let d = 1; d < 10; d++) if (probs[d] > probs[best]) best = d;
    digitEl.textContent = best;
    confEl.textContent = `${(probs[best] * 100).toFixed(1)}% sure`;
    bars.forEach((b, d) => {
      const p = probs[d] * 100;
      b.fill.style.width = `${p}%`;
      b.pct.textContent = p >= 10 ? `${p.toFixed(0)}%` : `${p.toFixed(1)}%`;
      b.li.classList.toggle('top', d === best);
    });
  }

  pad.addEventListener('pointerdown', (e) => {
    drawing = true;
    pad.setPointerCapture(e.pointerId);
    last = point(e);
    stroke(last, last);
    hintEl.classList.add('gone');
    schedule();
  });
  pad.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const p = point(e);
    stroke(last, p);
    last = p;
    schedule();
  });
  const stop = () => { drawing = false; last = null; };
  pad.addEventListener('pointerup', stop);
  pad.addEventListener('pointercancel', stop);
  document.getElementById('clear').addEventListener('click', clear);
  document.addEventListener('keydown', (e) => {
    if ((e.key === 'c' || e.key === 'C') && !e.ctrlKey && !e.metaKey) clear();
  });

  clear();
  NN.loadModel('model').then((m) => {
    model = m;
    const acc = m.spec.test_accuracy;
    statusEl.textContent = `Model loaded: ${m.spec.params.toLocaleString()} weights` +
      (acc ? `, ${(acc * 100).toFixed(2)}% accurate on 10,000 MNIST test digits it never saw during training.` : '.');
    confEl.textContent = 'waiting for ink';
  }).catch((err) => {
    statusEl.textContent = `Could not load the model (${err.message}). Serve this folder over HTTP, e.g. "python -m http.server" inside web/.`;
    statusEl.classList.add('error');
  });
})();
