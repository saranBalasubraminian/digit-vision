# Digit Vision

Draw a digit and watch a neural network guess it, live, in your browser.

**[▶ Try it live](https://saranbalasubraminian.github.io/digit-vision/)**

A convolutional neural network trained on MNIST (70,000 handwritten digits) reaches **99.17% accuracy on the 10,000 test digits it never saw during training**. The network runs in plain JavaScript with no libraries: the trained weights are exported from Keras and `web/nn.js` performs the forward pass itself, so you can read exactly how a prediction is made.

## What you see

- **Drawing pad:** draw with a mouse, pen or finger.
- **Live guess and confidence bars** for all ten digits, updated as you draw.
- **What the network sees:** the 28×28 image your drawing becomes before it reaches the network.

## How it works

1. **Training** (`train.py`, Keras): two convolution + max-pool blocks, then a 128-unit dense layer and a 10-way softmax, 225,034 weights in total. Random rotation, shift and zoom during training make it tolerant of hand-drawn digits, which are rarely as neat as MNIST.
2. **Export:** the weights are written to `web/model/weights.bin` (float32) with a layer list in `web/model/model.json`.
3. **Preprocessing** (`web/nn.js`): the drawing is cropped to the ink, scaled so its longer side is 20 px, and placed in a 28×28 grid centred by centre of mass. This is how MNIST digits were prepared, and it matters: a network trained on centred digits does poorly on raw off-centre drawings.
4. **Inference** (`web/nn.js`): convolution, ReLU, max-pooling, dense layers and softmax, written by hand. One guess takes about 30 ms.

## Verified

- The JavaScript network gives the same probabilities as Keras (largest difference 3.6 × 10⁻⁷).
- On 300 MNIST test digits: 299 correct as raw 28×28 images, 296 correct after being enlarged onto the drawing pad and run through preprocessing, and 296 correct when drawn small and off-centre.

## Run it

The web app is static: no build step and no server code. Browsers block loading the model from `file://`, so serve the folder:

```bash
cd web
python -m http.server 8000
```

Then open http://localhost:8000.

## Retrain and test

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python train.py                  # downloads MNIST, trains, exports to web/model/
python -m pytest -q              # export checks + the JavaScript tests (needs Node.js)
```

The JavaScript tests can also be run on their own with `node --test tests/nn.test.js`.

## Project layout

```
train.py             build, train, evaluate and export the CNN
web/index.html       the page
web/app.js           drawing pad, live prediction, bars and preview
web/nn.js            preprocessing and the neural network forward pass
web/model/           exported model (layer list + weights)
tests/               Python export tests, JS parity and pipeline tests, MNIST fixtures
```

## Tech

Python, TensorFlow/Keras, CNN, JavaScript, HTML5 Canvas.
