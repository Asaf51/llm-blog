# %% [meta]
# {"slug": "part0-handwriting", "page": "p6-before-transformers.html", "label": "Part 0",
#  "title": "A web page that reads your handwriting", "project": true,
#  "time": "2 to 4 hours", "needs": "any laptop, `numpy`, `matplotlib` and `torch`, a 10 MB download",
#  "get": "one HTML file that reads digits, and that you can send to a friend"}
# %% [intro]
# You draw a digit with the mouse or a finger. The page tells you which digit it is, while you are still drawing. Everything is inside one HTML file. It needs no server and no internet.
#
# You train the network in PyTorch. Then you take its numbers out and write the few lines of JavaScript that use them. You do not need to know JavaScript. And there is a surprise on the way: a network that is right more than 97% of the time fails when you write a small digit in the corner.
#
# {file:page.png The finished page. A digit is drawn on a black square, and ten bars show the guess}
# %% [step] Get 60,000 handwritten digits
# MNIST is a famous set of small pictures of digits, written by hand and labeled by people. It comes as two files: the pictures, and the labels (the right answers).
#
# The format is simple. First comes a short header. Then comes one byte per pixel, from 0 (black) to 255 (white). The header of the picture file has 16 bytes, and they hold four numbers.
# %% [code]
import gzip, json, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

site = "https://storage.googleapis.com/cvdf-datasets/mnist/"

def download(name):
    return gzip.decompress(urllib.request.urlopen(site + name).read())

raw = download("train-images-idx3-ubyte.gz")
print("header:", np.frombuffer(raw[:16], ">i4"))
pixels = np.frombuffer(raw[16:], np.uint8)     # one long row of pixels
# cut the row into pictures of 28 x 28 pixels
pictures = pixels.reshape(-1, 28, 28)  #? use reshape. -1 means "work it out"
labels = np.frombuffer(download("train-labels-idx1-ubyte.gz")[8:], np.uint8)
print("pictures:", pictures.shape, " labels:", labels.shape)

def show(some, titles):
    fig, axes = plt.subplots(1, len(some), figsize=(9, 1.5))
    for ax, picture, title in zip(axes, some, titles):
        ax.imshow(picture, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.show()

show(pictures[:9], labels[:9])
# %% [see]
# The header says it all: a code for the file type, 60,000 pictures, 28 rows, 28 columns.
#
# {out:1}
#
# {img:1 Nine handwritten digits with their labels: 5, 0, 4, 1, 9, 2, 1, 3, 1}
# %% [step] Train the network
# Keep the last 10,000 pictures away from the training. They are the validation set. They tell you how well the network reads digits it has never seen.
#
# The network has two layers with a ReLU between them. 784 pixels go in, 10 scores come out, one per digit. You write the center of the training loop ([Primer 5](p5-tools.html) shows it step by step).
# %% [code]
X = torch.tensor(pictures.reshape(-1, 784) / 255).float()   # from 0 to 1
Y = torch.tensor(labels).long()
X_train, Y_train = X[:50000], Y[:50000]
X_val, Y_val = X[50000:], Y[50000:]  #? the last 10,000 pictures and labels

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.001)

def guess(X):
    with torch.no_grad():
        return net(X).argmax(dim=1)     # the digit with the highest score

for epoch in range(1, 11):
    for i in torch.randperm(50000).split(100):      # 100 random pictures
        # softmax and cross-entropy in one: F.cross_entropy(scores, answers)
        loss = F.cross_entropy(net(X_train[i]), Y_train[i])  #? the loss
        opt.zero_grad()
        #?[ two lines: find the slopes, then let opt move the weights
        loss.backward()
        opt.step()
        #?]
    right = (guess(X_val) == Y_val).float().mean().item()
    print(f"epoch {epoch:2}   validation: {right:.1%} right")

wrong = torch.where(guess(X_val) != Y_val)[0][:9]
show(X_val[wrong].reshape(-1, 28, 28),
     [f"{Y_val[i]}, not {guess(X_val[i:i + 1])[0]}" for i in wrong])
# %% [see]
# {out:1}
#
# These are nine of its mistakes. "4, not 9" means: it is a 4, and the network said 9. Would you have read them all?
#
# {img:1 Nine messy digits that the network got wrong}
# %% [step] A trained network is a list of numbers
# Take the weights out of PyTorch and round them to 3 decimals. That is the whole model: two matrices and two biases. Now use them without PyTorch.
#
# You know every step: multiply by a matrix, add the bias, ReLU, once more, softmax.
# %% [code]
W1, b1, W2, b2 = [p.detach().double().numpy().round(3)
                  for p in net.parameters()]
print("shapes:", W1.shape, b1.shape, W2.shape, b2.shape)
print("numbers:", W1.size + b1.size + W2.size + b2.size)

def forward(x):                     # x is one picture: 784 numbers
    h = np.maximum(W1 @ x + b1, 0)  #? layer 1, then ReLU: np.maximum(..., 0)
    z = W2 @ h + b2  #? layer 2, no ReLU
    e = np.exp(z - z.max())         # softmax, first half
    return e / e.sum()  #? softmax, second half: they must add up to 1

def score(some):                    # 10,000 pictures, values from 0 to 255
    answers = [forward(p.ravel() / 255).argmax() for p in some]
    return np.mean(answers == labels[50000:])

val = pictures[50000:]
print(f"without PyTorch: {score(val):.1%} right")
# %% [see]
# {out:1}
#
# The score is the same as before. PyTorch was only needed for the training.
# %% [step] The web page
# This is the page. Run the cell and read it only if you are curious. It lets you draw, shows the bars, and shows the small 28 by 28 picture that the network sees.
#
# It has three holes, in capital letters: `NUMBERS`, `FORWARD` and `LOOK`. You will fill them.
# %% [code]
PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Draw a digit</title>
<style>
  body { font: 17px system-ui; max-width: 620px; margin: 24px auto;
         padding: 0 16px; color: #22304a }
  main { display: flex; flex-wrap: wrap; gap: 28px }
  #pad { background: #000; border-radius: 12px; touch-action: none }
  #small { width: 84px; border-radius: 6px; image-rendering: pixelated;
           vertical-align: middle; margin: 0 24px 0 8px }
  #bars { flex: 1; min-width: 250px }
  .row { display: flex; gap: 10px; height: 28px; align-items: center;
         font-variant-numeric: tabular-nums }
  .bar { height: 18px; background: #7b5cd6; border-radius: 4px }
  button { font: inherit; padding: 6px 20px }
  #check { font-size: 13px; color: #5a6b8c }
</style>
<h1>Draw a digit</h1>
<main>
  <canvas id="pad" width="280" height="280"></canvas>
  <div id="bars"></div>
</main>
<p>The network sees <canvas id="small" width="28" height="28"></canvas>
   <button id="again">Clear</button></p>
<p id="check"></p>
<script>onerror = message => { check.textContent = message }</script>
<script>
const { W1, b1, W2, b2, test, answer } = NUMBERS;
FORWARD
LOOK
// make the 280 x 280 drawing small: "step" canvas pixels become one pixel,
// and the canvas pixel (cx, cy) lands in the middle
function shrink(ink, cx, cy, step) {
  const x = new Array(784).fill(0);
  ink.forEach((v, i) => {
    const col = Math.floor((i % 280 - cx) / step + 14.5);
    const row = Math.floor((Math.floor(i / 280) - cy) / step + 14.5);
    if (col >= 0 && col < 28 && row >= 0 && row < 28)
      x[28 * row + col] += v / step / step;
  });
  return x.map(v => Math.min(1, v));
}
function show(x, p) {
  bars.innerHTML = p.map((v, digit) => `<div class="row"><b>${digit}</b>
    <div class="bar" style="width: ${78 * v}%"></div>
    ${Math.round(100 * v)}%</div>`).join("");
  const paper = small.getContext("2d"), dots = paper.createImageData(28, 28);
  x.forEach((v, i) => dots.data.set([255 * v, 255 * v, 255 * v, 255], 4 * i));
  paper.putImageData(dots, 0, 0);
}
const pen = pad.getContext("2d", { willReadFrequently: true });
pen.lineWidth = 22; pen.lineCap = pen.lineJoin = "round";
pen.strokeStyle = "white";
function draw(e) {
  pen.lineTo(e.offsetX, e.offsetY); pen.stroke();
  const dots = pen.getImageData(0, 0, 280, 280).data, ink = [];
  for (let i = 3; i < dots.length; i += 4) ink.push(dots[i] / 255);
  const x = shrink(ink, ...look(ink));
  show(x, forward(x));
}
pad.onpointerdown = e => {
  pad.setPointerCapture(e.pointerId); pen.beginPath(); draw(e) };
pad.onpointermove = e => { if (pad.hasPointerCapture(e.pointerId)) draw(e) };
again.onclick = () => { pen.clearRect(0, 0, 280, 280);
  show(new Array(784).fill(0), new Array(10).fill(0)) };
again.onclick();
const p = forward(test), best = p.indexOf(Math.max(...p));
check.textContent = "Test digit: Python says " + answer +
  ", this page says " + best + " (" + (100 * p[best]).toFixed(1) + "%)";
</script>
"""
print(len(PAGE), "characters")
# %% [see]
# {out:1}
# %% [step] The same math in JavaScript
# JavaScript has no `@` for matrices. So you write the multiplication as two loops, as in [Primer 2](p2-vectors-and-matrices.html). The rest looks almost like Python. `h.map(v => ...)` does something with every number `v` in the list `h`.
#
# `LOOK` tells the page which part of the canvas to use. For now it takes the whole canvas and makes it 10 times smaller.
# %% [code]
FORWARD = """
function layer(x, W, b) {               // W x + b
  let out = [];
  for (let j = 0; j < b.length; j++) {
    let sum = b[j];
    for (let i = 0; i < x.length; i++) {
      sum += W[j][i] * x[i];  #? row j of W times x, one pair at a time
    }
    out.push(sum);
  }
  return out;
}
function forward(x) {
  let h = layer(x, W1, b1);
  h = h.map(v => Math.max(0, v));  #? ReLU: use h.map and Math.max(0, v)
  let z = layer(h, W2, b2);
  let biggest = Math.max(...z);
  let e = z.map(v => Math.exp(v - biggest));
  let sum = e.reduce((a, b) => a + b);
  return e.map(v => v / sum);  #? the second half of softmax, with e.map
}
"""
LOOK = """
function look(ink) { return [145, 145, 10]; }     // the whole canvas
"""
def make_page(name, LOOK):
    x = X_val[wrong[0]].double().numpy().round(3)   # a hard digit, as a test
    p = forward(x)
    numbers = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "test": x}
    numbers = {k: v.tolist() for k, v in numbers.items()}
    numbers["answer"] = f"{p.argmax()} ({p.max():.1%})"
    code = (FORWARD + LOOK).replace("  # ", "  // ")    # JavaScript comments
    page = PAGE.replace("FORWARD\nLOOK", code)
    page = page.replace("NUMBERS", json.dumps(numbers))
    open(name, "w").write(page)
    print(name, "is ready:", round(len(page) / 1e6, 2), "MB")

make_page("digits-first.html", LOOK)
# %% [see]
# {out:1}
#
# Look for the new file next to your notebook. Open it with a double click. First read the small line at the bottom. It checks your JavaScript with a test digit. Both numbers must be the same.
#
# Now draw a big digit in the middle. It works. Then draw a small 3 in the top left corner.
#
# {file:first.png The first page. A small 3 in the corner of the black square, and a long bar for the wrong digit}
#
# Our page says 7, and it is quite sure. Yours may choose another wrong digit. If the test line shows an error or `NaN` (not a number), look at your three JavaScript lines again. In JavaScript a table cell is `W[j][i]`, not `W[j, i]`.
# %% [step] Find out why
# On the validation set, the network read almost every digit. So what is different about yours? Test one idea: move the 10,000 validation digits a little to the right. Guess first. How much can 4 pixels hurt?
#
# The function `place` moves and zooms a picture. The point (x, y) lands in the middle, and `step` old pixels become one new pixel.
# %% [code]
def place(picture, x, y, step):
    left, top = x - 14 * step, y - 14 * step
    how = (step, 0, left, 0, step, top)
    img = Image.fromarray(picture).transform(
        (28, 28), Image.AFFINE, how, Image.BILINEAR)
    return np.asarray(img)

shifts = range(7)
scores = []
for s in shifts:
    moved = [place(p, 14 - s, 14, 1) for p in val]
    right = score(moved) * 100          # in %
    scores.append(right)
    print(f"{s} pixels to the right: {right:.0f}% right")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3))
a.imshow(pictures[:50000].mean(axis=0), cmap="gray")
a.set_title("average of all training pictures")
a.axis("off")
b.plot(shifts, scores, "o-", color="#d64545")
b.set_title("validation digits, moved to the right")
b.set_xlabel("pixels")
b.set_ylabel("% right")
b.set_ylim(0, 100)
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Left: a soft white blob in the middle of a black square. Right: a line that falls from 98 to 14 percent}
#
# The left picture explains it. In the training pictures, the ink is always in the middle. The makers of MNIST scaled every digit to the same size and centered it. Each weight belongs to one fixed pixel, so the network learned about digits in this one place only.
# %% [step] Treat every digit like a training picture
# You could train a bigger network with digits in all places and sizes. But there is a cheaper way. Do with each drawing what the makers of MNIST did: scale it so that the longer side is 20 pixels, and put its balance point in the middle.
#
# The balance point is the average position of the ink. A column with more ink counts more. To test this, we make careless digits first: smaller, and somewhere in the picture.
# %% [code]
def look(picture):
    columns, rows = picture.sum(axis=0), picture.sum(axis=1)   # ink in each
    at = np.arange(len(columns))                               # 0, 1, 2, ...
    # positions times ink, added up, then divided by all the ink
    x = (at * columns).sum() / columns.sum()  #? the average column
    y = (at * rows).sum() / rows.sum()  #? the average row
    c, r = np.flatnonzero(columns), np.flatnonzero(rows)    # where is ink?
    size = max(c[-1] - c[0], r[-1] - r[0]) + 1              # longer side
    return x, y, size / 20

def careless(picture):
    step = dice.uniform(1, 2)               # up to 2 times smaller
    x, y = 14 + dice.uniform(-1, 1, 2) * (14 * step - 10)
    return place(picture, x, y, step)

dice = np.random.default_rng(0)
messy = [careless(p) for p in val]
fixed = [place(p, *look(p)) for p in messy]
show(messy[:9], labels[50000:])
show(fixed[:9], labels[50000:])
print(f"validation digits:   {score(val):.1%} right")
print(f"careless digits:     {score(messy):.1%} right")
print(f"careless, then look: {score(fixed):.1%} right")
# %% [see]
# {img:1 Nine digits, some small and some near the edge}
#
# {img:2 The same nine digits, now all large and in the middle}
#
# {out:1}
#
# The network did not change. No weight moved. It only gets its question in the form it knows.
# %% [step] Repair the page
# Now give the page the same `look`. It is the function you just wrote, with one loop over all canvas pixels. Then make the page again.
# %% [code]
LOOK = """
function look(ink) {
  let sum = 0, x = 0, y = 0, left = 280, right = 0, top = 280, bottom = 0;
  ink.forEach((v, i) => {
    if (v == 0) return;                   // no ink here
    let col = i % 280, row = Math.floor(i / 280);
    sum += v;
    x += v * col;
    y += v * row;
    left = Math.min(left, col); right = Math.max(right, col);
    top = Math.min(top, row); bottom = Math.max(bottom, row);
  });
  let size = Math.max(right - left, bottom - top) + 1;
  return [x / sum, y / sum, size / 20];  #? [x, y, step]. x and y are still sums
}
"""
make_page("digits.html", LOOK)
# %% [see]
# {out:1}
#
# Open `digits.html` and draw the same small 3 in the corner.
#
# {file:page.png The same small 3 in the corner. The network now sees it large and in the middle, and the bar for 3 is by far the longest}
#
# Look at the small picture. The network now sees your 3 large and in the middle. Send the file to a friend. It is less than 1 MB, and it works without the internet.
# %% [play]
# - **Test your own hand.** Draw each digit five times and count the mistakes. Which digit is the hardest? How do people in your country write a 1 or a 7?
# - **Draw something else.** Try a heart or the letter A. The page still names a digit. Why can it never say "this is not a digit"? Think of what softmax does.
# - **Make it tiny.** Use 16 hidden numbers and not 128. How many points do you lose, and how small is the file?
# - **Repair it the other way.** Leave out `look`. Move every training batch by a few random pixels instead, for example with `torch.roll`. Which digits can the page read now, and which not?
# - **Read a whole number.** Make the canvas wider. Cut the drawing where a column has no ink, and read the pieces one by one. This one is a real challenge.
# %% [end]
# A trained model is a list of numbers and a little code. You wrote that code twice, in two languages, and got the same answers. An LLM file is the same thing with billions of numbers.
#
# You also met a rule that holds for every model: at work, the input must look like the input in training. An LLM also gets worse when a program sends it the wrong [chat template](03-tokens.html#chat-templates-messages-become-one-flat-sequence).
