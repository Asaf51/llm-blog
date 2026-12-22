# %% [meta]
# {"slug": "p3-paint", "page": "p3-derivatives-and-backprop.html", "label": "Primer 3",
#  "title": "Teach a tiny network to paint a photo",
#  "time": "about 1 hour", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a photo painted by a network you wrote yourself"}
# %% [intro]
# A photo is a lot of numbers. Can a small network learn to paint it? You ask it one thing: "what color is at this position?" At first it answers with mush. Then it learns, and a face appears.
#
# You write the learning part by hand, with the chain rule from this chapter. No machine-learning library.
#
# {img:4 A blurry face next to a sharp face, both painted by the network}
# %% [step] Pick a photo
# Run this. It loads a small test photo that comes with matplotlib: Grace Hopper, who built one of the first compilers. You can use your own photo later.
# %% [code]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cbook
from PIL import Image

img = Image.open(cbook.get_sample_data("grace_hopper.jpg"))
img = img.crop((100, 30, 410, 340)).resize((64, 64))
photo = np.asarray(img) / 255.0     # 64 x 64 pixels, 3 colors, from 0 to 1

plt.figure(figsize=(3, 3))
plt.imshow(photo)
plt.axis("off")
plt.show()
# %% [see]
# {img:1 The 64 by 64 pixel photo}
# %% [step] Turn the photo into questions and answers
# A network learns from examples. Here every pixel is one example. The question is a position (x, y). The answer is a color (red, green, blue).
#
# Before you run the last line, guess the two shapes.
# %% [code]
n = 64
line = np.linspace(-1, 1, n)          # positions from -1 to 1
xs, ys = np.meshgrid(line, line)

# the questions: one (x, y) per pixel
P = np.stack([xs.ravel(), ys.ravel()], axis=1)
Y = photo.reshape(-1, 3)  #? the answers: one color per pixel. Which shape?

print(P.shape, Y.shape)
# %% [see]
# {out:1}
# %% [step] Write the network
# It has two layers. The first multiplies by a matrix, adds a bias, and bends the result with tanh. The second does the same with a sigmoid, so every color lands between 0 and 1.
# %% [code]
def new_network(n_inputs, n_hidden=128, seed=0):
    r = np.random.default_rng(seed)
    W1 = r.normal(0, 1, (n_inputs, n_hidden)) / np.sqrt(n_inputs)
    b1 = r.normal(0, 1, n_hidden)
    W2 = r.normal(0, 1, (n_hidden, 3)) / np.sqrt(n_hidden)
    b2 = np.zeros(3)
    return [W1, b1, W2, b2]

def forward(X, net):
    W1, b1, W2, b2 = net
    # layer 1: multiply by W1, add b1, then tanh
    h = np.tanh(X @ W1 + b1)  #? your turn
    # layer 2: the same with W2 and b2, but with sigmoid instead of tanh
    out = 1 / (1 + np.exp(-(h @ W2 + b2)))  #? sigmoid(z) = 1 / (1 + exp(-z))
    return h, out

def show(X, net, size=64):
    colors = forward(X, net)[1]
    plt.figure(figsize=(3, 3))
    plt.imshow(colors.reshape(size, size, 3))
    plt.axis("off")
    plt.show()

net = new_network(2)
show(P, net)
# %% [see]
# Colored mush. The network has not learned anything yet.
#
# {img:1 A smooth random color pattern}
# %% [step] Work backwards: the chain rule
# This is the heart of the task. You know how wrong each color is. Now walk back through the network and find out how much each weight is to blame. This "blame" is the gradient from the chapter: how much the error changes if you nudge something.
#
# Going forward, `W2` turned 128 hidden numbers into 3 colors. Going back, the 3 blames must become 128 blames. So you multiply by `W2` turned on its side, `W2.T`: shapes (pixels, 3) @ (3, 128) give (pixels, 128).
#
# Two slopes from this chapter help: the slope of sigmoid is `out * (1 - out)`, and the slope of tanh is `1 - h**2`.
# %% [code]
def backward(X, Y, net):
    W1, b1, W2, b2 = net
    h, out = forward(X, net)
    # blame at layer 2: slope of the loss x slope of sigmoid
    d2 = 2 * (out - Y) / out.size * out * (1 - out)
    # blame at layer 1: send d2 back through W2, then x slope of tanh
    d1 = (d2 @ W2.T) * (1 - h**2)  #? use d2, W2.T and the slope of tanh
    return [X.T @ d1, d1.sum(0), h.T @ d2, d2.sum(0)]

def loss(X, Y, net):
    return np.mean((forward(X, net)[1] - Y) ** 2)

# Is it right? Nudge one weight a tiny bit and compare.
g = backward(P, Y, net)[0][0, 0]
before = loss(P, Y, net)
net[0][0, 0] += 1e-5
nudge = (loss(P, Y, net) - before) / 1e-5
print("your slope: ", round(g, 8))
print("nudge slope:", round(nudge, 8))
net[0][0, 0] -= 1e-5
# %% [see]
# The two numbers agree in almost every digit. If they do not, look at `d1` again.
#
# {out:1}
# %% [step] Train it
# Now repeat 3,000 times: pick some pixels, find the blame, move every weight a little. The `train` function uses Adam, a smarter kind of gradient descent. [Chapter 8](08-pretraining.html) explains it. For now, just use it.
# %% [code]
def train(X, Y, net, steps=3000, lr=0.01):
    r = np.random.default_rng(0)
    m = [0 * w for w in net]; v = [0 * w for w in net]
    for t in range(1, steps + 1):
        i = r.integers(0, len(X), 1024)         # 1,024 random pixels
        slopes = backward(X[i], Y[i], net)
        for w, g, a, b in zip(net, slopes, m, v):
            a += 0.1 * (g - a)
            b += 0.001 * (g * g - b)
            step = a / (1 - 0.9**t) / (np.sqrt(b / (1 - 0.999**t)) + 1e-8)
            w -= lr * step
        if t % 1000 == 0:
            print("step", t, " loss", round(loss(X, Y, net), 4))

train(P, Y, net)
show(P, net)
# %% [see]
# It learned something! You can see a person. But everything is blurry, and more training does not help much.
#
# {out:1}
#
# {img:1 A blurry face}
# %% [step] One trick makes it sharp
# Why is it blurry? Two pixels next to each other have almost the same (x, y). So the network sees almost the same question, and gives almost the same answer.
#
# The trick: describe each position with waves, some slow and some fast. Fast waves are very different even for neighbors. Now the network can tell them apart. This is the same idea as the fast and slow clock hands that tell an LLM where a word is ([Chapter 5](05-attention.html#rope-position-as-rotation)).
# %% [code]
def waves(P, L=4):
    features = []
    for k in range(L):
        angle = 2**k * np.pi * P
        features += [np.sin(angle), np.cos(angle)]  #? a list: sine and cosine
    return np.concatenate(features, axis=1)

X = waves(P)
print(P.shape, "->", X.shape)

sharp = new_network(X.shape[1])
train(X, Y, sharp)

fig, ax = plt.subplots(1, 2, figsize=(6, 3))
ax[0].imshow(forward(P, net)[1].reshape(64, 64, 3))
ax[0].set_title("without waves")
ax[1].imshow(forward(X, sharp)[1].reshape(64, 64, 3))
ax[1].set_title("with waves")
for a in ax: a.axis("off")
plt.show()
# %% [see]
# Same network, same training, better questions. The loss is much smaller, and you can see the glasses and the stripes of the flag.
#
# {out:1-4}
#
# {img:1 Blurry face without waves, sharp face with waves}
# %% [play]
# - **Use your own photo.** Replace the first line of step 1 with `Image.open("me.jpg")`. Crop it to a square first.
# - **Zoom in.** Make `line` with 256 positions instead of 64 and show the result. The network now paints pixels that were never in the photo.
# - **Break it.** Remove the tanh. What can the network still paint, and why?
# - **Make it small.** How few hidden numbers do you need before the face disappears?
# - **Make a movie.** Save a picture every 50 steps and watch the face appear.
# %% [end]
# You just wrote the same training loop that every LLM uses: guess, measure the error, send the blame backwards, move the weights. Only the size is different.
