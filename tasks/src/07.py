# %% [meta]
# {"slug": "07-four-painters", "page": "07-mixture-of-experts.html", "label": "Chapter 7",
#  "title": "Four small painters share one picture",
#  "time": "about 1 hour", "needs": "any laptop, `torch` and `matplotlib`",
#  "get": "a photo painted by four tiny experts, and a map that shows who painted what"}
# %% [intro]
# In [Primer 3](p3-derivatives-and-backprop.html#build-it), one network painted a photo. Now you hire four tiny painters and a router. For every pixel, the router picks one painter. The other three do nothing.
#
# On the left is what they paint together. On the right you see who painted which part.
#
# {img:5 A sharp painted face, and the same photo covered by four colored areas, one for each painter}
#
# This is a real Mixture of Experts, small enough to train in seconds. It also goes wrong in the way the chapter warns about, and you will fix it.
# %% [step] Get the photo and the questions
# This is the start of the Primer 3 task, now in PyTorch. The question is a position (x, y). The answer is a color. The waves turn each position into 16 numbers. That way, neighbors look different to a network. You wrote this function in the Primer 3 task, so here it is given.
# %% [code]
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import cbook
from PIL import Image

img = Image.open(cbook.get_sample_data("grace_hopper.jpg"))
img = img.crop((100, 30, 410, 340)).resize((64, 64))
photo = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32)

line = torch.linspace(-1, 1, 64)
ys, xs = torch.meshgrid(line, line, indexing="ij")
P = torch.stack([xs.ravel(), ys.ravel()], dim=1)      # positions
Y = photo.reshape(-1, 3)                              # colors
angles = [2**k * torch.pi * P for k in range(4)]
X = torch.cat([f(a) for a in angles for f in (torch.sin, torch.cos)], dim=1)
all_pixels = torch.arange(64 * 64)

print(P.shape, X.shape, Y.shape)
plt.figure(figsize=(3, 3))
plt.imshow(photo)
plt.axis("off")
plt.show()
# %% [see]
# There are 4,096 pixels. Each one has a position (2 numbers), its waves (16 numbers) and a color (3 numbers).
#
# {out:1}
#
# {img:1 The 64 by 64 pixel photo}
# %% [step] Write the router
# Each painter is a tiny network with only 16 hidden numbers. The router is even smaller. It looks at (x, y) and gives every painter a score.
#
# You write the steps from the chapter: weight, select, run. One detail is different. We keep only one painter, so we take the softmax over all four scores. Otherwise the gate would always be 1, and the router could not learn. Ignore `bias` for now. It is a list of zeros that we need later.
# %% [code]
def new_team(n, hidden=16, seed=4):
    torch.manual_seed(seed)
    painters = nn.ModuleList()
    for _ in range(n):
        painters.append(nn.Sequential(
            nn.Linear(16, hidden), nn.Tanh(), nn.Linear(hidden, 3)))
    return painters, nn.Linear(2, n), torch.zeros(n)

def paint(team, i):                       # i: which pixels to paint
    painters, router, bias = team
    scores = router(P[i])                 # row: a pixel, column: a painter
    gates = scores.softmax(1)  #? turn the scores into weights that add up to 1
    pick = (scores + bias).argmax(1)  #? the highest score + bias wins
    colors = torch.zeros(len(i), 3)
    for e, painter in enumerate(painters):
        mine = pick == e                  # only the pixels of painter e
        gate = gates[mine, e][:, None]
        answer = painter(X[i][mine])
        colors[mine] = gate * answer  #? scale the answer by its gate
    return colors.sigmoid(), pick         # sigmoid: colors from 0 to 1

def show(team, title):
    with torch.no_grad():
        colors, pick = paint(team, all_pixels)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.4))
    ax[0].imshow(colors.reshape(64, 64, 3))
    ax[0].set_title(title)
    ax[1].imshow(photo)
    ax[1].imshow(pick.reshape(64, 64), cmap="tab10", vmin=0, vmax=9, alpha=0.7)
    ax[1].set_title("who painted it")
    for a in ax: a.axis("off")
    plt.show()
    share = torch.bincount(pick, minlength=len(team[0])) / len(pick)
    print("pixels per painter:", [f"{s:.0%}" for s in share])
    print("error:", round(((colors - Y) ** 2).mean().item(), 4))

four = new_team(4)
show(four, "before training")
# %% [see]
# Nobody has learned anything, so the painting is grey mush. But look at the map. The router starts out random, and by chance one painter already gets most of the pixels.
#
# {img:1 Grey mush on the left, a map with one dominant color on the right}
#
# {out:1}
# %% [step] Train one painter alone
# First we need something to compare with. A team of one has no choice: the same painter paints every pixel.
#
# The training loop is the one from Primer 3, but autograd now does the chain rule for you.
# %% [code]
def train(team, rule=None, steps=3000):
    painters, router, bias = team
    weights = [*painters.parameters(), *router.parameters()]
    optimizer = torch.optim.Adam(weights, lr=0.01)
    for t in range(steps):
        i = torch.randint(0, len(P), (1024,))      # 1,024 random pixels
        colors, pick = paint(team, i)
        loss = ((colors - Y[i]) ** 2).mean()  #? mean squared error to Y[i]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if rule: rule(bias, pick)                  # we write a rule later

alone = new_team(1)
train(alone)
show(alone, "one painter")
# %% [see]
# You can see a person, but one tiny painter is too small for a whole photo.
#
# {img:1 A blurry face, the map has only one color}
#
# {out:2}
# %% [step] Train the team of four
# Now there are four painters, so the team can store four times as much. How much better will the picture be? Take a guess.
# %% [code]
train(four)
show(four, "four painters")
# %% [see]
# Hardly better. The map shows why: one painter does about 90% of the work, and two painters do nothing at all.
#
# {img:1 A face that is still blurry, the map is almost completely one color}
#
# {out:1-2}
#
# This is the routing collapse from the chapter. The busy painter gets more training, so it becomes better, so the router sends it even more pixels. Your numbers may differ a little. With another seed, two or three painters may share the work. But we tried eight seeds, and every time at least one painter had less than 5% of the pixels.
# %% [step] Keep everybody busy
# Now build the bias trick from the chapter. After each training step, count the pixels of every painter. A busy painter gets a slightly lower bias, and an idle one gets a slightly higher bias. Next time, the idle ones win more often.
# %% [code]
def balance(bias, pick):
    share = torch.bincount(pick, minlength=len(bias)) / len(pick)
    fair = 1 / len(bias)                  # for four painters: 0.25
    # torch.sign gives 1 if a number is positive and -1 if it is negative
    bias -= 0.01 * torch.sign(share - fair)  #? 0.01 down if too busy, else up

balanced = new_team(4)                    # the same start as before
train(balanced, rule=balance)
show(balanced, "four busy painters")
# %% [see]
# Same painters, same start, same number of training steps. Only the bias is new. Now everyone gets about a quarter of the pixels, and you can start to see the glasses and a star of the flag.
#
# {img:1 A sharp face, the map shows four areas of about the same size}
#
# {out:1-2}
#
# Nobody told the painters where to work. They split the picture on their own. The borders are straight lines because this simple router sees only x and y.
# %% [step] Count the cost
# Did we cheat, because four painters are simply more work? Count both sizes from the chapter: what the team stores, and what one pixel really uses.
# %% [code]
def count(net):
    return sum(w.numel() for w in net.parameters())

painters, router, bias = balanced
one = count(painters[0])
total = 4 * one + count(router)  #? stored: all painters and the router
active = one + count(router)  #? used for one pixel

fig, ax = plt.subplots(1, 3, figsize=(9, 3.6))
titles = [f"one painter\nstores {one}, uses {one}",
          f"four, no balance\nstores {total}, uses {active}",
          f"four, balanced\nstores {total}, uses {active}"]
for a, team, title in zip(ax, [alone, four, balanced], titles):
    colors = paint(team, all_pixels)[0].detach()
    error = ((colors - Y) ** 2).mean().item()
    a.imshow(colors.reshape(64, 64, 3))
    a.set_title(f"{title}\nerror {error:.4f}", fontsize=10)
    a.axis("off")
plt.show()
# %% [see]
# {img:1 Three faces side by side, one painter is blurry, four without balance are nearly as blurry, four with balance are sharp}
#
# The team stores four times as many parameters. But one pixel uses only one painter and the tiny router, so the work per pixel is almost the same as for one painter alone. And the middle picture shows that storing more does not help if the painters stay idle.
# %% [play]
# - **Change the seed.** Try `new_team(4, seed=0)` without the balance rule. Who is idle this time?
# - **Use your own photo.** Replace the first `img` line in step 1 with `Image.open("me.jpg").convert("RGB")`. Then change the crop, so that it cuts out a square.
# - **Send one painter home.** After training, run `balanced[2][0] = -100` and call `show` again. The others must now paint its area. How well do they know it?
# - **Hire more.** Make a team of 8 with the balance rule. The work per pixel stays almost the same. How good does the picture get?
# - **Race against one big painter.** `new_team(1, hidden=64)` stores about as much as your team, and uses all of it for every pixel. Who wins?
# %% [end]
# You now know why large models have two sizes. Total parameters decide how much a model can store, and active parameters decide the work per token. DeepSeek-V3 does the same with 256 experts in a layer, and it keeps them busy with the same kind of bias.
