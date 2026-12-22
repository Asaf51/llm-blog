# %% [meta]
# {"slug": "08-tiny-gpt", "page": "08-pretraining.html", "label": "Chapter 8",
#  "title": "Train your own tiny GPT and watch it learn to write",
#  "time": "about 45 minutes", "needs": "any laptop, `torch` and `matplotlib`, a 1 MB download",
#  "get": "a small GPT that you trained from zero, and that writes its own plays"}
# %% [intro]
# You take a small GPT full of random numbers. You show it Shakespeare, one row of letters at a time. After a few minutes it writes its own scenes.
#
# {out:48-62}
#
# Nobody gave it a list of words. Nobody told it what a play looks like. It only practiced one thing: guess the next letter. This is pretraining, the whole chapter, on your own laptop.
# %% [step] Get the text
# Run this. It downloads about 1 MB of Shakespeare. Our tokens are single characters, so the vocabulary is tiny.
# %% [code]
import math
import urllib.request
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
       "master/data/tinyshakespeare/input.txt")
text = urllib.request.urlopen(url).read().decode()
chars = sorted(set(text))       # every different character, once
V = len(chars)                  # the size of the vocabulary

# a torch.tensor of token IDs: for each character c, its place in chars
data = torch.tensor([chars.index(c) for c in text])  #? chars.index(c) helps

print(text[:85])
print(len(text), "characters,", V, "different ones")
# %% [see]
# {out:1}
# %% [step] Cut it into rows
# The model reads a row `x` of 64 characters. For every position it has to give one answer. The right answers are in `y`.
#
# Here is a lazy first try: `y` is the same row as `x`. Something is wrong with that. Do you see it already? Do not fix it yet. First we watch what it does.
# %% [code]
n = 64                                     # characters in one row

def rows(batch=32):
    start = torch.randint(len(data) - n, (batch, 1))
    i = start + torch.arange(n)            # 32 rows, 64 places in each
    x = data[i]                            # what the model reads
    y = data[i]                            # the answers, first try
    return x, y

def to_text(ids):
    return "".join(chars[i] for i in ids.tolist())

torch.manual_seed(0)
x, y = rows()
print("x:", repr(to_text(x[0])))
print("y:", repr(to_text(y[0])))
# %% [see]
# Two rows that are the same. (`\n` is the character for a new line.)
#
# {out:1}
# %% [step] Build the model and check the first loss
# PyTorch has ready-made transformer blocks. We stack three of them. The word "Encoder" in the name is confusing, but with a causal mask this is a small GPT.
#
# A new model knows nothing. So every character should get about the same probability. Which loss do you expect? The chapter did this for 128,256 tokens.
# %% [code]
class TinyGPT(nn.Module):
    def __init__(self, width=128, heads=4, layers=3):
        super().__init__()
        self.what = nn.Embedding(V, width)     # a vector per character
        # attention is blind to order, so every position gets a vector too
        self.where = nn.Embedding(n, width)
        block = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0, activation="gelu",
            batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(width),
            enable_nested_tensor=False)
        self.score = nn.Linear(width, V)       # a score per character

    def forward(self, x):
        T = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T)
        h = self.what(x) + self.where(torch.arange(T))
        return self.score(self.blocks(h, mask=mask, is_causal=True))

def get_loss(model, x, y):
    scores = model(x)                          # shape 32 x 64 x 65
    return F.cross_entropy(scores.flatten(0, 1), y.flatten())

model = TinyGPT()
expected = math.log(V)  #? all V characters equally likely. math.log is ln

print("weights: ", sum(p.numel() for p in model.parameters()))
print("expected:", round(expected, 2))
print("step 0:  ", round(get_loss(model, x, y).item(), 2))
# %% [see]
# The two losses are close. The real one is a bit higher, because random weights are not perfectly fair: they like some characters more than others, for no reason.
#
# {out:1}
# %% [step] Let it write
# Now a function that writes. It asks the model for the scores of the next character, picks one, adds it to the text, and asks again.
#
# To pick, it needs probabilities, not scores. That is the job of softmax from [Chapter 4](04-neural-net-toolkit.html#softmax-from-scores-to-probabilities). In PyTorch, every table has it built in: `x.softmax(-1)`.
# %% [code]
@torch.no_grad()
def write(model, start="ROMEO:", length=150):
    ids = torch.tensor([[chars.index(c) for c in start]])
    for _ in range(length):
        scores = model(ids[:, -n:])[0, -1]     # after the last character
        p = scores.softmax(-1)  #? probabilities from the scores
        pick = torch.multinomial(p, 1)         # roll the dice with p
        ids = torch.cat([ids, pick[None]], 1)
    return to_text(ids[0])

print(write(model))
# %% [see]
# Noise. That is right for a model that has learned nothing.
#
# {out:1}
# %% [step] Train it
# This is the loop from the chapter, with a learning rate that cools down at the end. You write its heart: three short lines.
# %% [code]
def train(model, steps, show=()):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for step in range(1, steps + 1):
        # full learning rate first, then cool down to 0 in the second half
        opt.param_groups[0]["lr"] = 3e-3 * min(1, 2 - 2 * step / steps)
        x, y = rows()
        loss = get_loss(model, x, y)
        #?[ 3 lines: empty the old gradients, go backward, let opt step
        opt.zero_grad()
        loss.backward()
        opt.step()
        #?]
        losses.append(loss.item())
        if step in show:
            print(f"--- step {step}, loss {loss.item():.3f}")
            print(write(model))
    return losses

lazy_losses = train(model, 200, show=[200])
# %% [see]
# The loss is almost 0. That looks like a perfect model. But read what it writes. It just repeats the last character.
#
# {out:1}
#
# Stop for a minute. Why would it learn that?
# %% [step] The one-step shift
# The answer was in the question. At every position, the model could see the exact character it had to give. So it learned one useless rule: "say what you are looking at".
#
# We want a guess about the future. So the answer at each position must be the **next** character. Fix one line, and train a new model. This takes about a minute on our laptop, and a few minutes on an older one.
# %% [code]
def rows(batch=32):
    start = torch.randint(len(data) - n, (batch, 1))
    i = start + torch.arange(n)
    x = data[i]
    y = data[i + 1]  #? the answers: one place further in the text than x
    return x, y

torch.manual_seed(0)
x, y = rows()
print("x:", repr(to_text(x[0])))
print("y:", repr(to_text(y[0])))

gpt = TinyGPT()
losses = train(gpt, 2000, show=[50, 300, 2000])
# %% [see]
# Look at `x` and `y` first. Now `y` is one step ahead. Then read the samples from top to bottom: first letters and spaces, then things that look like words, then a play.
#
# {out:1}
#
# Your samples may be different, because the model rolls dice. Let it write a longer piece:
# %% [code]
torch.manual_seed(1)
print(write(gpt, length=500))
# %% [see]
# Names in capitals, a colon, short lines, a new speaker. Many words are real and some are invented. The sentences make no sense. This model is about 13,000 times smaller than Llama 3.1 8B.
#
# {out:1}
#
# Now compare the two trainings.
# %% [code]
final = sum(losses[-100:]) / 100           # mean of the last 100 steps
perplexity = math.exp(final)  #? e to the power of the loss. Use math.exp
print("loss:", round(final, 2), " perplexity:", round(perplexity, 1))

plt.figure(figsize=(7, 3.5))
plt.plot(lazy_losses, color="#d64545", label="y = the same character")
plt.plot(losses, color="#2f6fde", label="y = the next character")
plt.axhline(expected, color="#5a6b8c", ls="--", label="knows nothing")
plt.xlabel("training step")
plt.ylabel("loss")
plt.legend()
plt.show()
# %% [see]
# The useless model (red) has the better loss. A loss only means something when the exercise is fair.
#
# {out:1}
#
# {img:1 Two loss curves. With the same character as the answer, the loss falls to zero at once. With the next character, it falls slowly to about 1.4}
#
# The perplexity tells you how unsure the model still is. At the start it had to choose between 65 characters. Now it is as unsure as someone who chooses between about four.
# %% [play]
# - **Give it your own first words.** Try `write(gpt, start="My dear laptop, ")`. Use only characters that are in `chars`.
# - **Make it careful or wild.** In `write`, use `(scores / 0.5).softmax(-1)`, then try 0.2 and 1.5. [Chapter 14](14-sampling.html) explains what happens.
# - **Do not cool down.** Remove the line that lowers the learning rate and train again. How much higher is the final loss?
# - **Let it peek.** Keep the correct `y`, but call the blocks with `mask=None` and `is_causal=False`. Train 400 steps. Look at the loss, then at the text. Where does the answer leak in now?
# - **Use your own text.** Load any plain text file into `text`: your notes, a book, or all your Python files joined together. A few hundred KB or more works best. With Python files, start with `"def "`.
# - **Go bigger.** On a Mac, put `torch.set_default_device("mps")` after the imports. With an NVIDIA GPU, use `"cuda"`. Then try `TinyGPT(width=256, layers=6)` and more steps.
# %% [end]
# You just did pretraining: shifted targets, one loss, one loop. A real LLM uses the same three parts, with word pieces instead of letters, and with trillions of them. And when a loss looks too good to be true, you now know the first question to ask: can the model see the answer?
