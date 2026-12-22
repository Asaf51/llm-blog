# %% [meta]
# {"slug": "05-copying-head", "page": "05-attention.html", "label": "Chapter 5",
#  "title": "Catch the copying head",
#  "time": "about 1 hour", "needs": "any laptop, `torch`, `transformers` and `matplotlib`, a 720 MB download",
#  "get": "a map of all 480 heads of a real model, with the ones that copy lit up"}
# %% [intro]
# A small language model has 480 attention heads. A few of them have a special job: they remember what came next the last time. The chapter calls them induction heads.
#
# You write one head yourself. Then you open a real model, set a trap, and catch its copying heads. At the end you turn them off and watch the model forget how to copy.
#
# {img:3 A map of 480 heads. Almost all cells are dark and a few are bright}
# %% [step] Write one attention head
# Five words, 16 random numbers for each word, three random matrices. Follow the steps from the chapter: score, mask, softmax, mix.
# %% [code]
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)
X = torch.randn(5, 16)                        # 5 words, 16 numbers each
Wq, Wk, Wv = torch.randn(3, 16, 8) / 4        # three matrices, 16 x 8

def head(X, masked=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / 8 ** 0.5  #? every query with every key, divided by √8
    later = torch.ones(len(X), len(X)).triu(1).bool()
    if masked:
        S[later] = -torch.inf  #? a score so low that softmax gives 0
    A = torch.softmax(S, dim=-1)
    out = A @ V  #? mix the values, using the weights in A
    return A, out

def draw(A, words, title):
    plt.figure(figsize=(6, 5.4))
    plt.imshow(A, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(words)), words, rotation=60)
    plt.yticks(range(len(words)), words)
    plt.xlabel("looked at")
    plt.ylabel("the word that looks")
    plt.title(title)
    plt.show()

draw(head(X)[0], "The cat sat on the".split(), "A head that learned nothing")
# %% [see]
# Each row is a word that looks, and each row adds up to 1. The upper right is empty. That is the mask: no word can look at later words. The matrices are random, so the rest of the pattern means nothing yet.
#
# {img:1 A 5 by 5 pattern. The cells above the diagonal are empty}
# %% [step] Test the mask
# A word must not see the future. Here is a simple test. Change only the last word and run the head again. Which rows of the output should stay the same?
# %% [code]
X2 = X.clone()
X2[-1] = torch.randn(16)              # a different last word

for masked in [True, False]:
    same = torch.isclose(head(X, masked)[1], head(X2, masked)[1])
    print("mask:", masked, " row stays the same:", same.all(dim=1).tolist())
# %% [see]
# With the mask, only the last row changes. The first four words cannot see it. Without the mask, one new word at the end changes every row.
#
# {out:1}
# %% [step] Open a real model
# SmolLM2-360M has 32 layers with 15 heads each. It gives us all their patterns if we ask for `output_attentions`. We draw all 480 of them as tiny pictures.
#
# Then measure one thing: how much weight goes to the very first token?
# %% [code]
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, dtype=torch.float32, attn_implementation="eager")
torch.set_grad_enabled(False)          # we only look, we do not train

def patterns(ids):
    out = model(ids, output_attentions=True)
    return torch.stack(out.attentions)[:, 0]

text = "My friend Harry Potter has a small dog. The dog loves Harry"
ids = tok(text, return_tensors="pt").input_ids
A = patterns(ids)
print("layers, heads, looks, looked at:", A.shape)

first = A[:, :, 1:, 0]  #? all layers, all heads, rows from 1 on, column 0
print("weight on the first token:", round(first.mean().item(), 2))

# put all patterns side by side, with thin lines between them
tiles = torch.nn.functional.pad(A, (0, 2, 0, 2), value=0.25)
n = tiles.shape[-1]
poster = tiles.permute(1, 2, 0, 3).reshape(15 * n, 32 * n)
plt.figure(figsize=(12, 5.8))
plt.imshow(poster, cmap="Blues", vmin=0, vmax=1)
plt.axis("off")
plt.title("480 heads: one column per layer, one row per head")
plt.show()
# %% [see]
# Each tile is one head, drawn like your picture in step 1. After the first few layers, most tiles look the same: one dark line at the left edge and almost nothing else. That line is the first token, the attention sink from the chapter. About two thirds of all the weight goes there.
#
# {out:1}
#
# {img:1 480 tiny patterns. Most have one dark line at the left edge, a few have a diagonal line}
#
# So do most heads do nothing? Or do they wait for something?
# %% [step] Set a trap
# We want heads that copy. So give the model something it can only solve by copying: 50 random tokens, and then the same 50 again.
#
# Say a token stands at position `t` in the second copy. The first time, it stood at `t - 50`. A copying head looks at the token that came right after that. Where is it?
# %% [code]
torch.manual_seed(0)
twice = torch.randint(0, 49152, (1, 50)).repeat(1, 2)
A2 = patterns(twice)

t = torch.arange(50, 100)          # all positions in the second copy
target = t - 50 + 1  #? the position that came next the first time
score = A2[:, :, t, target].mean(dim=-1)       # one score per head

plt.figure(figsize=(9, 4.6))
plt.imshow(score.T, cmap="magma", vmin=0, vmax=1)
plt.xlabel("layer")
plt.ylabel("head")
plt.colorbar(label="weight on the token to copy", shrink=0.8)
plt.title("The copying heads")
plt.show()

best = score.flatten().argsort(descending=True).tolist()
heads = [divmod(i, 15) for i in best]          # (layer, head) pairs
for layer, h in heads[:10]:
    print("layer", layer, "head", h, " score", round(score[layer, h].item(), 2))
# %% [see]
# Almost everything is dark, but a few heads light up. Nine of the 480 heads put more than half of their weight on exactly the right token. They all sit in layers 17 to 24.
#
# {img:1 A dark map of 32 layers and 15 heads with nine bright cells between layers 17 and 24}
#
# {out:1}
# %% [step] Watch it work
# Now look at the best head on our sentence. The last word is Harry, for the second time. Where does it look?
# %% [code]
layer, h = heads[0]
words = [tok.decode([i]) for i in ids[0]]
draw(A[layer, h], words, f"Layer {layer}, head {h}")
# %% [see]
# Read it from top to bottom. Row after row, this head stares at the first token, like all the boring ones. Then Harry comes for the second time. Now almost all the weight jumps to Potter, the word that came after the first Harry.
#
# {img:1 The pattern of layer 24, head 10. All rows look at the first word, but the last row looks at Potter}
#
# So the head was not useless. It had nothing to copy, and it parked its weight on the sink until it did.
# %% [step] Turn them off
# Do these heads really do the copying? Turn them off and see. A hook is a small function that can change numbers inside the model while it runs. Ours sets the output of one head to zero, just before W_O mixes the heads.
#
# To be fair, we also turn off random heads. At the end we try two names: Harry Potter and Harry Lemon. Which one will the model forget?
# %% [code]
def run(x, off):
    hooks = []
    for layer, h in off:
        def mute(module, args, h=h):
            z = args[0].clone()     # 15 heads side by side, 64 numbers each
            mine = slice(64 * h, 64 * h + 64)  #? slice(from, to) for head h
            z[:, :, mine] = 0
            return (z,)
        mixer = model.model.layers[layer].self_attn.o_proj      # W_O
        hooks.append(mixer.register_forward_pre_hook(mute))
    logits = model(x).logits
    for hook in hooks: hook.remove()        # everything back to normal
    return logits

new = torch.randint(0, 49152, (4, 50)).repeat(1, 2)    # 4 new lists, twice

def copied(off):
    guess = run(new, off)[:, 50:-1].argmax(dim=-1)
    return (guess == new[:, 51:]).float().mean().item()

mixed = [heads[i] for i in torch.randperm(480).tolist()]
plt.figure(figsize=(7, 4))
for group, color in [(mixed, "#5a6b8c"), (heads, "#d64545")]:
    plt.plot([copied(group[:c]) for c in range(11)], "o-", color=color)
plt.legend(["random heads off", "best copying heads off"])
plt.xlabel("number of heads turned off (of 480)")
plt.ylabel("share of tokens copied right")
plt.ylim(0, 1)
plt.show()

for word in ["Potter", "Lemon"]:
    x = tok(text.replace("Potter", word), return_tensors="pt").input_ids
    i = tok(" " + word).input_ids[0]
    for off in [[], heads[:5]]:
        p = torch.softmax(run(x, off)[0, -1], dim=-1)
        print(f"Harry {word}, {len(off)} heads off: {p[i].item():.2f}")
# %% [see]
# Turn off 10 random heads, and almost nothing changes. Turn off the best 5 copying heads, and the model can hardly copy at all. That is 5 heads out of 480.
#
# {img:1 The line for random heads stays flat near 0.9. The line for copying heads falls almost to zero after five heads}
#
# The numbers below are the chance the model gives to the right last name.
#
# {out:1}
#
# Harry Lemon is gone, but Harry Potter survives. A likely reason: the model met Harry Potter many times in its training texts. It has probably never met Harry Lemon, so it has to copy.
# %% [play]
# - **Use your own names.** Change `text`. Take a friend's first name and invent a last name. End the text with the first name.
# - **Move the sink.** Start the sentence with a different word, for example "Banana." Does the dark line stay at the left edge?
# - **Change the length.** Repeat 5 tokens, or 200, instead of 50. When does the model copy better?
# - **Find the helpers.** The chapter says that copying takes two heads, and that the earlier one looks one token back. Score all heads with `A2[:, :, t, t - 1]`. Then turn off the best ones before layer 17. What happens to the copying?
# - **A forgetful writer.** Keep the hooks on and let the model write a story with `model.generate`. Can it still write? What can it no longer do?
# %% [end]
# You opened a real model, found the few heads that copy, and checked it by turning them off. Researchers find induction heads in bigger LLMs too. They seem to help a model use what is in your prompt: a name, a variable in your code, or an example you gave it.
