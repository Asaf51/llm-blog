# %% [meta]
# {"slug": "part2-your-own-llama", "page": "07-mixture-of-experts.html", "label": "Part II", "project": true,
#  "title": "Run a real language model with your own code",
#  "time": "about 3 hours, or a few evenings", "needs": "any laptop with about 4 GB of free memory, `torch`, `transformers`, `matplotlib`, and a 720 MB model download",
#  "get": "a real model with 32 layers that writes stories, and every step of its math is your code"}
# %% [intro]
# You have read about every part of a language model. Now you put the parts together. You write the whole math of a Llama-style model as a few small functions, about 60 lines. Then you load the trained numbers of a real model into it, SmolLM2-360M. You give it a first sentence, and it writes the rest:
#
# {out:91-100}
#
# PyTorch only multiplies and adds the tables. The attention, the MLP, the RoPE and the residual stream are your code. After every step you compare your numbers with the real model, so you always know where you stand.
# %% [step] Open the model file and look
# A model on disk is two things: a small file with settings, and a big file with numbers. Download both and read the settings first. Your code will use them, so nothing has to be guessed.
# %% [code]
import inspect, json, os, textwrap
import torch
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

name = "HuggingFaceTB/SmolLM2-360M"
cfg = json.load(open(hf_hub_download(name, "config.json")))
path = hf_hub_download(name, "model.safetensors")

for key in ["num_hidden_layers", "hidden_size", "num_attention_heads",
            "num_key_value_heads", "intermediate_size", "rope_theta",
            "rms_norm_eps", "tie_word_embeddings"]:
    print(f"{key:20} {cfg[key]}")
# %% [see]
# This is a small Llama: 32 layers, 960 numbers per token, 15 query heads and 5 key/value heads.
#
# {out:1}
# %% [code]
W = load_file(path)             # a plain dictionary: name -> table

for part in list(W)[:10]:
    print(f"{part:47} {list(W[part].shape)}")

numbers = sum(table.numel() for table in W.values())
print()
print("tables:           ", len(W))
print("numbers:          ", f"{numbers:,}")
print("numbers x 2 bytes:", f"{2 * numbers:,}")
print("size of the file: ", f"{os.path.getsize(path):,}")

# 2 bytes -> 4 bytes per number, a CPU works better with that
W = {part: table.float() for part, table in W.items()}
layers, heads = cfg["num_hidden_layers"], cfg["num_attention_heads"]
kv_heads = cfg["num_key_value_heads"]
# the query heads share the 960 numbers. How many does one head get?
dh = cfg["hidden_size"] // heads  #? use cfg["hidden_size"] and heads, with //
print("size of one head: ", dh)
# %% [see]
# A model file is just a list of tables with names. There is one table for the embedding, nine for each of the 32 layers, and one for the final norm. Together that makes 290.
#
# {out:1}
#
# The count explains the name “360M”. Each number takes 2 bytes, and that is almost exactly the size of the file. The small rest is the list of names and shapes. There is no code in the file. The code is your job.
#
# One table seems to be missing: the LM head. The setting `tie_word_embeddings` says why. This model uses the embedding table for both jobs.
# %% [step] The first table, and RMSNorm
# Before you start, get the answers. The `transformers` library runs the same model. A *hook* is a small function that the library calls whenever a part has finished. Our hook saves the result of every part. Later, `real["model.layers.0.mlp"]` is what the real MLP of the first layer gave back.
# %% [code]
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_grad_enabled(False)   # we only run the model, we do not train
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)

real = {}
def save_as(part):
    def hook(module, inputs, output):
        if isinstance(output, tuple): output = output[0]
        real[part] = output[0]
    return hook

for part, module in model.named_modules():
    module.register_forward_hook(save_as(part))

ids = tok("The cat sat on the").input_ids
words = [tok.decode([i]).replace(" ", "␣") for i in ids]
model(torch.tensor([ids]))      # run it once, the hooks fill real

def check(title, mine, theirs):
    print(title)
    for word, gap in zip(words, (mine - theirs).abs().amax(-1)):
        print(f"  {word:5} {gap:.5f}", "same" if gap < 0.001 else "DIFFERENT")

print(words, len(real), "saved results")
# %% [see]
# The five tokens of our test sentence, and the number of results that the hooks saved.
#
# {out:1}
#
# The function `check` will compare your numbers with these results. It prints the largest difference for each token. Now write the first two parts: the embedding lookup, and RMSNorm from [Chapter 4](04-neural-net-toolkit.html).
# %% [code]
eps = cfg["rms_norm_eps"]

def rmsnorm(x, scale):
    mean_square = (x**2).mean(-1, keepdim=True)
    # divide x by its typical size, then multiply by the learned scale
    return scale * x / torch.sqrt(mean_square + eps)  #? add eps in the root

# the embedding: one row of the table for each token id
x = W["model.embed_tokens.weight"][ids]  #? take the rows with these ids

print(x.shape)
check("embedding", x, real["model.embed_tokens"])
normed = rmsnorm(x, W["model.layers.0.input_layernorm.weight"])
check("first RMSNorm", normed, real["model.layers.0.input_layernorm"])
# %% [see]
# Five tokens, 960 numbers each. This is the start of the residual stream. Your numbers and the real ones are the same. If a line says DIFFERENT, fix it before you go on.
#
# {out:1}
# %% [step] Turn the clock hands (RoPE)
# Attention needs to know where each token is. RoPE cuts the 64 numbers of a query or key into 32 pairs. Each pair is a clock hand (a, b), and it turns a bit further with every position. A hand that turns by an angle ends up at (a cos − b sin, a sin + b cos).
#
# Which numbers form a pair? We take neighbors, as Meta does in its original Llama code: 0 and 1, then 2 and 3, and so on. In the code, `0::2` means “every second number, starting at 0”.
# %% [code]
theta = cfg["rope_theta"]

def angles(n):
    speed = theta ** (-torch.arange(0, dh, 2) / dh)   # 32 hands, fast to slow
    position = torch.arange(n)
    # every position times every speed, shape [n, 32]
    return torch.outer(position, speed)  #? torch.outer(..., ...)

def turn(x, angle):
    a, b = x[..., 0::2], x[..., 1::2]       # pairs (0, 1), (2, 3), ...
    new_a = a * angle.cos() - b * angle.sin()
    new_b = a * angle.sin() + b * angle.cos()  #? the second half of the rule
    return torch.stack([new_a, new_b], -1).flatten(-2)     # back in order

# Test 1: are the angles right? (The real table has 64 columns.
# It holds every angle twice, so we compare the first 32.)
check("cos of the angles", angles(5).cos(), real["model.rotary_emb"][:, :32])

# Test 2: same distance, same score?
torch.manual_seed(0)
q, k, t = torch.randn(dh), torch.randn(dh), angles(2000)
def score(i, j):                            # query at i, key at j
    return round((turn(q, t[i]) @ turn(k, t[j])).item(), 3)

print("positions 5 and 2:      ", score(5, 2))
print("positions 1005 and 1002:", score(1005, 1002))
print("positions 5 and 4:      ", score(5, 4))
# %% [see]
# Your angles match the real model. And the score depends only on the distance, as [Chapter 5](05-attention.html#rope-position-as-rotation) promised. Three apart gives the same score at the start and a thousand tokens later.
#
# {out:1}
# %% [step] Attention: 15 heads ask, 5 answer
# This is the heart of the model, and the longest function. Go slowly and follow the shapes. PyTorch stores a weight table as [out, in], so `multiply` flips it with `.T` first.
#
# There are 15 query heads but only 5 key/value heads. Heads 0, 1 and 2 share the first one, heads 3, 4 and 5 the second, and so on. `repeat_interleave(3, dim=0)` makes exactly these copies.
#
# In the blank for the scores, `q` and `k` have three axes: heads, tokens, numbers. To swap only the last two, write `k.transpose(1, 2)`. (`.T` would swap all three.)
# %% [code]
def multiply(x, part):
    return x @ W[part + ".weight"].T

def attention(x, i):                        # i is the number of the layer
    part, n = f"model.layers.{i}.self_attn.", len(x)
    # multiply, then cut into heads: [heads, tokens, 64]
    q = multiply(x, part + "q_proj").view(n, heads, dh).transpose(0, 1)
    k = multiply(x, part + "k_proj").view(n, kv_heads, dh).transpose(0, 1)
    v = multiply(x, part + "v_proj").view(n, kv_heads, dh).transpose(0, 1)

    q, k = turn(q, angles(n)), turn(k, angles(n))
    share = heads // kv_heads               # 3 query heads share one
    k = k.repeat_interleave(share, dim=0)
    v = v.repeat_interleave(share, dim=0)

    # every query with every key, shape [15, tokens, tokens]
    scores = q @ k.transpose(1, 2) / dh**0.5  #? divide by the root of dh
    future = torch.ones(n, n).triu(1).bool()
    scores = scores.masked_fill(future, -torch.inf)
    # turn each row into weights, then mix the values
    mixed = scores.softmax(-1) @ v  #? softmax(-1), then @ v
    mixed = mixed.transpose(0, 1).reshape(n, heads * dh)   # join the heads
    return multiply(mixed, part + "o_proj")

mine = attention(real["model.layers.0.input_layernorm"], 0)
check("attention, layer 1", mine, real["model.layers.0.self_attn"])
# %% [see]
# It runs without an error. But look at the numbers.
#
# {out:1}
#
# The first token is perfect. The other four are a little off. If you see about 0.027, 0.044, 0.026 and 0.135, then you wrote this step correctly. The mistake is older. It hides in a step that passed its tests.
#
# Do you have a suspicion? Write it down. We leave the bug in for now, because you should see once what such a small error does to a whole model.
# %% [step] The MLP: think alone
# The second half of a layer works on each token alone. Two tables, gate and up, widen the vector to 2,560 numbers. The gate decides how much of each number passes. A third table makes it narrow again. The gate goes through the SiLU curve, which is just x times sigmoid(x).
#
# We feed it the real input, so the attention bug cannot disturb this test.
# %% [code]
def silu(x):
    return x * torch.sigmoid(x)

def mlp(x, i):
    part = f"model.layers.{i}.mlp."
    gate = multiply(x, part + "gate_proj")
    up = multiply(x, part + "up_proj")
    # the gate goes through silu, then number by number times up
    wide = silu(gate) * up  #? use silu, gate and up
    return multiply(wide, part + "down_proj")

mine = mlp(real["model.layers.0.post_attention_layernorm"], 0)
check("MLP, layer 1", mine, real["model.layers.0.mlp"])
# %% [see]
# {out:1}
#
# All five are the same. The MLP is done.
# %% [step] Stack 32 layers and let it speak
# You have all the parts. Each layer adds two things to the stream, first from attention and then from the MLP. Each part reads a normed copy. At the end come the final norm and the LM head, which is the embedding table again.
# %% [code]
def forward(ids):
    x = W["model.embed_tokens.weight"][ids]
    after = []                              # the stream after each layer
    for i in range(layers):
        part = f"model.layers.{i}."
        normed = rmsnorm(x, W[part + "input_layernorm.weight"])
        x = x + attention(normed, i)  #? add the attention of layer i
        normed = rmsnorm(x, W[part + "post_attention_layernorm.weight"])
        x = x + mlp(normed, i)  #? add the MLP of layer i
        after.append(x)
    x = rmsnorm(x, W["model.norm.weight"])
    # one score for every token in the vocabulary
    scores = x @ W["model.embed_tokens.weight"].T  #? x @ embedding.T
    return scores, after

def next_words(start):
    scores, after = forward(tok(start).input_ids)
    return [tok.decode([i]) for i in scores[-1].topk(5).indices]

print(next_words("The cat sat on the"))
print(next_words("The capital of France is"))
print(next_words("One, two, three, four,"))
# %% [see]
# Your model runs, and it knows things. The first word in each list is its best guess.
#
# {out:1}
#
# So did the small error matter at all? Let it write something longer. `write` picks one of the 5 best next words, adds it to the text, and runs your whole model again.
# %% [code]
def write(start, n, seed=2, top=5):
    torch.manual_seed(seed)
    ids = tok(start).input_ids
    for step in range(n):
        scores, after = forward(ids)
        best = scores[-1].topk(top)
        pick = torch.multinomial(best.values.softmax(-1), 1)
        new = best.indices[pick].item()
        if new == tok.eos_token_id: break   # the model says: the end
        ids.append(new)
    return textwrap.fill(" ".join(tok.decode(ids).split()), 72)

before = write("Deep in the forest, an old fox", 60)
print(before)
# %% [see]
# No error message and no warning. But the story falls apart after a few words.
#
# {out:1}
#
# The short answers above did not show this problem.
# %% [step] Find the bug
# Time to be a detective. You have the stream after every layer, yours and the real one. Draw the difference for every layer and every token. Green means almost the same. Dark red means that the difference is about as big as the stream itself.
# %% [code]
def draw_map(title):
    scores, after = forward(ids)
    gap = torch.zeros(layers, len(ids))
    for i in range(layers):
        r = real[f"model.layers.{i}"]
        gap[i] = (after[i] - r).norm(dim=-1) / r.norm(dim=-1)
    plt.figure(figsize=(5, 5))
    plt.imshow(gap.clamp(min=1e-7).log10(), cmap="RdYlGn_r", vmin=-7,
               vmax=0, aspect="auto", origin="lower",
               extent=(-0.5, len(ids) - 0.5, 0.5, layers + 0.5))
    bar = plt.colorbar(ticks=[-6, -4, -2, 0])
    bar.ax.set_yticklabels(["0.0001%", "0.01%", "1%", "100%"])
    plt.xticks(range(len(ids)), words)
    plt.ylabel("layer")
    plt.title(title)
    plt.show()

draw_map("How far is your stream from the real one?")

# the real table of cosines again, the row of position 1
row = real["model.rotary_emb"][1]
print("columns 0 to 3:  ", [round(c, 3) for c in row[:4].tolist()])
print("columns 32 to 35:", [round(c, 3) for c in row[32:36].tolist()])
# %% [see]
# {img:1 A map with 32 layers and 5 tokens, the column of the first token is green, the other four columns are orange and red}
#
# Clue one: the first token is right in all 32 layers. What is special about it? It stands at position 0, so its hands do not turn. The bug must be in the turning.
#
# {out:1}
#
# Clue two: the two numbers of a pair must turn by the same angle. In the real table, columns 0 and 1 have different angles. But columns 0 and 32 have the same one, and so do 1 and 33. So number 0 does not belong to its neighbor. Its partner is number 32.
#
# That is the bug. Neighbors are not wrong, and Meta's own files need them. But the tables in this file were made for the other way: the first half goes with the second half. Code and tables must agree. Your tests in step 3 could not see this, because the distance rule works with any pairs. If you are curious, a “Go deeper” box in [Chapter 5](05-attention.html#rope-position-as-rotation) says more about it. Now write `turn` again.
# %% [code]
def turn(x, angle):
    half = dh // 2
    # pairs (0, 32), (1, 33), ...
    a, b = x[..., :half], x[..., half:]  #? the first half, the second half
    new_a = a * angle.cos() - b * angle.sin()
    new_b = a * angle.sin() + b * angle.cos()
    return torch.cat([new_a, new_b], -1)

mine = attention(real["model.layers.0.input_layernorm"], 0)
check("attention, layer 1", mine, real["model.layers.0.self_attn"])
draw_map("The same map with the right pairs")

print("neighbors as pairs:\n" + before)
print("\nfirst half with second half:")
print(write("Deep in the forest, an old fox", 60))
# %% [see]
# {out:1-6}
#
# {img:1 The same map, now completely green}
#
# Every token in every layer is green now. And here is the same start with the same seed and the same 361 million numbers. Only the pairs are different.
#
# {out:7-99}
# %% [step] The final test, and a story
# One last comparison, the strictest one. For each of the 5 tokens your model gives 49,152 scores, one per vocabulary token. Compare all of them with the real model.
# %% [code]
scores, after = forward(ids)
# your scores minus real["lm_head"], then .abs().max().item()
gap = (scores - real["lm_head"]).abs().max().item()  #? the largest gap

print("scores compared:   ", f"{scores.numel():,}")
print("largest difference:", f"{gap:.5f}")
print("a typical score:   ", f"{scores.abs().median():.1f}")
print("yours:  ", next_words("The cat sat on the"))
best = real["lm_head"][-1].topk(5).indices
print("library:", [tok.decode([i]) for i in best])

parts = [rmsnorm, angles, turn, multiply, attention, silu, mlp, forward]
lines = sum(len(inspect.getsource(f).splitlines()) for f in parts)
print("your model:        ", lines, "lines of Python")
# %% [see]
# {out:1}
#
# The tiny difference is only rounding. Computers cut off long decimals, and the library does the same math in a slightly different order. So this is not a toy. It is a real language model, and you wrote its math.
#
# So let it write. This takes a while, because your model reads the whole text again for every new word. [Chapter 12](12-kv-cache.html) shows how to avoid that.
# %% [code]
print(write("A small robot woke up in an empty library.", 125, seed=3))
# %% [see]
# {out:1}
#
# It is a small model, so not every story is this good, and yours may differ a little from ours. But every word went through your 32 layers.
# %% [play]
# - **Your own first line.** Change the start in step 8, or only the `seed`. Then try `top=1`, so it always takes the best word. Is that better?
# - **Turn off one layer.** Write `if i == 16: continue` as the first line inside the loop of `forward`. The model can still tell a story. Now try 0 or 3 instead of 16.
# - **Turn off one part.** Remove the line that adds the attention, so every token is alone. Then bring it back and remove the MLP line. Or let `turn` just return `x`, so the model cannot see the order. Each part breaks the text in its own way.
# - **Let it chat.** Change `name` in step 1 to `"HuggingFaceTB/SmolLM2-360M-Instruct"` and run everything again. Then try `print(write("<|im_start|>user\nWhat is a black hole?<|im_end|>\n<|im_start|>assistant\n", 80))`. Your code stays the same. Only the tables are new.
# - **Take a bigger one.** `"HuggingFaceTB/SmolLM2-1.7B"` has almost five times as many numbers, and your code runs it without a change. It is a 3.4 GB download and needs about 10 GB of free memory and some patience.
# - **Fix the tables, not the code.** Go back to neighbors as pairs. Now reorder the rows of every `q_proj` and `k_proj` table instead: in each head, row 0, then 32, then 1, then 33, and so on. The good story comes back.
# %% [end]
# You can now read the code of a real LLM, because you have written one. Llama 3.1 8B has the same parts with bigger tables, plus a small change in RoPE for long texts. And to build a Mixture-of-Experts model like the ones in this chapter, you would replace only one of your functions: `mlp`.
