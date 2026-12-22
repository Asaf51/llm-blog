# %% [meta]
# {"slug": "13-shrink", "page": "13-quantization.html", "label": "Chapter 13",
#  "title": "Shrink a model until it breaks, then rescue it",
#  "time": "about 45 minutes", "needs": "a laptop with 8 GB of memory, `torch`, `transformers`, `matplotlib`, and one download of about 720 MB",
#  "get": "a model that still writes with only 4 bits per number, and a chart of the damage"}
# %% [intro]
# You will take a real language model and round its numbers to fewer and fewer bits, until it talks nonsense. Then you save it with one idea from this chapter.
#
# With 4 bits per number, the model first gets stuck. After your fix it tells a story again, still with 4 bits.
#
# {out:12-14}
#
# {out:24-25}
# %% [step] Load the model and keep a copy
# We use SmolLM2-360M, a small model that continues text. It always writes the most likely next word, so the result changes only when the weights change.
#
# You will damage the weights many times. So keep a copy of the original.
# %% [code]
import math
import textwrap
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only run it, we do not train
original = {key: p.clone() for key, p in model.named_parameters()}

prompt = "Once upon a time, there was a little dog who"

def write(label):
    x = tok(prompt, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=25, do_sample=False)
    new = tok.decode(out[0, x.input_ids.shape[1]:])
    print(textwrap.fill(f"{label}: ...{new}", 74, subsequent_indent="   "))

write("original")
# %% [see]
# {out:1}
# %% [step] Write the ruler
# This function rounds every row of a matrix to a ruler of its own. The ruler here is simpler than the one in the chapter: zero sits in the middle, so there is no zero point. With 4 bits the codes go from -7 to 7. In general they go up to 2 to the power (bits - 1), minus 1. Test it on the eight numbers from Figure 13.2.
# %% [code]
def shrink(W, bits):
    # the codes go from -top to top
    top = 2 ** (bits - 1) - 1  #? 127 for 8 bits, 7 for 4, 1 for 2
    largest = W.abs().amax(dim=1, keepdim=True)     # one number per row
    scale = largest / top  #? the largest number must get the code top
    return (W / scale).round() * scale  #? go to the nearest code, read it back

eight = torch.tensor([[-1.2, -0.71, -0.05, 0.4, 0.88, 1.5, 2.37, 3.3]])
for bits in (8, 4, 2):
    print(bits, "bits:", [round(x, 2) for x in shrink(eight, bits)[0].tolist()])
# %% [see]
# {out:1}
#
# With 8 bits almost nothing changes. With 4 bits the ticks are 0.47 apart, as in step 6 of the figure. With 2 bits only three values are possible, and most numbers become zero. (`-0.0` is just zero.)
# %% [step] Shrink the whole model
# Now do this to every matrix of the model, and let it write the same story again. How many bits does it need? Make a guess before you run it.
# %% [code]
def shrink_model(bits, method):
    for key, p in model.named_parameters():
        if p.dim() == 2:                            # only the matrices
            p.data = method(original[key], bits)  #? use method on the original

for bits in (8, 6, 5, 4, 3, 2):
    shrink_model(bits, shrink)
    write(f"{bits} bits")
# %% [see]
# {out:1}
#
# Down to 5 bits you still get a story. It is not always the same story, because one different word changes everything after it. At 4 bits the model gets stuck on a piece of a word. At 3 and 2 bits it writes random pieces. Your nonsense may look a little different.
# %% [step] Find out what broke
# Why does it break so suddenly? Look at one row that the model needs all the time: the row of the embedding table for the word "the". It has 960 numbers. The picture shows the first 160 of them, before and after rounding to 4 bits.
# %% [code]
word = tok(" the").input_ids[0]
row = original["model.embed_tokens.weight"][word:word+1]

def look(rows, titles):
    fig, ax = plt.subplots(len(rows), 1, figsize=(7, 1.7 * len(rows)),
                           sharex=True, sharey=True)
    for a, r, title in zip(ax, rows, titles):
        a.bar(range(160), r[0, :160], width=1, color="#7b5cd6")
        a.set_title(title, fontsize=10)
        print(title, "->", (r == 0).sum().item(), "of 960 numbers are zero")
    plt.tight_layout()
    plt.show()

look([row, shrink(row, 4)], ["original", "4 bits, one scale"])
# %% [see]
# {img:1 Two bar charts of the same 160 numbers, one bar is far taller than the rest, and after rounding most small bars are gone}
#
# {out:1}
#
# One number is far larger than the rest. The chapter calls this an outlier. The ruler must reach it, so the ticks are far apart. More than half of the numbers in this row fall to zero, and their information is gone.
# %% [step] Give every 32 numbers their own scale
# The fix is one idea: let fewer numbers share a ruler. Cut every row into groups of 32. Then an outlier can only hurt its own group.
#
# You do not need a new ruler function. `shrink` already gives every row its own scale. So make the rows shorter.
# %% [code]
def shrink_groups(W, bits):
    small = W.reshape(-1, 32)  #? rows of 32: reshape(-1, ...), -1 = work it out
    return shrink(small, bits).reshape(W.shape)  #? shrink, then shape it back

look([row, shrink(row, 4), shrink_groups(row, 4)],
     ["original", "4 bits, one scale", "4 bits, a scale for every 32 numbers"])

for bits in (4, 3, 2):
    shrink_model(bits, shrink_groups)
    write(f"{bits} bits")
# %% [see]
# {img:1 The same bar chart three times, with groups of 32 the small bars are back, except in the group with the tall bar}
#
# Look at the third chart. The small numbers are back, except near the tall bar. That group still pays for its outlier, and the other groups do not.
#
# {out:1}
#
# Now 4 bits work again. At 3 bits the model almost makes sense. At 2 bits nothing helps, because a number can only be -1, 0 or 1 times the scale.
# %% [step] Measure it
# One story is not a proof. So measure the average surprise on a short text. This is the loss from [Chapter 8](08-pretraining.html), and lower is better.
#
# Count the size too. The scales are not free. There are 325,632 rows, but more than 11 million groups of 32.
# %% [code]
text = """My grandmother had a small shop near the harbor. Every morning she
opened the door at six, swept the floor and put fresh bread in the window. The
fishermen came first, because they had been awake all night. They bought coffee
and newspapers, and they told her about the weather. In the afternoon the
children came after school and looked at the candy for a long time. She knew
all of their names. She worked there for forty years."""
ids = tok(text.replace("\n", " "), return_tensors="pt").input_ids

def surprise(bits, method):
    shrink_model(bits, method)
    return model(ids, labels=ids).loss.item()

matrices = [W for W in original.values() if W.dim() == 2]
numbers = sum(W.numel() for W in matrices)
rows = sum(len(W) for W in matrices)

def megabytes(bits, scales):
    # each number takes `bits` bits, and each scale takes 16 bits
    total = numbers * bits + scales * 16  #? all the bits together
    return total / 8 / 1e6

ladder = [8, 6, 5, 4, 3, 2]
by_row = [surprise(b, shrink) for b in ladder]
by_group = [surprise(b, shrink_groups) for b in ladder]
start = surprise(16, lambda W, bits: W)             # the original weights

print(f"original: {megabytes(16, 0):.0f} MB, surprise {start:.2f}")
print("bits   one scale per row    a scale for every 32")
for b, r, g in zip(ladder, by_row, by_group):
    print(f"{b}   {megabytes(b, rows):6.0f} MB {r:7.2f}"
          f"   {megabytes(b, numbers // 32):8.0f} MB {g:7.2f}")

plt.figure(figsize=(7, 4))
plt.plot(ladder, by_row, "o-", color="#d64545", label="one scale per row")
plt.plot(ladder, by_group, "o-", color="#2f9e6e", label="a scale for every 32")
plt.axhline(start, color="#5a6b8c", ls=":", label="original model")
plt.axhline(math.log(49152), color="#e8833a", ls=":", label="blind guessing")
plt.gca().invert_xaxis()
plt.xlabel("bits per number")
plt.ylabel("average surprise")
plt.ylim(0, 20)
plt.title("Fewer bits, more surprise")
plt.legend()
plt.show()
# %% [see]
# {img:1 Two lines, surprise against bits, the red line for one scale per row jumps up at 4 bits, the green line for groups of 32 stays low until 4 bits}
#
# {out:1}
#
# At 4 bits, the small groups cut the surprise in half. They are now as good as 5 bits with one scale per row, and the model is still smaller.
#
# The orange line is a model that knows nothing and gives every token the same chance. Above that line, the model is worse than guessing. It is sure of the wrong words.
#
# One honest note: the sizes are what a packed file would need. In this notebook the rounded numbers still sit in memory as 32-bit floats.
# %% [play]
# - **Change the story.** Write your own `prompt`. Where does your story break?
# - **Use your own text.** Put an email or a page in your language into `text`. Does the surprise jump at the same number of bits?
# - **Find the guilty matrix.** Run `shrink_model(4, shrink)`. Then repair only the embedding table: `model.model.embed_tokens.weight.data = original["model.embed_tokens.weight"]`. Write the story again. Which matrix did most of the harm?
# - **Rescue 3 bits.** Change the groups from 32 to 8 numbers. The story comes back. But how many bits per weight do you pay now, with the scales?
# - **Cut the outlier off.** Multiply `scale` by 0.7 and add `.clamp(-top, top)` after `.round()`. This is the "clip" slider of the playground. Can you find a better value than 0.7?
# %% [end]
# You just built the idea behind Q4_0, the simplest 4-bit format of llama.cpp: codes of 4 bits, groups of 32, and one 16-bit scale per group. Many models that people run at home are stored in this way or in a smarter version of it.
