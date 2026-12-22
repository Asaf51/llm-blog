# %% [meta]
# {"slug": "14-no-letter-e", "page": "14-sampling.html", "label": "Chapter 14",
#  "title": "Never use the letter e: take control of a model's words",
#  "time": "about 45 minutes", "needs": "a laptop with 8 GB of memory, `torch`, `transformers`, `matplotlib`, and one download of about 720 MB",
#  "get": "a sampler you wrote yourself, and a story without a single e"}
# %% [intro]
# Try to write one sentence without the letter e. It is hard. You will make a real model tell a whole story that way, and it will not slip once.
#
# {out:22-25}
#
# You do not train the model for this, and you do not ask it. You write the sampler, the small piece of code that picks the next token. Whoever writes the sampler decides which words are possible.
#
# {img:2 Two bar charts of the next word, before the ban the word the is far ahead, after the ban it is at zero and the word a leads}
# %% [step] Write the two knobs
# A sampler gets one score per token and turns the scores into probabilities. Write the two most important knobs: temperature and top-p.
#
# Test them on five scores for "The cat sat on the". Four are from the chapter. We added "moon", a silly one.
# %% [code]
import re
import textwrap
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

def probabilities(scores, T=1.0, top_p=1.0):
    p = (scores / T).softmax(-1)  #? temperature first, then softmax
    p, order = p.sort(descending=True)
    before = p.cumsum(-1) - p           # what the better tokens hold together
    keep = before < top_p  #? keep a token while `before` is below top_p
    result = torch.zeros_like(p)
    result[order] = p * keep            # back to the old order
    return result / result.sum()  #? make them add up to 1 again

def bars(ax, words, p, title, color="#7b5cd6"):
    ax.barh(words, p, color=color)
    ax.set_title(title, fontsize=10)
    ax.set(xlim=(0, 1), xticks=(0, 0.5, 1))

words = ["mat", "floor", "bed", "couch", "moon"]
scores = torch.tensor([4.0, 3.2, 2.5, 2.1, 0.5])
fig, ax = plt.subplots(1, 4, figsize=(9, 2.3), sharey=True)
bars(ax[0], words, probabilities(scores, T=0.3), "cold, T = 0.3")
bars(ax[1], words, probabilities(scores), "normal, T = 1")
bars(ax[2], words, probabilities(scores, T=3), "hot, T = 3")
bars(ax[3], words, probabilities(scores, T=3, top_p=0.8), "T = 3, top-p 0.8")
ax[0].invert_yaxis()
plt.tight_layout()
plt.show()
# %% [see]
# {img:1 Four bar charts for mat, floor, bed, couch and moon, cold gives almost everything to mat, hot makes the bars more equal, top-p removes moon}
#
# Cold gives almost everything to "mat". Hot moves the bars closer together, and even "moon" gets a real chance. Top-p removes "moon" and shares its part among the others.
# %% [step] From cold to hot
# Now use your function on a real model, SmolLM2-360M. It gives 49,152 scores at a time instead of five.
#
# `write` repeats the same loop for every token: get the scores, turn them into probabilities, draw one token. We run it twice for each temperature. Top-p is off here, so you see only the temperature.
# %% [code]
name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only run it, we do not train

def write(prompt, n=40, T=0.9, top_p=0.9, stage=None, seed=0):
    torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids
    cache, new = DynamicCache(), []             # the KV cache of Chapter 12
    for _ in range(n):
        # inputs 2 and 3 stay empty (None), input 4 is the cache
        scores = model(ids, None, None, cache).logits[0, -1]
        if stage:
            scores = stage(scores)              # we need this in step 4
        p = probabilities(scores, T, top_p)  #? use your function
        token = torch.multinomial(p, 1)         # draw one token
        new.append(token.item())
        ids = token[None]                       # next time, read only this one
    return tok.decode(new)

def show(label, text):
    print(textwrap.fill(f"{label}: ...{text}", 74, subsequent_indent="   "))

prompt = "It was a cold, dark night, and a small dog"
for T in (0.1, 0.8, 2.0):
    for seed in (0, 1):
        show(f"T = {T}", write(prompt, n=30, T=T, top_p=1.0, seed=seed))
# %% [see]
# {out:1}
#
# At 0.1 you get nearly the same story twice, and it is boring. At 0.8 you get two different stories that mostly make sense. At 2.0 you get junk, because all the unlikely tokens together win most draws. Your stories may differ from ours.
# %% [step] Ask nicely
# Now the rule: no letter e. It is the most common letter in English. Look at `prompt`: it has no e, so a story without one is possible.
#
# First, just ask for it. The code prints every e as a capital E, so you can spot them.
# %% [code]
# ask for a story without the letter e, and end with two line breaks (\n\n)
ask = 'Here is a story that never uses the letter "e":\n\n'  #? your words

def count_e(story):
    show(f"{story.lower().count('e')} times e", story.replace("e", "E"))

for seed in (0, 1):
    count_e(write(ask + prompt, seed=seed))
# %% [see]
# {out:1}
#
# Asking did not help at all. This small model only continues text. It was never trained to follow a rule. Models that are trained to follow rules do better, but the chapter showed that they still slip.
# %% [step] Do not ask, decide
# The model gives scores. You decide what happens to them. So before every draw, change the score of each token with an e, so that it can never be picked. The chapter calls this a mask.
#
# We also ban tokens with unusual characters. Without that, one of our test stories ended in a long row of invisible spaces.
# %% [code]
tokens = [tok.decode([i]) for i in range(len(tok))]
has_e = torch.tensor(["e" in t.lower() for t in tokens])
plain = torch.tensor([bool(re.fullmatch(r"[A-Za-z ,.!?'\"\n-]+", t))
                      for t in tokens])
print(has_e.sum().item(), "of", len(tokens), "tokens contain an e")

def no_e(scores):
    scores[has_e | ~plain] = -torch.inf  #? which score can never win?
    return scores

for seed in (0, 1):
    count_e(write(prompt, n=60, stage=no_e, seed=seed))

ids = tok(prompt + " was lying on", return_tensors="pt").input_ids
scores = model(ids).logits[0, -1]
top = scores.topk(7).indices
words = [tokens[i] for i in top]
colors = ["#d64545" if has_e[i] else "#7b5cd6" for i in top]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
bars(ax[0], words, probabilities(scores)[top], "before", colors)
bars(ax[1], words, probabilities(no_e(scores))[top], "after the ban", colors)
ax[0].invert_yaxis()
plt.tight_layout()
plt.show()
# %% [see]
# {out:1}
#
# More than half of all tokens are gone, and the model still tells a story. There is no e, and that is not luck. The probability of every token with an e is exactly 0.
#
# {img:1 Two bar charts of the next word, before the ban the word the is far ahead, after the ban it is at zero and the word a leads}
#
# The chart shows the next word after "a small dog was lying on". The model wanted "the" (red). The ban sets it to zero, and the allowed words share its part.
# %% [step] Force the answer you need
# The same trick works the other way around: allow only a few tokens and forbid all the rest. Now your program gets a number, or a yes or no, and never a long sentence.
# %% [code]
digit = torch.tensor([t.isdecimal() for t in tokens])
yes_no = torch.tensor([t in (" Yes", " No") for t in tokens])

def only_digits(scores):
    scores[~digit] = -torch.inf  #? forbid everything that is not a digit
    return scores

def only_yes_no(scores):
    scores[~yes_no] = -torch.inf  #? the same idea
    return scores

def compare(question, stage, n):
    q = f"Question: {question}\nAnswer:"
    print(question)
    print("   free:  ", write(q, n=12, T=0.1).split("\n")[0].strip())
    print("   forced:", write(q, n=n, T=0.1, stage=stage).strip())

compare("In which year did World War II end?", only_digits, n=4)
compare("How many days are in a week?", only_digits, n=1)
compare("How many legs does a spider have?", only_digits, n=1)
compare("Is pizza better than pasta?", only_yes_no, n=1)
compare("Should I buy a boat?", only_yes_no, n=1)
compare("Is Paris in France?", only_yes_no, n=1)
# %% [see]
# {out:1}
#
# Every forced answer has the right form. But look at the spider. The model knows the answer and wants to write it as a word. Words are forbidden, so it takes a digit, and the wrong one. The model also says that Paris is not in France.
#
# The mask guarantees the form. It does not make the answer true.
# %% [play]
# - **Take away another letter.** Ban "a" or "t", or two letters at once. Start with your own sentence. Which letter hurts the story most?
# - **Only words with m.** Allow only the tokens where `re.fullmatch(r" [mM][a-z]+", t)` finds something. One of our stories went "made me mad Monday morning madness".
# - **Save the spider.** For the digit questions, put a space after `Answer:`. Now a digit is a natural next token. How many legs does the spider have?
# - **Cut first, then heat.** In `probabilities`, remove `/ T` from the first line and write `(p * keep) ** (1 / T)` instead of `p * keep`. Now top-p comes before the temperature. Compare the stories at `T=1.5`, before and after the change.
# - **Fill in JSON.** Start with `text = 'Mia is 34 years old. She has a dog. The same as JSON: {"age": '`. Let the model add two digits. Then you add `, "dog":` and it may choose only between `" true"` and `" false"`. Close the bracket and read it with `json.loads`.
# %% [end]
# A model only gives scores. The code around it decides what can be said. Real systems force valid JSON in the same way: before every token, they work out which tokens still fit and set all other scores to minus infinity.
