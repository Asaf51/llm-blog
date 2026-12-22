# %% [meta]
# {"slug": "16-receipt", "page": "16-life-of-a-request.html", "label": "Chapter 16",
#  "title": "Print the receipt for one request",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers`, `matplotlib`, and a 720 MB model download",
#  "get": "a shop receipt for a question you asked, with every token, millisecond and byte on it"}
# %% [intro]
# A shop gives you a receipt. An LLM should too. You ask one small question, follow it through the whole machine, and print what it used: tokens, time, memory and money.
#
# Then you ask a second question, with only four tokens. Its receipt has a surprise, and one idea from the book makes it better.
#
# {img:4 Three paper receipts side by side, for the first question, the follow-up, and the follow-up with a saved cache}
# %% [step] Send a question
# This is step 4 of the trace in this chapter: the chat template. You type one short question. Guess first: how many tokens does the model get?
# %% [code]
import copy
import textwrap
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)            # we only write, we do not train

def to_tokens(chat):
    return tok.apply_chat_template(chat, add_generation_prompt=True,
                                   return_dict=False)

def count(text):
    return len(tok(text)["input_ids"])

question = "Do I need an umbrella in London in May?"
chat = [{"role": "user", "content": question}]

print(tok.decode(to_tokens(chat)))
print("you typed:     ", count(question), "tokens")
print("the model gets:", len(to_tokens(chat)), "tokens")
# %% [see]
# {out:1}
#
# Somebody wrote a system prompt for you. It comes with the model, and you never see it in a chat window. The markers, such as `<|im_start|>`, are tokens too.
# %% [step] Answer with a stopwatch
# Now the model answers. The first pass is prefill: it reads the whole prompt. After that, every pass writes one token. We note the time after each part.
#
# You write the two lines at the heart of every LLM server.
# %% [code]
def ask(chat, cache, skip=0):
    ticks = [time.perf_counter()]
    ids = to_tokens(chat)
    ticks.append(time.perf_counter())    # the tokens are ready
    new, out = ids[skip:], []            # skip is for later
    while len(out) < 200:
        # inputs 2 and 3 stay empty (None), input 4 is the cache,
        # and the model adds to the cache by itself
        scores = model(torch.tensor([new]), None, None, cache).logits[0, -1]
        token = scores.argmax().item()  #? the token with the highest score
        out.append(token)
        ticks.append(time.perf_counter())
        if token == tok.eos_token_id: break     # the model says: I am done
        # the cache already holds everything before this token
        new = [token]  #? a list: what must the model still read?
    return {"typed": count(chat[-1]["content"]), "in": len(ids),
            "cached": skip, "out": out, "ticks": 1000 * np.array(ticks)}

model(torch.tensor([to_tokens(chat)]))   # a warm-up, for a fair stopwatch
cache = DynamicCache()                   # an empty KV cache
first = ask(chat, cache)
answer = tok.decode(first["out"], skip_special_tokens=True)
print(textwrap.fill(answer, 76))
# %% [see]
# {out:1}
#
# A careful answer from a small model. We care about the bill today, not about the weather.
# %% [step] Draw the time
# `ticks` holds the moments we noted, in milliseconds. Each bar below goes from one tick to the next.
# %% [code]
def timeline(runs, title, end=None):
    plt.figure(figsize=(8, 1.2 + 0.6 * len(runs)), layout="tight")
    for label, run in runs.items():
        t = run["ticks"] - run["ticks"][0]
        colors = ["#5a6b8c", "#d64545"] + ["#2f6fde"] * len(run["out"])
        plt.barh(label, np.diff(t), left=t[:-1], color=colors[:len(t) - 1],
                 edgecolor="white", linewidth=0.5)
    plt.gca().invert_yaxis()
    plt.xlim(0, end)
    plt.xlabel("milliseconds")
    plt.title(title)
    plt.show()

timeline({"question 1": first}, "Red: prefill. Blue: one bar per new token")
print(f"tokenize: {first['ticks'][1] - first['ticks'][0]:.2f} ms")
# %% [see]
# {img:1 One red bar for prefill, then a long row of small blue bars}
#
# {out:1}
#
# Prefill reads 40 tokens in one red bar, and it also gives the first token of the answer. Then come the blue bars, one for each token after that. Almost all of the time is blue. Tokenizing is there too, at the very left, but it is far too short to see.
# %% [step] Weigh the memory
# Two things are in memory: the weights and the KV cache. The cheat sheet has a formula for both. SmolLM2 has 32 layers, 5 KV heads, and 64 numbers per head. We use float32, so every number takes 4 bytes.
#
# Then we check your formula against the real cache.
# %% [code]
n_weights = sum(w.numel() for w in model.parameters())
weight_bytes = n_weights * 4  #? the weights, in bytes
kv_per_token = 2 * 32 * 5 * 64 * 4  #? 2 x L x h_kv x d_h x bytes

n = cache.get_seq_length()
real = sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)
print("weights:         ", weight_bytes, "bytes")
print("cache, formula:  ", kv_per_token * n, "bytes for", n, "tokens")
print("cache, measured: ", real, "bytes")
# %% [see]
# {out:1}
#
# Your formula is right to the last byte. The cache holds the prompt and the answer, but not the very last token. The model wrote that one and never read it.
# %% [step] Print the receipt
# Only the money is missing. We invent a shop with the prices from this chapter, in dollars per million tokens: $3 for new input, $0.30 for cached input, $15 for output.
# %% [code]
def receipt(run):
    new, cached, out = run["in"] - run["cached"], run["cached"], len(run["out"])
    t = run["ticks"]
    kv = kv_per_token * (run["in"] + out - 1)
    price = (new * 3 + cached * 0.3 + out * 15) / 1e6  #? count x price
    line = "-" * 30
    return "\n".join([
        "        THE TOKEN SHOP", line,
        f"you typed           {run['typed']:6} tok",
        f"added for you       {run['in'] - run['typed']:6} tok",
        f"TOKENS IN           {run['in']:6} tok",
        f"TOKENS OUT          {out:6} tok", line,
        f"first token after     {t[2] - t[0]:5.0f} ms",
        f"each next token       {np.diff(t[2:]).mean():5.0f} ms",
        f"weights               {weight_bytes / 1e6:5.0f} MB",
        f"KV cache              {kv / 1e6:5.1f} MB", line,
        f"new input     {new:4}   ${new * 3 / 1e6:.6f}",
        f"cached input  {cached:4}   ${cached * 0.3 / 1e6:.6f}",
        f"output        {out:4}   ${out * 15 / 1e6:.6f}",
        f"TOTAL                ${price:.6f}", line,
        "    thank you, come again"])

print(receipt(first))
# %% [see]
# {out:1}
#
# There it is. Every line comes from a chapter of this book: the tokens from [Chapter 3](03-tokens.html), the weights from [Chapter 2](02-numbers-and-hardware.html), the milliseconds from [Chapter 11](11-inference.html), the KV cache from [Chapter 12](12-kv-cache.html), and the prices from [Chapter 15](15-serving.html).
#
# In the words of this chapter, "first token after" is the TTFT, and "each next token" is the TPOT. Most of the money goes to the output.
# %% [step] Ask a follow-up
# Now a very short question: "And in July?" It has only four tokens, so the input should cost almost nothing. But the model remembers nothing between two calls. So what do you have to send?
# %% [code]
follow_up = [{"role": "assistant", "content": answer},
             {"role": "user", "content": "And in July?"}]
chat2 = chat + follow_up  #? the model has forgotten everything

second = ask(chat2, DynamicCache())
answer2 = tok.decode(second["out"], skip_special_tokens=True)
print(textwrap.fill(answer2, 76), "\n")
print(receipt(second))
timeline({"question 1": first, "question 2": second},
         "The start of both answers", end=1.5 * np.diff(second["ticks"])[1])
# %% [see]
# {out:1}
#
# You typed 4 tokens, and the shop counts 141. To ask "And in July?", you had to send the system prompt, your first question and the whole first answer again. You already paid for that answer once, as output. Now you pay for it again, as input.
#
# The total is not higher this time, but only because this answer is shorter. The input alone costs 3.5 times more than before, and it grows with every new question.
#
# {img:1 The start of two timelines. The red prefill bar of question 2 is much longer than the one of question 1}
#
# You also wait longer. The red bar is prefill, and there is more to read now.
# %% [step] Do not read it twice
# The model has read almost all of this text before, and `cache` from step 2 still holds that work. So use it again, and read only what is new. This is prompt caching.
#
# It works only if the new prompt starts with exactly the same tokens. We check that first.
# %% [code]
old = to_tokens(chat) + first["out"]      # what the cache has seen
print("same start: ", to_tokens(chat2)[:n] == old[:n])

saved = copy.deepcopy(cache)             # a copy, so you can run this again
skip = n  #? how many tokens has the model already read? Look at step 4
third = ask(chat2, saved, skip)
print("same answer:", third["out"] == second["out"])

runs = {"question 1": first, "question 2": second, "2 with cache": third}
timeline(runs, "The start of all three answers",
         end=1.5 * np.diff(second["ticks"])[1])

fig, axes = plt.subplots(1, 3, figsize=(10, 4), facecolor="#d9dee8",
                         layout="tight")
for ax, (label, run) in zip(axes, runs.items()):
    ax.text(0.5, 0.5, receipt(run), family="monospace", fontsize=10,
            ha="center", va="center", ma="left")
    ax.set_title(label)
    ax.set_xticks([]); ax.set_yticks([])
plt.show()
# %% [see]
# {out:1}
#
# {img:1 The start of three timelines. With the cache, the red bar of question 2 is short again}
#
# The answer is the same, token for token. But the model reads 15 tokens instead of 141, so the red bar is short again.
#
# {img:2 Three paper receipts side by side, for the first question, the follow-up, and the follow-up with a saved cache}
#
# Compare the last two receipts. The input of question 2 now costs about a fifth. The KV cache line did not change, because the memory is still needed. The shop keeps it for you, and that is why cached input is cheap but not free.
# %% [play]
# - **Ask your own question.** Change `question` and run everything again. Which line of the receipt changes the most?
# - **Order a short answer.** Put `{"role": "system", "content": "Answer in five words."}` at the start of `chat`. Does the model listen? What happens to the total?
# - **Use real prices.** Look up the prices of a model that you use, and put them in. What would a million requests like yours cost?
# - **Keep talking.** Write a loop that asks ten follow-ups without a cache, and print a receipt for each. From which question on do you pay more for input than for output?
# - **Break the cache.** Change one word in the first message of `chat2`, and look at "same start". How many tokens at the start are still the same? Only those can be used again.
# %% [end]
# You followed one question from the keyboard to the bill. A big provider does this for thousands of people at once, on much bigger machines, but the lines on the receipt are the same.
#
# This was the last task of the book. You can now explain every line on that receipt, because you worked each one out yourself. Well done, and enjoy what you build next.
