# %% [meta]
# {"slug": "02-speed-card", "page": "02-numbers-and-hardware.html", "label": "Chapter 2",
#  "title": "A speed card for your computer",
#  "time": "about 45 minutes", "needs": "a laptop with about 5 GB of free memory, `numpy`, `matplotlib`, and `torch` and `transformers` for the last two steps",
#  "get": "a speed card of your own computer, and a speed limit for any LLM on it"}
# %% [intro]
# How fast can your computer write text with an LLM? You can find out before you download any model. You need only two numbers: how fast it does math, and how fast it reads memory.
#
# You measure both and print them on a card. Then you make a prediction, and test it with a real model.
#
# {img:1 A dark card with two large numbers: math speed and memory speed}
# %% [step] Measure the math
# Multiply two big matrices and take the time. The work is the formula from the chapter: 2 FLOPs for every pair of numbers.
#
# A computer is always busy with other things too. So we try a few times and keep the best time.
# %% [code]
import os, time
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

def best_time(job, tries=5):
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        job()
        times.append(time.perf_counter() - start)
    return min(times)

n = 4096
A = np.random.default_rng(0).random((n, n), dtype=np.float32)
B = A.T.copy()

flops = 2 * n * n * n  #? m, n and k are all equal to n here
math_speed = flops / best_time(lambda: A @ B)
print(f"{math_speed / 1e9:,.0f} billion FLOPs per second")
# %% [see]
# {out:1}
#
# This is our laptop. Yours will show another number.
# %% [step] Measure the memory
# Now read 2 GB from memory. We ask for the largest number in a huge array. To answer, the computer must look at every number once.
#
# In the kitchen of this chapter, a carrier brings the crates. One thread is one carrier. Is one enough? Try more and see.
# %% [code]
big = np.ones(500_000_000, dtype=np.float32)

def read_speed(n_threads):
    parts = np.array_split(big, n_threads)       # one part for each thread
    with ThreadPoolExecutor(n_threads) as pool:
        seconds = best_time(lambda: list(pool.map(np.max, parts)), 10)
    return big.size * 4 / seconds  #? bytes per second. How big is one FP32?

speeds = []
for n_threads in (1, 2, 4, 8, os.cpu_count()):
    speeds.append(read_speed(n_threads))
    print(f"threads: {n_threads:2}  {speeds[-1] / 1e9:4.0f} GB per second")
memory_speed = max(speeds)
# %% [see]
# One carrier is not enough. All threads together read much more than one thread alone. We are looking for a limit, so we keep the best number.
#
# {out:1}
# %% [step] Print the card
# One more number belongs on the card. The chapter calls it the ridge point: how many FLOPs can the computer do while one byte arrives?
# %% [code]
owner = "my laptop"
ridge = math_speed / memory_speed  #? FLOPs per byte

plt.figure(figsize=(7, 3.6))
plt.axes([0, 0, 1, 1], facecolor="#1f2540", xticks=[], yticks=[])

def put(x, y, text, size, color="white"):
    plt.text(x, y, text, fontsize=size, color=color)

put(0.06, 0.84, "SPEED CARD", 22, "#e5b62b")
put(0.56, 0.84, owner, 16)
put(0.06, 0.52, f"{math_speed / 1e9:,.0f}", 44, "#8fb4ff")
put(0.06, 0.42, "billion FLOPs per second", 13)
put(0.06, 0.34, "H100 GPU: 989,000", 11, "#9aa5c0")
put(0.56, 0.52, f"{memory_speed / 1e9:,.0f}", 44, "#ffa766")
put(0.56, 0.42, "GB per second from memory", 13)
put(0.56, 0.34, "H100 GPU: 3,350", 11, "#9aa5c0")
put(0.06, 0.12, f"While 1 byte arrives, I can do {ridge:.1f} FLOPs.", 15)
plt.show()
# %% [see]
# The small grey numbers belong to the H100, the big GPU from the chapter.
#
# Look at the last line. To write text, a model with 4 bytes per weight needs only half a FLOP per byte. Your computer can do much more than that. So most of its math power will have to wait.
#
# {img:1 The finished speed card}
# %% [step] Make two predictions
# To write one token, a model does about 2 FLOPs per weight. It also reads every weight from memory once. Each fact gives a speed limit in tokens per second.
#
# We ask about two models: the small SmolLM2-360M with 4 bytes per weight, and Llama 3.1 8B in a 4-bit format.
# %% [code]
def predict(weights, bytes_each):
    by_math = math_speed / (2 * weights)  #? speed / work for one token
    by_memory = memory_speed / (weights * bytes_each)  #? speed / bytes
    return by_math, by_memory

small = predict(362e6, 4)
large = predict(8.03e9, 0.5)  #? 8.03 billion weights. 4 bits = ? bytes

for name, (by_math, by_memory) in [("small", small), ("8B", large)]:
    print(f"{name:6} math allows {by_math:5.0f} tokens per second,",
          f"memory allows {by_memory:4.0f}")
# %% [see]
# Two limits, and you can never beat the lower one. For the small model they are very far apart. If you look only at the math, you expect a very fast writer. Which number is closer to the truth?
#
# {out:1}
# %% [step] Ask a real model
# Time to test it. This cell downloads SmolLM2-360M (about 720 MB) and lets it write 50 tokens. We try a few thread counts again and keep the best speed.
# %% [code]
import textwrap
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
text = "The fastest computer in the world was bored, because"
prompt = tok(text, return_tensors="pt")

def write():
    return model.generate(**prompt, max_new_tokens=50, min_new_tokens=50,
                          do_sample=False, pad_token_id=0)

real = 0
for n_threads in (1, 2, 4, 8):
    torch.set_num_threads(n_threads)
    real = max(real, 50 / best_time(write, 3))
print(textwrap.fill(tok.decode(write()[0]), 70))

names = ["math allows", "memory allows", "real speed"]
bars = [small[0], small[1], real]
plt.figure(figsize=(7, 2.2))
plt.barh(names, bars, color=["#2f6fde", "#e8833a", "#2f9e6e"])
for y, value in enumerate(bars):
    plt.text(value, y, f" {value:,.0f}", va="center")
plt.gca().invert_yaxis()
plt.xlim(0, max(bars) * 1.12)
plt.title("SmolLM2-360M: tokens per second")
plt.show()
# %% [see]
# The math number was far too hopeful. The real speed stays below the memory limit, as it should.
#
# It does not reach the limit, because Python and many small steps between the matmuls take time too.
#
# {out:1}
#
# {img:1 Three bars: a very long one for math, a short one for memory, and a shorter one for the real speed}
# %% [step] Catch the computer waiting
# Is it really the memory? Here is a test. Let the model read 64 tokens at once instead of 1. That is 64 times more math, but the weights are still read from memory only once.
#
# Guess first: how much longer will it take?
# %% [code]
def read_tokens(k):
    with torch.no_grad():
        model(torch.zeros((1, k), dtype=torch.long))

torch.set_num_threads(1)
one = best_time(lambda: read_tokens(1), 10)
many = best_time(lambda: read_tokens(64), 10)
print(f" 1 token:  {one * 1000:4.0f} ms")
print(f"64 tokens: {many * 1000:4.0f} ms, {many / one:.1f} times as long")
# %% [see]
# 64 times more math, but only a few times longer. So with one token, the math part of your computer was mostly waiting. With 64 tokens, every weight is carried in once and used 64 times.
#
# {out:1}
#
# These are the GEMV and the GEMM from the chapter. It is also why a chatbot reads your question much faster than it writes the answer.
# %% [play]
# - **Collect cards.** Change `owner` and run the first three steps on another computer. Which of the two numbers differs more?
# - **Use your own text.** Change `text` and let the model go on. At this speed, how long would it need for a book of 100,000 tokens?
# - **Shrink the weights.** Call `predict` for the small model with 2 bytes and with 0.5 bytes per weight. Which limit moves, and which one stays?
# - **Be an H100.** Set `math_speed = 989e12` and `memory_speed = 3.35e12`, and predict again. Which limit is lower now?
# - **Find the border.** Try 1, 8, 64, 256 and 1,024 tokens in the last step, and plot tokens per second. Where does the line stop climbing? From there on, the math is the limit.
# %% [end]
# Two numbers tell you a lot about the speed of an LLM. When it writes for one person, it mostly waits for memory. That is why LLM chips need fast memory and not only fast math, and why smaller number formats help so much ([Chapter 13](13-quantization.html)).
