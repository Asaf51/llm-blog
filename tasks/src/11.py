# %% [meta]
# {"slug": "11-eight-stories", "page": "11-inference.html", "label": "Chapter 11",
#  "title": "Write eight stories at the same time",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers`, `matplotlib`, and a 720 MB model download",
#  "get": "eight little stories, and a speed test of your own computer"}
# %% [intro]
# A storm, an old inn, and a knock at the door. Eight different guests come in, and a small model writes a story for each of them. You run the two phases from this chapter by hand, prefill and decode, with a stopwatch on each.
#
# Writing the stories one by one is slow. Then one idea from the chapter makes your computer write several times more words per second. It needs no better computer and no smaller model.
#
# {img:1 Two bar charts, all stories together get many more tokens per second in a large batch, while each single story gets fewer}
# %% [step] Read the story so far
# We use SmolLM2-360M, a small base model. It is built like Llama, and its weights take about 1.4 GB in float32. It only continues text, so we give it the start of a story.
#
# First comes prefill: the model reads the whole prompt in one pass and fills the KV cache. It gives back `scores`, one number for every possible next token. For now, the cache is just a box that remembers. Chapter 12 opens it.
# %% [code]
import textwrap
import time
from statistics import median
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only write, we do not train

start = """The Lantern was the last inn before the mountain. It had nine
rooms, one fireplace, and a cook named Marta who never smiled. Every winter
the snow closed the road, and every winter the same people sat at the same
tables and told the same old stories. But one night was different. A storm
came down from the mountain, so loud that nobody could sleep. The guests sat
close to the fire and drank hot soup. Old Tomas played the violin. Marta
counted the candles, because there were only seven left. The wind pulled at
the windows, and the lamp above the door went out. Then somebody knocked,
three times, slowly. Everybody stopped talking. Who walks over a mountain in
a storm? Marta put down the candles, took the big iron key, and opened the
door. Snow blew into the room. When it settled, they saw who it was. In the
doorway stood a""".replace("\n", " ")

def forward(ids, cache):
    # inputs 2 and 3 stay empty (None), input 4 is the cache,
    # and the model adds to the cache by itself
    return model(ids, None, None, cache).logits[:, -1]

prompt = tok(start + " dragon", return_tensors="pt").input_ids
forward(prompt, DynamicCache())     # a warm-up, so the stopwatch is fair

cache = DynamicCache()              # an empty KV cache
begin = time.perf_counter()
scores = forward(prompt, cache)  #? prefill: one pass for the whole prompt
read_time = time.perf_counter() - begin

print("tokens in the prompt:", prompt.shape[1])
print(f"time to read them:    {1000 * read_time:.0f} ms")
# %% [see]
# {out:1}
#
# Remember the time. You will need it in a moment.
# %% [step] Write what happens next
# Now decode: one token per pass. The function `pick` chooses the next token at random, but likely tokens win more often. [Chapter 14](14-sampling.html) explains this.
#
# The cache already remembers the story so far. So what is the only thing the model still has to read? Before you run it, guess: how much faster is one token than the whole prompt?
# %% [code]
def pick(scores, temperature=0.7):
    probs = (scores / temperature).softmax(-1)
    return torch.multinomial(probs, 1)     # roll the dice, once per story

def write(prompt, n=60):
    cache = DynamicCache()
    scores = forward(prompt, cache)
    story, times = [], []
    for i in range(n):
        new = pick(scores)
        story.append(new)
        begin = time.perf_counter()
        scores = forward(new, cache)  #? decode: what goes in now?
        times.append(time.perf_counter() - begin)
    return torch.cat(story, dim=1), median(times)

def show(guest, story):
    text = tok.decode(story).replace("\n", " ")
    print(textwrap.fill(f"A {guest}{text} ...", 76) + "\n")

torch.manual_seed(0)
story, step_time = write(prompt)
show("dragon", story[0])
print(f"time to write one token: {1000 * step_time:.0f} ms")
print(f"Reading {prompt.shape[1]} tokens took as long as",
      f"writing {read_time / step_time:.0f}.")
# %% [see]
# {out:1}
#
# Surprise: reading is much faster than writing, token for token. The model and the weights are the same in both phases. But prefill uses each weight for 186 tokens in one pass. Decode goes through all 1.4 GB for a single token.
# %% [step] Eight guests, one after the other
# Now eight guests knock. Write one story for each, one after the other. Each story has 60 tokens. While you wait, count: how often does your computer go through all the weights?
# %% [code]
guests = ["dragon", "robot", "ghost", "king",
          "bear", "pirate", "witch", "penguin"]
prompts = [tok(f"{start} {guest}", return_tensors="pt").input_ids
           for guest in guests]

begin = time.perf_counter()
for guest, prompt in zip(guests, prompts):
    write(prompt)
    print(f"{guest:8} ready after {time.perf_counter() - begin:4.1f} s")
# %% [see]
# {out:1}
#
# The poor penguin waits for seven other stories. And to write these 480 tokens, the computer went through all the weights almost 500 times. It is the book from this chapter, read again for every single word.
# %% [step] All eight at once
# The eight stories do not need each other. So let them share each reading of the weights. This is batching: one weight read, many tokens.
#
# You do not have to change `write` at all. Just give it a table with eight rows instead of one. All rows must have the same length. That works here, because each guest is exactly one token. Which shape do you expect?
# %% [code]
batch = torch.cat(prompts)  #? stack the eight prompts with torch.cat
print("shape of the batch:", list(batch.shape))

torch.manual_seed(12)
begin = time.perf_counter()
stories, step_time = write(batch)
print(f"all eight ready after {time.perf_counter() - begin:.1f} s\n")

for guest, story in zip(guests, stories):
    show(guest, story)
# %% [see]
# {out:1}
#
# The same model on the same computer wrote the same number of tokens, in much less time. It went through the weights only 61 times: once to read, and 60 times to write.
#
# The dice may give you other stories than ours. The model is small, so do not expect too much logic.
# %% [step] How far does it go?
# Which batch size is best on your computer? Try five sizes. In every step, each story gets one new token. So how many tokens does one step write?
# %% [code]
sizes = [1, 2, 4, 8, 16]
total, each = [], []
for size in sizes:
    stories, step_time = write(prompt.repeat(size, 1), n=30)
    speed = size / step_time  #? new tokens per second, all stories together
    total.append(speed)
    each.append(speed / size)
    print(f"batch {size:2}: {1000 * step_time:3.0f} ms per step")

fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
ax[0].bar([str(s) for s in sizes], total, color="#2f9e6e")
ax[0].set_title("All stories together")
ax[1].bar([str(s) for s in sizes], each, color="#2f6fde")
ax[1].set_title("Each single story")
for a in ax:
    a.set_xlabel("stories at the same time")
    a.set_ylabel("tokens per second")
plt.tight_layout()
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Two bar charts, the total speed grows strongly from batch 2 to batch 16, the speed of each single story falls after batch 1 and then changes only a little}
#
# Look at the steps from batch 2 to batch 16. A step takes a bit longer, but it writes eight times more tokens. That is why the green bars climb. The blue bars show the price: each single story grows more slowly than it would alone.
#
# One thing looks strange. On our laptop, batch 2 writes fewer tokens per second than batch 1. The math library has a special, faster routine for a single row. From two rows on, it uses another one. Your computer may behave differently here.
# %% [play]
# - **Invite your own guests.** Change the list of guests. Each one must be a single token, like "teacher" or "vampire". Check with `tok.tokenize(" hedgehog")`: this one has two.
# - **Write your own beginning.** Replace the text with the start of your own story. Let it end just before the guest is named.
# - **Eight times the penguin.** Use `batch = prompts[7].repeat(8, 1)`. You get eight different stories about the same guest.
# - **Change the dice.** Set `temperature` to 0.1, and later to 1.5. One makes the model repeat itself, the other makes it talk nonsense.
# - **Find the limit.** Add 32 and 64 to `sizes`. When does the total stop growing on your computer?
# %% [end]
# You measured both phases yourself, and you saw why LLM servers put many users into one batch: they all share each reading of the weights. One waste is left. All eight prompts begin with the same story, and the model read it eight times. The task in [Chapter 12](12-kv-cache.html#build-it) shows how to read a text only once.
