# %% [meta]
# {"slug": "12-memory", "page": "12-kv-cache.html", "label": "Chapter 12",
#  "title": "Give a model a memory",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers`, `matplotlib`, and a 720 MB model download",
#  "get": "a model that reads a guide once and then answers every question almost at once"}
# %% [intro]
# A model remembers nothing between two steps. So it reads everything again, for every single token. Here you give it a memory, the KV cache from this chapter. You look at what is inside, and you even put it in a file.
#
# Then the model reads a guide to a small island once. After that, every answer starts almost at once. The red bars show how long you wait without the saved memory. The short teal bars show the wait with it.
#
# {img:3 Five questions, each with a long red bar and a very short teal bar}
# %% [step] Write without a memory
# We use SmolLM2-360M-Instruct, a small chat model. The function `chat` puts your question into the format that the model knows.
#
# The first version has no memory. In every step, the whole text goes through the model again, just to get one more token. What do you think will happen to the time per token?
# %% [code]
import copy
import os
import textwrap
import time
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only write, we do not train

def chat(question):
    text = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    return tok(text, return_tensors="pt").input_ids

def write_without(ids, n=120):
    words, times = [], []
    for i in range(n):
        start = time.perf_counter()
        scores = model(ids, use_cache=False).logits[0, -1]
        times.append(time.perf_counter() - start)
        new = scores.argmax().view(1, 1)     # always the most likely token
        if new == tok.eos_token_id: break    # the model says: I am done
        words.append(new.item())
        ids = torch.cat([ids, new], dim=1)  #? join ids and new: torch.cat, dim=1
    return tok.decode(words), times

def draw(lines):
    plt.figure(figsize=(7, 3.5))
    for times, label, color in lines:
        plt.plot([1000 * t for t in times], label=label, color=color)
    plt.title("How long does each new token take?")
    plt.xlabel("token number")
    plt.ylabel("milliseconds")
    plt.ylim(0)
    plt.legend()
    plt.show()

model(chat("Hi"))                    # a warm-up, so the stopwatch is fair
question = "Tell me a short story about a goat who becomes a mayor."
story, slow = write_without(chat(question))
print(textwrap.fill(story, 76))
draw([(slow, "no cache", "#d64545")])
# %% [see]
# A story about a goat called Gus. We stop it after 120 tokens, so the end is missing.
#
# {out:1}
#
# The line climbs. Every new token makes the text longer, and the whole text is computed again.
#
# {img:1 A red line that climbs from left to right}
# %% [step] Turn the cache on
# Old tokens never change. So the model can save their keys and values, and read them instead of computing them again.
#
# The loop is the same as before. Only two things are different: the model gets a cache, and the last line of the loop is new. That line is yours.
# %% [code]
def write_with(ids, cache, n=120):
    words, times = [], []
    for i in range(n):
        start = time.perf_counter()
        # inputs 2 and 3 stay empty (None), input 4 is the cache,
        # and the model adds to the cache by itself
        scores = model(ids, None, None, cache).logits[0, -1]
        times.append(time.perf_counter() - start)
        new = scores.argmax().view(1, 1)
        if new == tok.eos_token_id: break
        words.append(new.item())
        ids = new  #? what must the model still read in the next step?
    return tok.decode(words), times

cache = DynamicCache()               # an empty cache
story2, fast = write_with(chat(question), cache)

print("same story: ", story == story2)
print(f"no cache:    {sum(slow):.1f} seconds")
print(f"with cache:  {sum(fast):.1f} seconds")
draw([(slow, "no cache", "#d64545"), (fast, "with cache", "#1aa3a3")])
# %% [see]
# {out:1}
#
# {img:1 The red line without a cache climbs, the teal line with a cache stays low and almost flat}
#
# The first teal step takes a little longer, because the model reads your whole question there. After that it reads one token per step, and the line stays almost flat.
#
# And the story is the same, word for word. The cache is not a shortcut that makes the text worse. It only skips work that was already done.
# %% [step] Weigh the memory
# What is in the cache now? Every layer has one tensor with keys and one with values. SmolLM2 has 32 layers, 5 KV heads per layer, and 64 numbers per head. We use float32, so each number takes 4 bytes.
#
# Use the formula from the chapter. Then compare it with the real tensors.
# %% [code]
n = cache.get_seq_length()
print("tokens in the cache:", n)
print("keys of one layer:  ", list(cache.layers[0].keys.shape))

per_token = 2 * 32 * 5 * 64 * 4  #? the formula: 2 x L x h_kv x d_h x b
real = sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)

print("bytes per token:    ", per_token)
print("formula, all tokens:", per_token * n)
print("the real tensors:   ", real)
# %% [see]
# {out:1}
#
# The formula is right, to the last byte. Every token costs 80 KiB, even a tiny one like "a".
#
# Read the shape from left to right: 1 text, 5 KV heads, 141 tokens, 64 numbers. The cache holds your question and the story. Only the very last token is missing, because the model wrote it but never read it.
# %% [step] Ask about a long text
# Now give the model something to read. This is a guide to Tilla, an island that does not exist. So the model cannot know it from its training.
#
# The guide comes first, then the question. Every question starts with a new, empty cache. The number in front of each answer is the wait for the first token.
# %% [code]
guide = """Welcome to Tilla, a small island with its own train. This guide
tells you all you need for a visit.

Getting here. The ferry to Tilla is called the Blue Goose. It leaves the
harbor of Port Anker every morning at 7:40 and goes back at sunset. A ticket
costs 12 shells. Shells are the money of the island. You can change your own
money at the post office, but not on Sundays, because it is closed then.

The train. The train of Tilla has one wagon and one driver. Her name is Olga
Brandt, and she has driven it for 31 years. The line has only four stops:
Harbor, Market, Lighthouse and Goat Hill. A full trip takes 18 minutes. The
train stops for every goat on the track, and there are many goats.

Where to sleep. The only hotel is the Sleepy Whale, next to the market. It
has six rooms, and every room has a different color. The yellow room has the
best view of the sea. Breakfast is served from 8 to 10. It is always fish
soup. If you do not like fish, tell the cook the evening before.

What to see. The lighthouse was built in 1874. It is painted green, because
the painter had only green paint left. Climb the 142 steps to the top, and
you can see whales in May and June. On Goat Hill lives a goat called Admiral.
He is the mayor of the island. The people elected him in 2016, and he has won
every vote since then. Visitors may shake his hoof, but they should bring him
an apple first. He does not like bananas.

What to eat. The famous dish of Tilla is seaweed cake with honey. The best
one is sold at the bakery of the Lund brothers. They open at 5 in the morning
and close when everything is sold. That is usually before noon.

Rules. Please do not whistle near the harbor, because the ferry captain
thinks that it brings storms. Do not feed the seagulls. If you find a glass
bottle with a letter inside, bring it to the museum. The museum has 211 such
letters, and a woman named Petra Holm answers every one of them.

Weather. It rains often in autumn, and the wind is strong all year. Bring a
warm coat, even in summer. In winter the ferry comes only on Mondays."""

rules = "Answer in one short sentence. Use only this guide.\n\n"
guide_ids = tok(f"<|im_start|>system\n{rules}{guide}<|im_end|>\n",
                return_tensors="pt").input_ids
print("tokens in the guide:", guide_ids.shape[1])

def answer(ids, cache):
    text, times = write_with(ids, cache, n=40)
    print(textwrap.fill(f"{times[0]:.2f} s  {text}", 76))
    return times[0]                   # the wait for the first token

questions = ["Who is the mayor of the island?", "Who drives the train?",
             "Why is the lighthouse green?", "When does the ferry leave?",
             "What is the famous dish?"]
waits_before = []
for q in questions:
    ids = torch.cat([guide_ids, chat(q)], dim=1)  #? guide first, then q
    waits_before.append(answer(ids, DynamicCache()))
# %% [see]
# {out:1}
#
# The mayor is a goat, and the model found him. But look at the waits. Every question has to wait for the whole guide, because the model reads it again each time.
# %% [step] Read once, ask many times
# All five prompts start with the same 570 tokens. So the keys and values of these tokens are the same too. Read the guide once and save its cache. This is prefix caching.
#
# Be careful: the model adds new tokens to the cache you give it. If all questions used the saved cache itself, the second question would also see the first one. So what should each question get?
# %% [code]
saved = DynamicCache()
start = time.perf_counter()
model(guide_ids, None, None, saved)
print(f"{time.perf_counter() - start:.2f} s  to read the guide once\n")

waits_after = []
for q in questions:
    cache = copy.deepcopy(saved)  #? use copy.deepcopy
    waits_after.append(answer(chat(q), cache))

plt.figure(figsize=(7, 3.5))
plt.barh(questions, waits_before, 0.8, color="#d64545", label="read again")
plt.barh(questions, waits_after, 0.4, color="#1aa3a3", label="saved cache")
plt.gca().invert_yaxis()
plt.title("How long until the answer starts?")
plt.xlabel("seconds")
plt.xlim(0, 1.4 * max(waits_before))
plt.legend(loc="right")
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Five questions, each with a long red bar and a very short teal bar}
#
# You pay for the guide once. After that, each question reads only its own few tokens, and the answers are the same as before.
#
# The positions are right too. The guide still starts at position 0, and the question continues where the guide ends. That is why the shared part must come first.
# %% [step] Put the memory in a file
# The cache is only a set of numbers. So you can save it like any other file and load it again tomorrow. Guess first: the guide is about 2 KB of text. How big is its cache?
#
# One warning. A file like this can also hold hidden code that runs when you load it. So only load cache files that you made yourself.
# %% [code]
torch.save(saved, "island.pt")
print("the guide as text: ", len(guide), "bytes")
print("the guide as cache:", os.path.getsize("island.pt"), "bytes")

# weights_only=False: use this only for files that you made yourself
loaded = torch.load("island.pt", weights_only=False)
wait = answer(chat("How long is a full trip with the train?"), loaded)
# %% [see]
# {out:1}
#
# The model answers from the file. It did not have to read the guide again. But the file is more than 20,000 times bigger than the text. This is the price of a fast memory.
# %% [play]
# - **Write your own guide.** Describe your home for a guest, or the rules of a game. Then ask about it.
# - **Catch it.** Ask "Can I whistle at the harbor?" and compare the answer with the guide. A cache makes a model faster, not smarter.
# - **Let it remember you.** Make one copy of the saved cache and use it for two questions: "My name is Zoe." and then "What is my name?". Now try it with a fresh copy for each. What does the model call you?
# - **Make it forget.** Remove the last 270 tokens from a copy with `cache.crop(-270)`. The goat is in the part that is gone. Who is the mayor now?
# - **Round the memory.** Make a copy, and for every `l` in `cache.layers` set `l.keys = l.keys.round(decimals=1)`. Do the same with `l.values`. Does the model still know the mayor? Now try `decimals=0`.
# %% [end]
# You built the memory that every LLM server uses, and you know what it costs. When you ask an LLM several questions about one long document, prefix caching is what lets the later answers start sooner.
