# %% [meta]
# {"slug": "15-scheduler", "page": "15-serving.html", "label": "Chapter 15",
#  "title": "Be the scheduler",
#  "time": "about 45 minutes", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a small simulator that shows why a chat service can answer so many people at once"}
# %% [intro]
# You run a GPU that can work on 4 answers at once. People arrive at random times. Some want a few words, some want a long text. Who goes next, and when?
#
# You will write two schedulers and draw what they do. The first one leaves big holes. The second one closes most of them, with one small change.
#
# {img:3 Two timelines with colored bars. The upper one has large grey holes, the lower one is almost full}
# %% [step] Let people arrive
# Time runs in steps. In one step, every busy slot writes one token. So an answer of 20 tokens keeps its slot busy for 20 steps.
#
# This code makes 26 visitors, A to Z. Each one has a name, an arrival time and a number of tokens. Then you work out the best possible result: how many steps do 4 slots need for all this work, if no slot ever rests?
# %% [code]
import numpy as np
import matplotlib.pyplot as plt

def make_visitors(n, gap, seed=90):
    r = np.random.default_rng(seed)
    arrive = np.cumsum(r.exponential(gap, n)).astype(int)
    tokens = 3 + r.exponential(10, n).astype(int)
    names = [chr(65 + i % 26) for i in range(n)]       # A, B, C, ...
    return list(zip(names, arrive.tolist(), tokens.tolist()))

visitors = make_visitors(26, gap=3)
total = sum(tokens for name, arrive, tokens in visitors)
best = total / 4  #? how many steps, if 4 slots share the work and never rest?
print("the first three visitors:", visitors[:3])
print("tokens in total:", total, "  best possible:", best, "steps")

colors = ["#7b5cd6", "#e8833a", "#2f9e6e", "#2f6fde", "#d64545", "#1aa3a3"]
plt.figure(figsize=(8, 4))
for i, (name, arrive, tokens) in enumerate(visitors):
    plt.barh(-i, tokens, left=arrive, color=colors[i % 6])
    plt.text(arrive - 1, -i, name, ha="right", va="center", fontsize=8)
plt.yticks([])
plt.xlabel("step")
plt.title("When each person arrives, and how many tokens they want")
plt.show()
# %% [see]
# {out:1}
#
# {img:1 One bar per person, from A to Z, with very different lengths}
#
# Each bar starts when the person arrives. This is what everybody dreams of: a slot of your own, right away. But often six or seven people want a slot at the same time, and you have 4.
# %% [step] The first scheduler: wait for a full batch
# This is static batching from the chapter. Wait until 4 people are here, or until the first one has waited 8 steps. Start them together. Then nobody new gets in until the whole batch is done.
#
# You write the two rules that make it static.
# %% [code]
def static(visitors, slots=4, patience=8):
    queue, bars, t = list(visitors), [], 0
    free_at = 0                                # when the GPU is free again
    while queue:
        here = [v for v in queue if v[1] <= t]        # who has arrived?
        full = len(here) >= slots  #? are there enough people for all slots?
        late = len(here) > 0 and t - here[0][1] >= patience
        if t >= free_at and (full or late):
            batch = here[:slots]
            for slot, (name, arrive, tokens) in enumerate(batch):
                bars.append((name, slot, arrive, t, t + tokens))
            # v[2] is the number of tokens of visitor v
            free_at = t + max(v[2] for v in batch)  #? t + the longest answer
            queue = queue[len(batch):]
        t += 1
    return bars

def draw(ax, bars, title, slots=4):
    end = max(bar[4] for bar in bars)
    ax.barh(range(slots), end, color="#e3e6ec")       # grey = idle
    for name, slot, arrive, start, stop in bars:
        ax.barh(slot, stop - start, left=start, edgecolor="white",
                color=colors[(ord(name) - 65) % 6])
        ax.text((start + stop) / 2, slot, name, color="white",
                ha="center", va="center", fontsize=8)
    ax.set_yticks(range(slots), [f"slot {s + 1}" for s in range(slots)])
    ax.invert_yaxis()
    ax.set_xlabel("step")
    ax.set_title(title)

bars = static(visitors)
fig, ax = plt.subplots(figsize=(8, 2.2))
draw(ax, bars, "Static batching: wait for the whole batch")
plt.show()
# %% [see]
# {img:1 A timeline with four rows and large grey holes}
#
# Grey means that a slot does nothing. Look at F and H. They want long answers, so E and G finish early, and their slots stay empty. At that time many people are already waiting outside.
# %% [step] Measure it
# Two numbers tell you how good a scheduler is. How long does a person wait before the answer starts? And which share of the slot time does real work?
# %% [code]
def measure(bars, slots=4):
    # one bar is (name, slot, arrive, start, stop)
    waits = [b[3] - b[2] for b in bars]  #? a list: the wait of every b
    end = max(b[4] for b in bars)
    useful = sum(b[4] - b[3] for b in bars)       # colored part of the picture
    busy = useful / (slots * end)  #? colored part / (slots x end)
    return np.mean(waits), busy, end

def report(name, bars, slots=4):
    wait, busy, end = measure(bars, slots)
    print(f"{name:10} wait {wait:5.1f}   busy {busy:4.0%}   done at {end}")

report("static", bars)
# %% [see]
# {out:1}
#
# `wait` is the average wait in steps, and `busy` is the share of busy slot time. More than half of the slot time is wasted. And remember the best possible number from step 1. Static batching takes about twice as long.
# %% [step] Fill the holes
# The GPU is not too slow. The rule is bad. Why should a free slot wait for its neighbors?
#
# This is continuous batching. Every slot gets its own `free_at`. As soon as a slot is free, the next person in the queue takes it.
# %% [code]
def continuous(visitors, slots=4):
    queue, bars, t = list(visitors), [], 0
    free_at = [0] * slots                 # now every slot has its own time
    while queue:
        for slot in range(slots):
            free = free_at[slot] <= t  #? is THIS slot free at step t?
            here = len(queue) > 0 and queue[0][1] <= t
            if free and here:
                name, arrive, tokens = queue.pop(0)
                bars.append((name, slot, arrive, t, t + tokens))
                free_at[slot] = t + tokens  #? when is this slot free again?
        t += 1
    return bars

bars2 = continuous(visitors)
report("static", bars)
report("continuous", bars2)

fig, ax = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
draw(ax[0], bars, "Static batching: wait for the whole batch")
draw(ax[1], bars2, "Continuous batching: take a free slot at once")
plt.tight_layout()
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Static batching with big grey holes above, continuous batching almost without holes below}
#
# The holes in the middle are gone. Same people, same 4 slots, same tokens. A little grey is left at the start and at the end, when there are not enough people to fill the slots.
# %% [step] Turn up the traffic
# How many people can this GPU take before the queue gets out of hand? Send 1,000 visitors, first slowly, then faster and faster. Everything is given here. Before you run it, guess where each line shoots up.
# %% [code]
gaps = [12, 10, 9, 8, 7, 6, 5, 4.5, 4, 3.5, 3]     # steps between visitors
people = [100 / gap for gap in gaps]
plt.figure(figsize=(7, 3.6))
for scheduler, color in [(static, "#d64545"), (continuous, "#2f9e6e")]:
    waits = [measure(scheduler(make_visitors(1000, gap)))[0] for gap in gaps]
    plt.plot(people, waits, "o-", color=color, label=scheduler.__name__)
plt.ylim(0, 60)                          # longer waits are cut off here
plt.xlabel("new people per 100 steps")
plt.ylabel("average wait in steps")
plt.title("The same GPU, more and more visitors")
plt.legend()
plt.show()
# %% [see]
# {img:1 Average wait against traffic. The static line shoots up at about 14 people per 100 steps, the continuous line at about 30}
#
# When a line shoots up, people arrive faster than the slots can serve them, and the queue only grows. With continuous batching this happens at about twice the traffic. So in this little world, the same GPU can serve about twice as many people.
# %% [play]
# - **Rush hour.** Let everybody arrive at step 0: `rush = [(name, 0, tokens) for name, arrive, tokens in visitors]`. Compare the waits and the end times. What can a scheduler still improve, and what not?
# - **The person who wants a whole book.** Set `visitors[4] = ("E", 12, 200)` and draw both timelines again. Who has to wait for E now?
# - **More slots.** Try `slots=8` in the scheduler, in `report` and in `draw`. The wait gets shorter. What happens to the share of busy slots?
# - **Your own chats.** Take your last 20 answers from a chat app and count the words in each. Use these numbers as tokens. Are they as different as the ones here?
# - **Short answers first.** Change `continuous` so that a free slot takes the shortest answer in the queue. The average wait gets shorter. Who pays for it? And why can a real server not do exactly this?
# %% [end]
# You wrote the rule at the heart of every modern LLM server: decide again before every step. Real schedulers also watch the memory for the KV cache and cut long prompts into chunks, but the loop is the same. It is one reason why a chat service can afford to answer so many people at once.
