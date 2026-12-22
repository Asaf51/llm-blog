# %% [meta]
# {"slug": "p4-mind-reader", "page": "p4-probability-and-information.html", "label": "Primer 4",
#  "title": "Build a mind reader",
#  "time": "about 45 minutes", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a program that guesses your next key before you press it"}
# %% [intro]
# Type 0 and 1 again and again, as randomly as you can. It feels easy. But you have habits, and a small program can find them. You will build a program that guesses each key before it sees it.
#
# Claude Shannon, the founder of information theory, described such a "mind-reading machine" in 1953. Yours needs only counting and conditional probability.
#
# {img:3 Two charts. The orange line for typed keys leaves the grey lines of the random coins: more hits, fewer bits.}
# %% [step] Type some keys
# The string below is only an example, so that the notebook runs. I made it up. It copies two habits that real people have: they switch between 0 and 1 too often, and they avoid long runs.
#
# Replace it with your own keys. Type about 400, fast, and try to be random. Do not use a coin.
# %% [code]
import numpy as np
import matplotlib.pyplot as plt

keys = """
01001101110010100011010011101001011000101101110100
10110001101001110101100101000110111001011010001110
10011010010111100101101001100011101010011011000101
11010010011101011000110100101110010011010001011110
00110100111000101101100101001110100010110111001010
01101000111010110010011011010000101110100110110100
10111001010011010001101110010110001011010011101011
00010110100111001010001101011100100110100101110001
"""
keys = "".join(keys.split())      # one long string

print(len(keys), "keys")
print("share of 1s:", round(keys.count("1") / len(keys), 2))
# %% [see]
# {out:1}
#
# Half zeros, half ones. It looks random. If you used your own keys, all your numbers from here on will be different.
# %% [step] First idea: count the 0s and 1s
# How likely is a 1 as the next key? Look at all past keys and take the share of 1s.
#
# One small trick: pretend that you already saw one 0 and one 1. Then the chance is never exactly 0 or 1, and the program never says "impossible".
# %% [code]
def chance_of_1(past):
    ones = past.count("1") + 1        # one extra 1
    return ones / (len(past) + 2)  #? divide by all keys. How many are extra?

for past in ["", "1", "1111"]:
    print(repr(past), "->", round(chance_of_1(past), 2))
# %% [see]
# With no keys yet, the chance is one half. After four 1s it is high, but not 1.
#
# {out:1}
# %% [step] Play the game
# Now the program walks through your keys. Before each key it makes a guess. Only then it looks.
#
# We keep two scores. The **hit rate** is the share of right guesses. The **surprise** is measured in bits, as in this chapter. The average surprise is the cross-entropy, the same score that an LLM is trained with.
# %% [code]
def play(keys, chance):
    hits, bits = [], []
    for i in range(len(keys)):
        p1 = chance(keys[:i])         # it sees only the past
        guess = "1" if p1 > 0.5 else "0"  #? guess the more likely key
        # now look: which chance did the real key get?
        p_real = p1 if keys[i] == "1" else 1 - p1
        surprise = -np.log2(p_real)  #? the surprise of p_real, in bits
        hits.append(guess == keys[i])
        bits.append(surprise)
    return np.array(hits), np.array(bits)

def report(name, hits, bits):
    print(f"{name}: hit rate {hits.mean():.0%},",
          f"surprise {bits.mean():.2f} bits per key")

hits0, bits0 = play(keys, chance_of_1)
report("only counting", hits0, bits0)
# %% [see]
# {out:1}
#
# Useless. A coin toss also gives about 50% and 1 bit. Knowing how many 1s you typed does not help.
# %% [step] One idea: look at the last few keys
# Your habits are not in the single keys. They are in what you type **after** other keys. So ask a better question: what is the chance of a 1, **given** the last 4 keys?
#
# This is conditional probability. Keep only the moments when the same 4 keys came before, and ignore the rest. Then count as in step 2.
#
# A small example: in `0100110`, the pair `01` appears twice. After the first one came a 0, after the second one came a 1. So `keys_after("0100110", "01")` must give `"01"`.
# %% [code]
def keys_after(past, last):
    n = len(last)
    after = ""
    for i in range(len(past) - n):
        if past[i:i + n] == last:
            after += past[i + n]  #? the key that came right after these n
    return after

def chance_with_memory(past, n=4):
    last = past[-n:]  #? the last n keys
    return chance_of_1(keys_after(past, last))

hits, bits = play(keys, chance_with_memory)
report("only counting", hits0, bits0)
report("last 4 keys  ", hits, bits)

def so_far(x):                        # the average up to each key
    average = np.cumsum(x) / np.arange(1, len(x) + 1)
    average[:20] = np.nan             # too few keys, do not draw these
    return average

plt.figure(figsize=(6, 3))
plt.plot(so_far(hits0) * 100, color="#5a6b8c", label="only counting")
plt.plot(so_far(hits) * 100, color="#e8833a", label="last 4 keys")
plt.axhline(50, color="black", lw=0.8, ls="--")
plt.title("Hit rate so far, in %")
plt.xlabel("keys typed")
plt.legend()
plt.show()
# %% [see]
# {out:1-2}
#
# Now it works. The program is right about two times out of three, and your keys surprise it less than a coin would. It needs some keys to warm up, and then the orange line climbs.
#
# {img:1 The orange line climbs above 60 percent, the grey line stays below 50 percent}
#
# The 66% belongs to my made-up string. Your number will be different. Scott Aaronson once wrote such a program for his students, and [he says](https://www.scottaaronson.com/democritus/lec18.html) it was right about 70% of the time.
# %% [step] Look at the habits it found
# What did the program learn? Ask it for the chance of a 1 after each group of 4 keys. A bar that goes up means "you usually type 1 here". A bar that goes down means 0.
# %% [code]
groups = [f"{c:04b}" for c in range(16)]      # 0000, 0001, ... 1111
chances = []
for g in groups:
    p1 = chance_of_1(keys_after(keys, g))  #? keys_after, then chance_of_1
    chances.append(p1)

colors = ["#7b5cd6" if p > 0.5 else "#1aa3a3" for p in chances]
plt.figure(figsize=(7, 3))
plt.bar(groups, np.array(chances) - 0.5, bottom=0.5, color=colors)
plt.axhline(0.5, color="black", lw=0.8)
plt.ylim(0, 1)
plt.xticks(rotation=60)
plt.title("Chance that the next key is 1, after these 4 keys")
plt.show()
# %% [see]
# {img:1 Sixteen bars, one for each group of four keys. Many are far from the middle line.}
#
# Look at `1000`. After three 0s in a row, a 1 is almost sure to come. After `0111` it is the other way around: a 0 comes. The string avoids long runs, and that gives it away. For a fair coin, the bars would stay much closer to the middle line.
# %% [step] Now try to read the mind of a coin
# Does the program find habits everywhere? Give it 20 strings that nobody typed. For every key, NumPy tosses a fair coin.
#
# Before you run it, guess: where will the hit rate and the surprise end?
# %% [code]
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2))
coin_hits, coin_bits = [], []
for seed in range(20):
    r = np.random.default_rng(seed)
    coin = "".join(r.choice(["0", "1"], len(keys)))
    h, b = play(coin, chance_with_memory)
    left.plot(so_far(h) * 100, color="#5a6b8c", alpha=0.3)
    right.plot(so_far(b), color="#5a6b8c", alpha=0.3)
    coin_hits.append(h)
    coin_bits.append(b)

left.plot(so_far(hits) * 100, color="#e8833a", lw=2.5)
right.plot(so_far(bits), color="#e8833a", lw=2.5)
left.set_title("Hit rate so far, in %")
right.set_title("Surprise so far, bits per key")
for ax in (left, right):
    ax.set_xlabel("keys (orange: typed, grey: coins)")
plt.tight_layout()
plt.show()

report("your keys", hits, bits)
report("20 coins ", np.array(coin_hits), np.array(coin_bits))
# %% [see]
# {out:1}
#
# {img:1 Orange: typed keys, 66 percent hits and 0.90 bits. Grey: 20 coins, around 50 percent hits and above 1 bit.}
#
# The mind reader is helpless. On average it is right half of the time. One coin got lucky and reached 58%, but even there the surprise stays above 1 bit.
#
# Why above 1, and not exactly 1? The entropy of a fair coin is 1 bit, and no program can do better than that on average. Ours does a little worse. It sees habits that are not there, and pays for them in bits.
# %% [play]
# - **Use your own keys.** If you have not done it yet, do it now. Then ask a friend. Who is harder to read?
# - **Change the memory.** Try `n=1`, `n=2` and `n=12` in `chance_with_memory`. Why does a very long memory not help?
# - **Beat it.** Now you know how it works. Type 400 new keys and try to push your surprise up to 1 bit.
# - **Hide a pattern.** Make a string that looks random to a friend but follows a secret rule. Does the program find the rule?
# - **Play live.** Write a loop with `input()` that asks for one key at a time. Make the guess before you ask, and show it after.
# %% [end]
# You built a small language model with two "words", 0 and 1. An LLM plays the same game: it looks at the last tokens, gives every possible next token a probability, and is scored by its surprise. It can only win where there is a pattern. Real randomness cannot be predicted.
