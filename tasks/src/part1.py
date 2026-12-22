# %% [meta]
# {"slug": "part1-beat-zip", "page": "04-neural-net-toolkit.html", "label": "Part I",
#  "title": "Beat zip with a language model", "project": true,
#  "time": "about 2 hours", "needs": "any laptop, `torch`, `transformers` and `matplotlib`, a 720 MB download",
#  "get": "a program that makes texts much smaller than zip, and brings them back exactly"}
# %% [intro]
# A language model guesses the next token. If the guess is right, why store the token at all? Store only the mistakes. Then the text gets very small.
#
# You will build a compressor from this idea. The other half of your program runs the same model and brings back the text, letter by letter the same.
#
# {img:3 Bars for four texts. For the story, the speech and the Python code, the new program is far smaller than zip. For random letters it is bigger}
# %% [step] Four texts, and the score to beat
# Here are four texts: a simple story, a famous speech (Lincoln at Gettysburg, 1863), a Python program and random letters. Which one will zip shrink the most?
#
# We use two compressors that come with Python. `zlib` does the work inside zip files. `lzma` is newer and often stronger, mostly on larger files. Both look for pieces of text that repeat.
# %% [code]
import lzma, random, time, zlib

story = """Tom has a small dog. The dog is called Max. Every morning they go
to the park together. Max likes to run after the ball, and Tom likes to throw
it. One day the ball lands in the lake. Max looks at the water. He does not
like to swim. He looks at Tom, and Tom looks at him. "I am not going in
there," says Tom. So they sit down on the grass and wait. After a while, a
little girl comes along. She has a long stick in her hand. "Is that your
ball?" she asks. "Yes," says Tom, "but it is too far away." The girl walks to
the edge of the lake and reaches out with the stick. She pulls the ball closer
and closer, until Max can take it in his mouth. "Thank you very much!" says
Tom. "What is your name?" "My name is Anna," says the girl, "and I come here
every day." From that day on, the three of them play together every morning.
Max still does not like the water. But now he knows that he has a friend who
can help. And Anna has something too. She has two new friends, and one of them
is always happy to see her."""

speech = """Four score and seven years ago our fathers brought forth on this
continent, a new nation, conceived in Liberty, and dedicated to the
proposition that all men are created equal. Now we are engaged in a great
civil war, testing whether that nation, or any nation so conceived and so
dedicated, can long endure. We are met on a great battle-field of that war. We
have come to dedicate a portion of that field, as a final resting place for
those who here gave their lives that that nation might live. It is altogether
fitting and proper that we should do this. But, in a larger sense, we can not
dedicate -- we can not consecrate -- we can not hallow -- this ground. The
brave men, living and dead, who struggled here, have consecrated it, far above
our poor power to add or detract. The world will little note, nor long
remember what we say here, but it can never forget what they did here. It is
for us the living, rather, to be dedicated here to the unfinished work which
they who fought here have thus far so nobly advanced. It is rather for us to
be here dedicated to the great task remaining before us -- that from these
honored dead we take increased devotion to that cause for which they gave the
last full measure of devotion -- that we here highly resolve that these dead
shall not have died in vain -- that this nation, under God, shall have a new
birth of freedom -- and that government of the people, by the people, for the
people, shall not perish from the earth."""

code = '''import random

words = ["apple", "river", "window", "garden", "music", "pencil"]


def hide(word, letters):
    result = ""
    for letter in word:
        if letter in letters:
            result += letter
        else:
            result += "_"
    return result


def play():
    word = random.choice(words)
    letters = set()
    lives = 6
    while lives > 0:
        print(hide(word, letters))
        guess = input("Guess a letter: ").lower()
        if len(guess) != 1:
            print("Please enter one letter.")
            continue
        if guess in letters:
            print("You already tried that letter.")
            continue
        letters.add(guess)
        if guess not in word:
            lives -= 1
            print("Wrong. You have", lives, "lives left.")
        if hide(word, letters) == word:
            print("You win! The word was", word)
            return True
    print("You lose. The word was", word)
    return False


play()
'''
random.seed(0)
letters = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=1000))
texts = {"story": " ".join(story.split()), "speech": " ".join(speech.split()),
         "code": code, "random letters": letters}

def zip_size(data):
    return len(zlib.compress(data, 9))

def lzma_size(data):                # without the long file header, to be fair
    how = [{"id": lzma.FILTER_LZMA2}]
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=how))

for name, text in texts.items():
    data = text.encode()            # one byte per letter
    print(f"{name:15} {len(data):5} bytes   zip {zip_size(data):4}"
          f"   lzma {lzma_size(data):4}")
# %% [see]
# {out:1}
#
# Zip makes the story and the speech about half as big, and the code a little smaller than that. Even the random letters shrink. There are only 26 different letters, so each one needs fewer than 8 bits.
# %% [step] Ask the model for its list of guesses
# Now load the language model. After every token, it gives a score to each of its 49,152 tokens. Sort them, and you get a list of guesses: the best guess first.
#
# We feed the model one token at a time. The `cache` is its memory of the tokens before ([Chapter 12](12-kv-cache.html) opens it up). Without it, the model would have to read the whole text again for every token.
# %% [code]
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only use the model, no training
START = tok.bos_token_id            # a special token: "here a text starts"

def guesses(token, cache):
    # inputs 2 and 3 stay empty (None), input 4 is the cache,
    # and the model adds to the cache by itself
    ids = torch.tensor([[token]])
    scores = model(ids, None, None, cache).logits[0, -1]
    # all token IDs, highest score first. Use .argsort(...) with
    # descending=True and stable=True (equal scores keep their order)
    return scores.argsort(descending=True, stable=True)  #? sort the scores

cache = DynamicCache()              # an empty memory
for token in [START] + tok("The cat sat on the").input_ids:
    order = guesses(token, cache)
for rank in range(5):
    print("guess", rank, "->", tok.decode([order[rank].item()]))
# %% [see]
# These are the first five guesses after "The cat sat on the".
#
# {out:1}
#
# You only need the order. The scores themselves do not matter here.
# %% [step] Keep only the ranks
# Go through the story token by token. Each time, look where the real token is in the list of guesses. This place is its **rank**. Rank 0 means that the first guess was right.
#
# Then show the model the real token, and go on.
# %% [code]
def text_to_ranks(text):
    cache, token, ranks = DynamicCache(), START, []
    for real in tok(text).input_ids:
        order = guesses(token, cache)
        # order == real is True at one place. .nonzero().item() finds it
        rank = (order == real).nonzero().item()  #? the place of the real token
        ranks.append(rank)
        token = real                # the model sees the real token next
    return ranks

ranks = text_to_ranks(texts["story"])
print(ranks[:20])
print(f"first guess right: {np.mean(np.array(ranks) == 0):.0%}")

plt.figure(figsize=(9, 4.4)).add_axes([0, 0, 1, 1]).axis("off")
x, y = 0, 0
for token, rank in zip(tok(texts["story"]).input_ids, ranks):
    word = tok.decode([token])
    if x + len(word) > 84:
        x, y = 0, y + 1
    color = "#d5efe2" if rank == 0 else "#fbeebf" if rank < 10 else "#f3b4b4"
    plt.text(x, -y, word, family="monospace", fontsize=12,
             bbox={"facecolor": color, "edgecolor": "none", "pad": 1.5})
    x += len(word)
plt.xlim(-1, 86)
plt.ylim(-y - 1, 1)
plt.show()
# %% [see]
# {out:1}
#
# {img:1 The story with a color behind every token. Most are green or yellow, a few are red}
#
# Green: the first guess was right. Yellow: rank 1 to 9. Red: rank 10 or more. The first word gets rank 890, because the model had nothing to go on. It also did not expect the ball to land in a lake.
# %% [step] Turn the ranks back into the text
# Now the other direction. You have only the ranks. Run the same model, get the same list, and take the token at that place. Add it to the text and ask again.
#
# This works because both sides ask the model exactly the same questions, in the same order. So they get exactly the same lists.
# %% [code]
def ranks_to_text(ranks):
    cache, token, ids = DynamicCache(), START, []
    for rank in ranks:
        order = guesses(token, cache)
        token = order[rank].item()  #? the token at this place in the list
        ids.append(token)
    return tok.decode(ids)

back = ranks_to_text(ranks)
print(back[:60], "...")
print("exactly the same text:", back == texts["story"])
# %% [see]
# {out:1}
#
# Nothing of the story was stored, only its ranks. And every letter came back.
# %% [step] Save the ranks: a bad surprise
# The ranks hold the whole story. So save them as a list of plain numbers and look at the size. A normal whole number takes 4 bytes.
# %% [code]
plain = np.array(ranks, dtype=np.int32).tobytes()
data = texts["story"].encode()
print("the text itself:       ", len(data), "bytes")
print("the text with zip:     ", zip_size(data), "bytes")
print("ranks as plain numbers:", len(plain), "bytes")

groups = ["0", "1", "2", "3 to 9", "10 to 99", "100 or more"]
place = np.digitize(ranks, [1, 2, 3, 10, 100])      # the group of each rank
plt.figure(figsize=(7, 3))
plt.bar(groups, np.bincount(place, minlength=6), color="#7b5cd6")
plt.title("How often does each rank appear in the story?")
plt.show()
# %% [see]
# {out:1}
#
# As big as the text itself, and twice as big as zip. All that work for nothing?
#
# {img:1 The bar for rank 0 is by far the tallest. Ranks of 100 or more are rare}
#
# Look at the ranks. Half of them are 0, and large ones are rare. But each one takes 4 bytes, and that is 32 bits. A 0 costs as much as an 890.
# %% [step] Short codes for small numbers
# The idea: give common numbers a short code and rare numbers a long one. A rank of 0 should cost 1 bit, not 32.
#
# Here is a simple code that does this. Write rank + 1 in binary, for example `101`. It has 3 digits, so put 2 zeros in front: `00101`. The program that reads the code counts the zeros. Then it knows how long the number is. So you need no commas between the numbers.
# %% [code]
def to_bits(ranks):
    bits = ""
    for rank in ranks:
        number = bin(rank + 1)[2:]          # binary digits, for example "101"
        # zeros in front: one less than the number has digits
        bits += "0" * (len(number) - 1) + number  #? the zeros, then the number
    return bits

def from_bits(bits):
    ranks, i = [], 0
    while "1" in bits[i:]:                  # zeros at the end are only filling
        zeros = bits.index("1", i) - i      # count the zeros
        start = i + zeros                   # here the number starts
        i = start + zeros + 1               # here it ends
        ranks.append(int(bits[start:i], 2) - 1)
    return ranks

for rank in [0, 1, 2, 3, 10, 100]:
    print(f"rank {rank:3} -> {to_bits([rank])}")
bits = to_bits(ranks)
print("same ranks after reading:", from_bits(bits) == ranks)
print("plain numbers:      ", len(plain), "bytes")
print("plain numbers + zip:", zip_size(plain), "bytes")
size = len(bits) / 8  #? 8 bits are one byte
print("short codes:        ", round(size), "bytes")
# %% [see]
# {out:1}
#
# The same ranks, more than ten times smaller. Zip helps with the plain numbers too, but it does not know that small numbers are common. Your code does. It has a name: the Elias gamma code.
# %% [step] The contest
# Put the parts together. `compress` turns a text into bytes, and `decompress` turns the bytes back into the text. Then all four texts race against zip. This runs the model for every token, twice, so it takes a few minutes.
# %% [code]
def compress(text):
    bits = to_bits(text_to_ranks(text))
    return np.packbits([int(b) for b in bits]).tobytes()    # 8 bits, 1 byte

def decompress(data):
    bits = np.unpackbits(np.frombuffer(data, np.uint8))     # 1 byte, 8 bits
    bits = "".join(str(b) for b in bits)
    return ranks_to_text(from_bits(bits))  #? the way back: two of your functions

small, sizes = {}, []
for name, text in texts.items():
    begin = time.time()
    small[name] = compress(text)
    same = decompress(small[name]) == text
    data = text.encode()
    sizes.append([zip_size(data), lzma_size(data), len(small[name])])
    print(f"{name:15} zip {sizes[-1][0]:3}   model {sizes[-1][2]:3}"
          f"   same text: {same}   {time.time() - begin:.0f} seconds")

plt.figure(figsize=(8, 3.8))
colors = ["#5a6b8c", "#c9d1de", "#7b5cd6"]
for k, label in enumerate(["zip", "lzma", "your program"]):
    values = [s[k] for s in sizes]
    bars = plt.bar(np.arange(4) + 0.27 * k, values, 0.25,
                   color=colors[k], label=label)
    plt.bar_label(bars)
plt.xticks(np.arange(4) + 0.27, texts)
plt.ylim(0, 950)
plt.ylabel("bytes (smaller is better)")
plt.title("The same four texts, compressed in three ways")
plt.legend(loc="upper left")
plt.show()

print("The whole speech:")
print(small["speech"].hex()[:64])
print(small["speech"].hex()[64:])
# %% [see]
# {out:1}
#
# All four texts came back exactly. The story and the code are more than five times smaller than with zip. The speech is the big winner. It is famous, so the model has probably read it many times. Now it knows the speech almost by heart.
#
# {img:1 Three bars for each text. Your program needs 93 bytes for the story, 47 for the speech and 57 for the code, but 823 for the random letters}
#
# Look at the last two lines of the output. This is the whole speech, 1,473 letters and signs. Almost every `f` stands for four right guesses in a row.
#
# With random letters there is nothing to guess. There your program is worse than zip.
# %% [step] The loss is a file size
# How much smaller could it get? This chapter has the answer. The loss is the average of −log p, where p is the probability of the real token. Divide it by log(2), and it counts bits ([Chapter 1](01-big-picture.html#why-predicting-the-next-token-is-so-powerful)). On average, no code that uses this model can be shorter than that.
#
# And what is the price? Look at the last line of the output.
# %% [code]
for name, text in texts.items():
    ids = torch.tensor([[START] + tok(text).input_ids])
    loss = model(ids, labels=ids).loss.item()       # average over all tokens
    n = ids.shape[1] - 1                            # so many tokens
    bits = loss / np.log(2) * n  #? the bits for all n tokens together
    print(f"{name:15} your program {len(small[name]):3} bytes"
          f"   limit {bits / 8:3.0f} bytes")

weights = sum(p.numel() for p in model.parameters())
print(f"\nthe model: {weights * 2 / 1e6:.0f} MB")      # 2 bytes per weight
# %% [see]
# {out:1}
#
# For the story you are close to the limit. For the speech you are not. If the model is 99.9% sure, a right guess should cost almost nothing. But your code never uses less than 1 bit per token. A smarter method, the arithmetic coder, gets almost to the limit. You can build it in the [advanced project of Chapter 1](advanced-projects.html#adv-01).
#
# Now the price. Both sides need the same model, and its file is 724 MB. Zip needs no model and is done at once. Your program runs a whole network for every token. So it is not a tool for every day.
#
# It is also fragile. Both sides must get exactly the same lists. Another computer or another version of PyTorch may round a little differently. If two tokens swap their places, the text after them can turn into nonsense.
# %% [play]
# - **Use your own text.** Add an email or a message to `texts`. Which words are red in the picture of step 3? Print `compress(text).hex()` and send it to a friend who has this notebook. `decompress(bytes.fromhex(...))` brings it back.
# - **Change one rank.** Add 1 to `ranks[60]` and call `ranks_to_text(ranks)`. The story starts as before and then goes its own way. In ours, Max "looks for a tree and starts to climb up".
# - **Try another language.** This model has read mostly English. We translated the start of the story to German, and it needed twice as many bytes. How about yours?
# - **Count the zeros.** The speech has long rows of zeros. Do not store them one by one. Store how many zeros come before each other rank, with the same `to_bits`. The whole speech then fits into fewer than 20 bytes.
# - **Make one side fast.** `model(ids).logits` gives the scores for all tokens of a text in one call. Use it in `text_to_ranks`. Do you get the same ranks? And why can `ranks_to_text` not do the same?
# %% [end]
# You did not train anything. You only used guesses that were already there. Good guesses and small files are two sides of the same thing.
#
# Training a language model means making the loss smaller. Now you know another way to say it: the model learns to write the same text in fewer bits.
