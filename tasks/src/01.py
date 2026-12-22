# %% [meta]
# {"slug": "01-story-dice", "page": "01-big-picture.html", "label": "Chapter 1",
#  "title": "You are the dice: write a story with a language model",
#  "time": "about 45 minutes", "needs": "a laptop with 8 GB of memory, `torch`, `transformers` and `matplotlib`, and one download of about 720 MB",
#  "get": "a tiny story by you and a language model, painted by how likely each word was"}
# %% [intro]
# A language model never writes a story on its own. It only says how likely each next word is. Something else has to choose. Today that is you.
#
# You write the generation loop from this chapter and let it choose in three ways: always the top word, by chance, and by hand. At the end you paint the story. Green words were likely, red words were a surprise.
#
# {img:4 A short story about a cat and a clock. Every word has a color between red and green}
# %% [step] Call the function once
# This loads SmolLM2-360M, a small base model that runs on a normal laptop. The first run downloads about 720 MB. After that it comes from your disk.
#
# `next_probs` is the function f from this chapter: token IDs go in, probabilities come out. Before you run it, guess the two printed numbers. How many probabilities are there, and what is their sum?
# %% [code]
import random
import textwrap
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)

def next_probs(ids):
    with torch.no_grad():                         # we only use the model
        scores = model(torch.tensor([ids])).logits[0, -1]
    return scores.softmax(dim=0)                  # scores to probabilities

start = tok("The cat sat on the").input_ids       # text to token IDs
probs = next_probs(start)
print(start)
print(len(probs), "probabilities, sum", round(probs.sum().item(), 3))
# %% [see]
# {out:1}
#
# Five tokens go in. One probability comes out for every token this model knows, and together they add up to 1. You may also see progress bars or a warning about `IProgress`. Both are fine.
# %% [step] Look at the five best guesses
# Nobody can read 49,152 numbers. So draw only the five largest. `topk(5)` finds them, and `tok.decode` turns an ID back into text.
#
# What would you write after "The cat sat on the"? Think of a word first, then run the cell.
# %% [code]
def best_five(probs):
    top = probs.topk(5)
    return top.indices.tolist(), top.values.tolist()

def word(i):                                      # ID to text
    return tok.decode(i).replace("\n", "↵")       # ↵ is a new line

five, chances = best_five(probs)
words = [word(i) for i in five]

plt.figure(figsize=(6, 2.6))
plt.barh(words[::-1], [100 * c for c in chances[::-1]], color="#e5b62b")
plt.xlabel("probability in %")
plt.title("The cat sat on the ...")
plt.tight_layout()
plt.show()
# %% [see]
# {img:1 Bar chart with table, floor, mat, bed and ground, all between 3 and 5 percent}
#
# The model is not sure at all. Even its best guess, "table", gets only about 5%. Is your word there?
# %% [step] Write the loop
# One call gives one word. (A token is often a whole word, so we say "word" here.) A story needs the loop from this chapter: predict, choose, append, repeat.
#
# The loop does not care how the choice is made. It gets a function `choose` for that. The first one is simple: always take the top word. `argmax()` finds the place of the largest number, and `.item()` turns the result into a normal Python number.
# %% [code]
def top_word(probs):
    return probs.argmax().item()  #? the ID with the largest probability

def write(choose, n=30):
    ids = start
    for step in range(n):
        probs = next_probs(ids)  #? 1. predict: call the model on ids
        next_id = choose(probs)  #? 2. choose one ID
        ids = ids + [next_id]  #? 3. append it: ids + a list with one item
    return ids

def show(ids):
    print(textwrap.fill(tok.decode(ids), 76))

boring = write(top_word)
show(boring)
# %% [see]
# {out:1}
#
# It works, and it is a terrible story. The model took the most likely word every time, and now it is stuck in a circle. Each "the cat sat on the table" makes the next one even more likely.
# %% [step] Let chance pick
# The fix is one idea: do not always take the top word. Throw dice. But the dice are not fair. A word with 20% should win twice as often as a word with 10%.
#
# `random.choices(things, weights=...)` does exactly that. It returns a list, so take item `[0]`.
# %% [code]
def dice(probs):
    five, chances = best_five(probs)
    return random.choices(five, weights=chances)[0]  #? things? weights?

for seed in [0, 1, 2]:
    random.seed(seed)
    lucky = write(dice)
    show(lucky)
    print()
# %% [see]
# {out:1}
#
# Same model, same start. Only the way to choose changed, and now you get three different stories. They do not always make sense, but they move.
# %% [step] Now you are the dice
# This time you choose. At every step you see the five best guesses, and you pick one, from 1 to 5.
#
# Our picks are in a list, so the notebook runs without typing. Run it once like this. Then change some numbers and see where the story goes.
# %% [code]
picks = [4, 2, 1, 1, 1, 1, 1, 4, 5, 1, 1, 1, 1, 1, 1,
         1, 1, 5, 1, 1, 1, 1, 3, 3, 1, 4, 2, 1, 1, 1]

ids = start
for pick in picks:
    five, chances = best_five(next_probs(ids))
    menu = [f"{n}:{word(i)}" for n, i in enumerate(five, 1)]
    print("  ".join(menu), end="  -> ")
    # pick = int(input("your pick, 1 to 5: "))
    print(pick)
    ids = ids + [five[pick - 1]]  #? append your pick. Lists count from 0

mine = ids
print()
show(mine)
# %% [see]
# One menu for every step, and then the whole story. Here are the first steps and the end:
#
# {out:1-9}
#
# {out:32-33}
#
# The model offered every word, but the story is yours. Most picks here are a simple 1. A few brave picks, like 4 and 5, decide where it goes.
#
# Some guesses are only the start of a word, like `pur` for "purred". That is because the model works with tokens. The sign ↵ is a new line.
# %% [step] Paint the story
# How likely was each word? Walk through the finished text. At every place, show the model only the words before it. Then look up the probability of the word that really came next.
#
# You write the lookup. The drawing code is given.
# %% [code]
def how_likely(ids):
    chances = []
    for i in range(1, len(ids)):
        probs = next_probs(ids[:i])               # only the words before
        chance = probs[ids[i]]  #? the probability of the ID at place i
        chances.append(float(chance))
    return chances

def paint(ids, title):
    chances = how_likely(ids)
    # the square root makes small chances easier to tell apart
    colors = ["lightgrey"] + [plt.cm.RdYlGn(c ** 0.5) for c in chances]
    plt.figure(figsize=(7.2, 1.9))
    x, line = 0, 0
    for i, color in zip(ids, colors):
        text = word(i)
        if x + len(text) > 60:
            x, line = 0, line + 1
        plt.barh(-line, len(text), left=x, color=color, alpha=0.7)
        plt.text(x, -line, text, family="monospace", va="center")
        x += len(text)
    average = sum(chances) / len(chances)
    plt.title(f"{title}: {average:.0%} on average")
    plt.xlim(0, 60)
    plt.axis("off")
    plt.show()

paint(boring, "always the top word")
paint(lucky, "chance picks")
paint(mine, "you pick")
# %% [see]
# Red means unlikely, green means likely. The first word is grey, because nothing comes before it.
#
# {img:1 The boring story. It starts red and orange and turns more and more green}
#
# {img:2 The dice story, a mix of red, orange, yellow and green}
#
# {img:3 The story picked by hand, also a mix of all colors}
#
# The first story gets greener with every round. The model becomes more and more sure, and the text becomes more and more boring. So the most likely text is not the best text. A good story needs some red.
# %% [play]
# - **Really play.** In step 5, remove the `#` in front of `pick = int(input(...))`. Now the notebook waits for you at every step.
# - **Paint your own words.** Try `paint(tok("I had soup for lunch today").input_ids, "me")` with a sentence of yours. Then try a famous line. Which one surprises the model more?
# - **Start somewhere else.** Change the text in `start`, for example to the first line of an email or a recipe.
# - **Play with a friend.** Take turns to pick. One of you wants a happy end, the other a sad one.
# - **Wilder dice.** In `best_five`, change 5 to 5000 and run step 4 again. Now rare words can win too. Is it better or worse?
# %% [end]
# You wrote the loop that runs inside every chatbot. The model gives probabilities, and a tiny piece of code makes the choice. [Chapter 14](14-sampling.html) shows better dice.
#
# The lookup in the last step matters too. Training asks the same question, trillions of times: how likely did the model find the word that really came next? Then it moves the weights a little, so that the answer goes up.
