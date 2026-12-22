# %% [meta]
# {"slug": "04-odd-one-out", "page": "04-neural-net-toolkit.html", "label": "Chapter 4",
#  "title": "Odd one out: a word game played with vectors",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers` and `matplotlib`, a 720 MB download",
#  "get": "a program that finds the word that does not belong, and a map of 40 words"}
# %% [intro]
# Cat, dog, horse, banana. Which word does not belong? You know it at once. Can a program know it too, with nothing but dot products?
#
# You take the embedding table out of a real language model and play this game with it. At the end you draw a map of its words.
#
# {img:2 Six rounds of the game, each with four bars. The orange bar is the word the program picks}
# %% [step] Look up a word
# SmolLM2-360M is a small open model. Its embedding table has one row for each of its 49,152 tokens. We only need this table, not the rest of the model.
#
# Most words in a text have a space in front, so we look up `" cat"` and not `"cat"`. Then compare two words with a dot product. Which pair do you expect to score highest?
# %% [code]
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
table = model.get_input_embeddings().weight.detach()
print("table:", table.shape)

def vec(word):
    ids = tok(" " + word).input_ids     # a list of token IDs, mostly just one
    rows = table[ids]  #? take these rows out of the table
    return rows.mean(dim=0)             # more than one token? average them

def dot(a, b):
    return (a * b).sum()  #? multiply number by number, then add up

print("one word:", vec("cat").shape)
for word in ["kitten", "dog", "chair", "Monday"]:
    print("cat ·", word, "=", round(dot(vec("cat"), vec(word)).item(), 2))
# %% [see]
# Each word is a list of 960 numbers. Kitten and dog score much higher than chair and Monday. Nobody told the table what an animal is. It learned this from text.
#
# {out:1}
# %% [step] Search the whole table
# Now compare one word with all 49,152 rows at once. You do not need a loop. A matrix times a vector is one dot product per row.
# %% [code]
def closest(word, n=7):
    scores = table @ vec(word)  #? one score per row, with a single @
    best = scores.topk(n).indices.tolist()
    return ", ".join(tok.decode([i]).replace(" ", "␣") for i in best)

for word in ["cat", "guitar", "pizza"]:
    print(word, "->", closest(word))
# %% [see]
# Cat looks perfect. (␣ marks a space. The table has a row for each way to write the word.) But look at pizza. The best match for pizza is firehose, and pizza itself is only second.
#
# {out:1}
# %% [step] Find out what went wrong
# A dot product grows for two reasons: the arrows point the same way, or the arrows are long. Is firehose a good match, or is it only long?
#
# Compute the length of every row. The formula is in the chapter: | a | = √(a · a).
# %% [code]
length = (table ** 2).sum(dim=1).sqrt()  #? square, add up each row, root
longest = length.topk(6).indices.tolist()
print("longest rows:", [tok.decode([i]) for i in longest])

scores = table @ vec("pizza")
plt.figure(figsize=(7, 4.2))
plt.scatter(length, scores, s=2, color="#5a6b8c", alpha=0.25)
for word in [" pizza", " sushi", " pasta", "firehose", "KeyNot"]:
    i = tok(word).input_ids[0]
    color = "#2f9e6e" if word[0] == " " else "#d64545"
    plt.scatter(length[i], scores[i], s=40, color=color)
    plt.text(length[i] + 0.08, scores[i], word.strip(), color=color)
plt.xlabel("length of the vector")
plt.xlim(2, 8.2)
plt.ylabel("dot product with pizza")
plt.title("Long vectors get high scores")
plt.show()
# %% [see]
# The longest rows are odd pieces of words and code, such as `uggage` from "luggage". They have nothing to do with pizza.
#
# {out:1}
#
# Each dot is one token. The cloud rises to the right: the longer the vector, the higher the score. Sushi and pasta stand out above the cloud, but the long rows still beat them.
#
# {img:1 A cloud of dots that rises to the right. Pizza, sushi and pasta sit above it on the left, firehose and KeyNot at the far right}
# %% [step] Divide by the length
# The fix is one line. Divide every row by its own length. Now all arrows have length 1, and only the direction counts. This is normalization, and the dot product of two such arrows is the cosine similarity.
# %% [code]
words = ["pizza", "guitar", "kitten"]
before = [closest(w) for w in words]

norm = table.norm(dim=1, keepdim=True)    # the same lengths, as a column
table = table / norm  #? make every row length 1

for word, old in zip(words, before):
    print(word)
    print("   before:", old)
    print("   after: ", closest(word))
# %% [see]
# Firehose is gone. Pizza now sits next to sushi, steak and burgers. Guitar finds piano and violin, and kitten finds puppy. The meaning was in the table all the time. It was hidden behind the lengths.
#
# {out:1}
# %% [step] Play the game
# Compare each of the four words with the other three. The word with the lowest average fits worst.
#
# Then use softmax to turn the four averages into shares that add up to 1. The averages are close together, and softmax only looks at the gaps. So we multiply by 20 first, to make the gaps bigger.
# %% [code]
def odd_one_out(words):
    W = torch.stack([vec(w) for w in words])      # 4 rows, one per word
    S = W @ W.T  #? every word with every word, 4 x 4 scores
    fit = (S.sum(dim=1) - S.diag()) / 3     # average with the other three
    z = -20 * fit                           # a bad fit gives a high score
    return torch.exp(z) / torch.exp(z).sum()  #? softmax of z

rounds = ["cat dog horse banana", "red blue green Monday",
          "apple banana orange car", "Paris London Berlin guitar",
          "Google Apple Microsoft banana", "lion wolf bear trumpet"]
fig, axes = plt.subplots(2, 3, figsize=(10, 4.8))
for ax, text in zip(axes.flat, rounds):
    words = text.split()
    p = odd_one_out(words)
    pick = p.argmax().item()
    colors = ["#e8833a" if i == pick else "#c9d1de" for i in range(4)]
    ax.bar(words, p, color=colors)
    ax.set_ylim(0, 1)
    ax.set_title("odd one: " + words[pick])
plt.tight_layout()
plt.show()

print("bear ->", closest("bear", 9))
# %% [see]
# Five rounds go well. In the last one it picks bear and not trumpet.
#
# {img:1 Six bar charts. The program picks banana, Monday, car, guitar, banana and bear}
#
# The neighbors of bear give a hint: bearing, bore, borne. To bear is also a verb. The table has only one row for the animal and the verb, and it knows nothing about the other words in the round.
#
# {out:1}
#
# Do not read the bars as real chances. We chose the 20. With a 1, all bars would be much closer to a quarter. They only show how clearly a word stands out.
# %% [step] Draw the map
# You cannot draw 960 dimensions. So look for the two directions in which our 40 words differ most. This is called PCA. The function `svd` finds the directions and puts them in the first two rows of `Vt` ([Primer 2](p2-vectors-and-matrices.html) has more).
#
# The place of a word on the map is then two numbers. How do you read how much of a direction a vector contains?
# %% [code]
groups = {
    "cities": "Paris London Berlin Madrid Rome Tokyo Vienna Moscow",
    "music": "guitar piano violin drum trumpet flute concert orchestra",
    "colors": "red blue green yellow purple pink brown white",
    "body": "hand foot arm leg nose ear mouth knee",
    "sports": "football tennis golf hockey soccer baseball basketball rugby"}
colors = ["#2f6fde", "#7b5cd6", "#e8833a", "#1aa3a3", "#d64545"]

X = torch.stack([vec(w) for g in groups.values() for w in g.split()])
X = X - X.mean(dim=0)               # move the middle of the words to zero
U, s, Vt = torch.linalg.svd(X, full_matrices=False)
xy = X @ Vt[:2].T  #? X times the first two rows of Vt, turned by .T

plt.figure(figsize=(8.5, 7))
for k, (group, text) in enumerate(groups.items()):
    dots = xy[8 * k : 8 * k + 8]            # 8 words per group
    plt.scatter(dots[:, 0], dots[:, 1], color=colors[k], label=group)
    for word, (x, y) in zip(text.split(), dots.tolist()):
        plt.text(x + 0.012, y, word, color=colors[k], va="center")
plt.legend()
plt.title("40 words on a map")
plt.axis("off")
plt.show()
# %% [see]
# Five islands. The program never saw the group names. We only used them to color the dots.
#
# {img:1 A map of 40 words. Cities, music, colors, body parts and sports each form their own island}
# %% [play]
# - **Play your own rounds.** Change the words in `rounds`. Use your hobby, your food, your city.
# - **Beat it.** Find a round that is easy for you and that the program gets wrong. Words with two meanings are a good start.
# - **Break a word.** Try `closest("sofa")`. Then look at `tok(" sofa").input_ids`. What happened to the sofa?
# - **Do math with words.** Search the table with `vec("puppy") - vec("dog") + vec("cat")`. Then try king, man and woman.
# - **Add an island.** Put a sixth group of 8 words and a sixth color on the map. Try animals, food or feelings. Which islands move together?
# %% [end]
# You found meaning in a table of numbers, with a dot product and one division. The full model uses the same tools. It normalizes its vectors again and again. At the end it compares its final vector with every row of this same table, and softmax turns the scores into chances for the next token.
