# %% [meta]
# {"slug": "03-xray", "page": "03-tokens.html", "label": "Chapter 3",
#  "title": "X-ray glasses: see text the way a model sees it",
#  "time": "about 45 minutes", "needs": "any laptop, `matplotlib`, and `transformers` for the last step",
#  "get": "your own tiny tokenizer, and a picture of any sentence cut into tokens"}
# %% [intro]
# You read words. A model reads tokens. In this task you build a pair of glasses that shows the difference: every token becomes a colored block.
#
# The glasses need a tokenizer, so you train one yourself, with the BPE method from this chapter. Then you point the glasses at another language, and something breaks.
#
# {img:4 The same sentence in English and Spanish, cut into colored blocks by two tokenizers}
# %% [step] Put on the glasses
# A tokenizer learns from text, so we need some. Here is a short story, written for this task.
#
# The function `chunks` cuts text into words. A space belongs to the word after it, as in the chapter. The function `show` draws one block per token. The colors only help you see the borders. At first, every letter is its own block.
# %% [code]
import re
from collections import Counter
import matplotlib.pyplot as plt

english = """
Anna lives in a small house by the sea. She lives there with her brother Tom
and a grey cat. The cat is old, but it is still a very good cat. Every morning
Anna opens the window and looks at the sea. Some days the sea is blue and
quiet. Some days it is grey and loud, and the wind plays with the door.
In the morning Tom makes bread. The house smells of warm bread, and the cat
comes into the kitchen. The cat wants milk. Anna gives the cat a little milk,
and the cat sleeps under the table all morning. After breakfast Anna and Tom
walk to the market. The market is in the old town, near the church. They buy
apples, fish and cheese. The man with the fish knows the cat. He always gives
Anna a small fish for the cat. "How is my old friend?" he asks. "He is
sleeping," says Anna. "He is always sleeping."
In the afternoon it rains. Tom reads a book, and Anna writes a letter to her
mother. Her mother works in the big city, far from the sea. Anna writes about
the house, the bread, the market and the cat. She writes about the rain and
the wind. Then she puts the letter on the table, next to the window.
But the window is open. The wind comes into the house, and the letter flies
out of the window. Anna runs to the door. Tom runs to the garden. The letter
is not in the garden, and it is not in the street. "The wind has my letter,"
says Anna. "Now the sea will read it."
In the evening the rain stops. Anna and Tom sit at the table and eat fish and
bread. Then they hear a small sound at the door. It is the cat. The cat is
wet, and it has the letter. Anna laughs, and Tom gives the cat the best fish.
The next morning they walk to the town and send the letter to the big city.
The cat sleeps in the sun, in front of the house, and the sea is blue again.
"""

def chunks(text):
    return re.findall(r" ?\w+| ?[^\w\s]|\s", text.replace("\n", " "))

colors = ["#e5b62b", "#7b5cd6", "#2f6fde", "#e8833a", "#2f9e6e"]

def show(rows):
    plt.figure(figsize=(10, 0.5 * len(rows)))
    for y, (name, tokens) in enumerate(rows):
        x = 0
        plt.text(-1, y, name, ha="right", va="center")
        for i, token in enumerate(tokens):
            plt.barh(y, len(token) - 0.12, left=x + 0.06, height=0.75,
                     color=colors[i % 5], alpha=0.45)
            for k, letter in enumerate(token):
                plt.text(x + k + 0.5, y, letter, ha="center", va="center")
            x += len(token)
        plt.text(x + 1, y, f"{len(tokens)} tokens", va="center", weight="bold")
    plt.xlim(-14, 64)
    plt.ylim(len(rows) - 0.5, -0.5)
    plt.axis("off")
    plt.show()

sentence = "The small cat sleeps in the kitchen all morning."
print(chunks(sentence))
show([("letters", list(sentence))])
# %% [see]
# This is what a tokenizer sees before it has learned anything.
#
# {out:1}
#
# {img:1 The sentence with one colored block per letter}
# %% [step] Glue the first pair
# Now one round of BPE. Count all pairs of neighbors in the story. Find the most common pair. Glue it.
#
# Before you run it, guess: which two letters stand next to each other most often?
# %% [code]
words = Counter(chunks(english))         # each word, and how often it appears
split = {w: list(w) for w in words}      # each word, cut into letters

def count_pairs(words, split):
    pairs = Counter()
    for w, count in words.items():
        for pair in zip(split[w], split[w][1:]):       # all neighbors in w
            pairs[pair] += count  #? how much does a word count?
    return pairs

def merge(pieces, pair):
    out = []
    for p in pieces:
        if out and (out[-1], p) == pair:
            out[-1] = out[-1] + p  #? glue p to the end of the last piece
        else:
            out.append(p)
    return out

pairs = count_pairs(words, split)
best = max(pairs, key=pairs.get)  #? the pair with the highest count

for pair, count in pairs.most_common(4):
    print(pair, count)
print(list(" then"), "->", merge(list(" then"), best))
# %% [see]
# `h` and `e` win. They are neighbors in *the*, *she*, *her* and *they*. The last line shows your first rule at work.
#
# {out:1}
# %% [step] Repeat, and watch the blocks grow
# One merge is one rule. A tokenizer is just a list of such rules, in order. So repeat the round 300 times and keep the rules.
#
# To cut new text, start from letters and replay the rules, the earliest first. Our test sentence is not in the story, but its words are.
# %% [code]
def train(text, n_merges):
    words = Counter(chunks(text))
    split = {w: list(w) for w in words}
    rules = []
    for _ in range(n_merges):
        pairs = count_pairs(words, split)
        if not pairs: break                  # every word is one piece
        best = max(pairs, key=pairs.get)
        rules.append(best)
        split = {w: merge(s, best) for w, s in split.items()}
    return rules

def encode(text, rules):
    tokens = []
    for w in chunks(text):
        pieces = list(w)
        for rule in rules:                   # the earliest rule first
            pieces = merge(pieces, rule)  #? one rule, one function from step 2
        tokens += pieces
    return tokens

rules = train(english, 300)
show([(f"{n} merges", encode(sentence, rules[:n]))
      for n in (0, 20, 50, 100, 200, 300)])
# %% [see]
# After 20 merges, ` the` and ` cat` are already whole. After 300, every word is one block. The same sentence went from 48 tokens to 10.
#
# {img:1 Six rows. The blocks grow from single letters to whole words}
# %% [step] Look at another language
# Your tokenizer works well. Now give it the same sentence in Spanish. Guess first: how many tokens will it need?
# %% [code]
spanish_sentence = "El gato pequeño duerme en la cocina toda la mañana."

crumbs = encode(spanish_sentence, rules)  #? which function, which rules?
show([("English", encode(sentence, rules)), ("Spanish", crumbs)])
# %% [see]
# Crumbs. The two sentences mean the same and are almost equally long. But Spanish costs 36 tokens, and English costs 10.
#
# With a real LLM, you would pay more, wait longer, and fit less text into the model.
#
# {img:1 The English sentence in big blocks, the Spanish sentence in tiny blocks}
# %% [step] Learn from both
# Nothing is wrong with Spanish. Your tokenizer has just never seen it. Here is the same story in Spanish.
#
# Train a second tokenizer on both stories together. Keep the number of merges at 300, so that the comparison is fair.
# %% [code]
spanish = """
Ana vive en una casa pequeña junto al mar. Vive allí con su hermano Tomás y
un gato gris. El gato es viejo, pero todavía es un gato muy bueno. Cada mañana
Ana abre la ventana y mira el mar. Algunos días el mar es azul y tranquilo.
Algunos días es gris y ruidoso, y el viento juega con la puerta.
Por la mañana Tomás hace pan. La casa huele a pan caliente, y el gato entra en
la cocina. El gato quiere leche. Ana le da al gato un poco de leche, y el gato
duerme debajo de la mesa toda la mañana. Después del desayuno Ana y Tomás van
al mercado. El mercado está en el pueblo viejo, cerca de la iglesia. Compran
manzanas, pescado y queso. El hombre del pescado conoce al gato. Siempre le da
a Ana un pescado pequeño para el gato. "¿Cómo está mi viejo amigo?", pregunta.
"Está durmiendo", dice Ana. "Siempre está durmiendo."
Por la tarde llueve. Tomás lee un libro, y Ana escribe una carta a su madre.
Su madre trabaja en la gran ciudad, lejos del mar. Ana escribe sobre la casa,
el pan, el mercado y el gato. Escribe sobre la lluvia y el viento. Luego pone
la carta en la mesa, al lado de la ventana.
Pero la ventana está abierta. El viento entra en la casa, y la carta sale
volando por la ventana. Ana corre a la puerta. Tomás corre al jardín. La carta
no está en el jardín, y no está en la calle. "El viento tiene mi carta", dice
Ana. "Ahora el mar la va a leer."
Por la noche deja de llover. Ana y Tomás se sientan a la mesa y comen pescado
y pan. Entonces oyen un ruido pequeño en la puerta. Es el gato. El gato está
mojado, y tiene la carta. Ana se ríe, y Tomás le da al gato el mejor pescado.
A la mañana siguiente van al pueblo y mandan la carta a la gran ciudad.
El gato duerme al sol, delante de la casa, y el mar es azul otra vez.
"""

both = train(english + spanish, 300)  #? train on the two stories together

show([("English rules", encode(sentence, rules)),
      ("", encode(spanish_sentence, rules)),
      ("mixed rules", encode(sentence, both)),
      ("", encode(spanish_sentence, both))])
# %% [see]
# The Spanish sentence drops from 36 tokens to 16. English pays a little for it: 14 tokens instead of 10. The two languages now share the same 300 rules.
#
# {img:1 With mixed rules, both sentences are cut into large blocks}
# %% [step] Compare with a real tokenizer
# SmolLM2 is a small open LLM. Its tokenizer has 49,152 tokens. This cell downloads only the tokenizer files, a few MB, not the model.
# %% [code]
from transformers import AutoTokenizer

real = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")

def real_tokens(text):
    return [real.decode([i]) for i in real(text).input_ids]

show([("SmolLM2", real_tokens(sentence)),
      ("", real_tokens(spanish_sentence))])
# %% [see]
# English costs 11 tokens, almost the same as with your tiny tokenizer. Spanish costs 20. SmolLM2 was made mainly for English, and you can see it in the blocks: `pequeño` is still cut into three pieces.
#
# {img:1 SmolLM2 cuts the English sentence into words and the Spanish sentence into smaller pieces}
# %% [play]
# - **X-ray your own words.** Change `sentence` to something you would write, with your name in it. Keep it under 55 letters, so that it fits in the picture.
# - **Find strange cuts.** Give the real tokenizer `strawberry`, and then the same word with a space in front. Then try a year and an emoji. The sign `�` means that a block holds only a part of a character.
# - **Pay English back.** With 300 mixed rules, the English sentence costs 14 tokens. How many rules do you need until it is back at 10?
# - **Teach it your language.** Replace the Spanish story with 20 lines in another language, or with your own emails. Which words become one block first?
# - **Make a movie.** Save one picture after every merge and watch the blocks grow.
# %% [end]
# You just built the method behind the tokenizers of GPT-4 and Llama 3. They start from bytes instead of letters, and they learn from far more text. But the rule is the same: what is common in the training text becomes cheap.
