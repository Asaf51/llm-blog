# %% [meta]
# {"slug": "p1-two-languages", "page": "p1-machine-learning.html", "label": "Primer 1",
#  "title": "Teach a program to tell two languages apart",
#  "time": "about 45 minutes", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a language detector you trained yourself"}
# %% [intro]
# Can a program tell English from Spanish if it only looks at letters? It knows no words and no grammar. You will build such a detector with the logistic regression from this chapter.
#
# Then you type a sentence, and every letter votes: blue bars for English, orange bars for Spanish.
#
# {img:4 The sentence "please close the door when you leave". Each letter has a blue bar or an orange bar}
# %% [step] Words in, numbers out
# Here are 120 everyday words per language. No word is in both lists, and we picked Spanish words without accents. The code hides 40 words per language. The model never trains on them. They are your validation set.
#
# A model needs numbers, not words. So count the letters: how many a, how many b, and so on. That gives 26 numbers per word.
# %% [code]
import numpy as np
import matplotlib.pyplot as plt

english = """the and you that with this have from they what house water friend
night light street window kitchen bread milk cheese apple green yellow white
black small great young old happy hungry morning week month summer winter
spring school teacher book write read speak listen walk run sleep eat drink
buy sell open close mother father brother sister woman king world city river
mountain sky fish horse dog tree flower rain snow wind fire earth hand head
heart mouth always never often here where who why much many today tomorrow
yesterday thing word money work door table chair game story song dance dream
think know want give find help play start stop bring wait long short clean
dirty sweet heavy""".split()

spanish = """los las una por para pero como este esta ellos casa agua amigo
noche luz calle ventana cocina leche queso manzana verde amarillo blanco negro
grande joven viejo feliz hambre semana mes verano invierno primavera escuela
maestro libro escribir leer hablar escuchar caminar correr dormir comer beber
comprar vender abrir cerrar madre padre hermano hermana mujer rey mundo ciudad
monte cielo pez caballo perro gato flor lluvia nieve viento fuego tierra mano
cabeza ojo boca siempre nunca ahora donde quien porque mucho muchos hoy ayer
cosa palabra dinero trabajo puerta mesa silla juego cuento cantar bailar
pensar saber querer dar encontrar ayudar jugar empezar parar traer esperar
dejar largo corto limpio sucio nuevo dulce pesado fuerte alto bajo hombre
gente""".split()

r = np.random.default_rng(0)
r.shuffle(english)
r.shuffle(spanish)
train_words = english[:80] + spanish[:80]
val_words = english[80:] + spanish[80:]      # hidden from training
y_train = np.array([0] * 80 + [1] * 80)      # 0 = English, 1 = Spanish
y_val = np.array([0] * 40 + [1] * 40)

def counts(texts, pieces):
    rows = []
    for text in texts:
        row = [text.count(p) for p in pieces]  #? text.count(p) for every p
        rows.append(row)
    return np.array(rows)

abc = list("abcdefghijklmnopqrstuvwxyz")
print(len(train_words), "training words,", len(val_words), "validation words")
print("banana ->", counts(["banana"], abc)[0])
# %% [see]
# The word "banana" is now 26 numbers: three times a, one b, two n.
#
# {out:1-3}
# %% [step] Make a guess
# Every letter gets one weight. A positive weight is a vote for Spanish, a negative weight is a vote for English. Add up the votes, and you have the score. In the code, `X @ w` does this for all words at once ([Primer 2](p2-vectors-and-matrices.html) explains the `@`).
#
# Then turn the score into a probability, as in this chapter. We leave out the extra number b, so that only letters can vote.
# %% [code]
def guess(X, w):
    score = X @ w             # each count x its weight, all added up
    return 1 / (1 + np.exp(-score))  #? the sigmoid. np.exp(x) is e to the x

w = np.zeros(26)              # one weight per letter, all 0 for now
for word in ["water", "agua"]:
    print(word, guess(counts([word], abc), w)[0])
# %% [see]
# All weights are 0, so every word gets 0.5. The model has no idea yet.
#
# {out:1-2}
# %% [step] Learn from mistakes
# Now gradient descent finds the 26 weights. For the log loss, the slope of a weight is simple. Take the error (guess minus label), multiply it by the count of that letter, and average over all words. The line with `slopes` does this for every letter.
#
# You write the step itself. Which way is downhill?
# %% [code]
def train(X, y, steps=2000, lr=0.5):
    w = np.zeros(X.shape[1])
    for t in range(steps):
        error = guess(X, w) - y
        slopes = X.T @ error / len(y)    # one slope per weight
        w -= lr * slopes  #? one step downhill. lr is the learning rate
    return w

def accuracy(X, y, w):
    says_spanish = guess(X, w) > 0.5  #? True if the guess is above one half
    return np.mean(says_spanish == y)

X_train, X_val = counts(train_words, abc), counts(val_words, abc)
for steps in [0, 10, 100, 2000]:
    w = train(X_train, y_train, steps)
    print(steps, "steps, right on training words:",
          f"{accuracy(X_train, y_train, w):.0%}")
print("Right on new words:", f"{accuracy(X_val, y_val, w):.0%}")

wrong = (guess(X_val, w) > 0.5) != y_val
print("Some mistakes:", *np.array(val_words)[wrong][1::2])  # every 2nd one
# %% [see]
# It learns! But look at the new words, the ones you hid. It gets about 1 in 4 of them wrong. It thinks that "door" is Spanish.
#
# {out:1-6}
# %% [step] Look inside
# This model is so small that you can read it. Before you run the cell, guess: which letter is the strongest sign of English?
# %% [code]
def draw(letters, votes, title):
    colors = np.where(np.array(votes) > 0, "#e8833a", "#2f6fde")
    plt.figure(figsize=(8, 2.6))
    plt.bar(range(len(letters)), votes, color=colors)
    plt.xticks(range(len(letters)), letters)
    plt.axhline(0, color="#5a6b8c", lw=1)
    plt.ylabel("English | Spanish")
    plt.title(title)
    plt.show()

order = np.argsort(w)         # from most English to most Spanish
draw([abc[i] for i in order], w[order], "What each letter votes for")
# %% [see]
# The letters w, k and h vote for English. The letters o, z and j vote for Spanish. Nobody told the model this. It found it in 160 words.
#
# Now you also see why "door" goes wrong: it has the letter o twice.
#
# {img:1 The 26 letters, sorted from most English (w, k, h) to most Spanish (j, z, o)}
# %% [step] A trap: bigger pieces
# Maybe single letters are too simple. Let the model also try pairs like "th", or triples like "the". More pieces means more weights, so more freedom. The training stays the same.
#
# Is a bigger model better? Check it on both kinds of words.
# %% [code]
def cut(words, n):            # all pieces of n letters in these words
    found = {word[i:i+n] for word in words for i in range(len(word) - n + 1)}
    return sorted(found)

old, new = [], []
for n in [1, 2, 3]:
    pieces = cut(train_words, n)
    X = counts(train_words, pieces)
    w_n = train(X, y_train)
    on_old = accuracy(X, y_train, w_n)
    X_new = counts(val_words, pieces)
    on_new = accuracy(X_new, y_val, w_n)  #? the same, for the new words
    print(f"{len(pieces)} weights: training {on_old:.0%}, new {on_new:.0%}")
    old.append(on_old)
    new.append(on_new)

plt.figure(figsize=(6, 3))
plt.plot(old, "o-", color="#2f9e6e", label="training words")
plt.plot(new, "o-", color="#d64545", label="new words")
plt.xticks([0, 1, 2], ["single letters", "pairs", "triples"])
plt.ylim(0.45, 1.05)
plt.ylabel("share of right answers")
plt.legend()
plt.show()
# %% [see]
# On the training words, pairs and triples look perfect. On the new words, pairs do not help at all, and triples make it worse.
#
# {out:1}
#
# {img:1 The green line for training words goes up to 1.0. The red line for new words stays flat and then falls}
#
# (There are 25 letters and not 26, because no training word has an x.)
#
# The bigger models learned the training words by heart, like the student with last year's exam. This is overfitting. Only the hidden words show it.
# %% [step] What really helps: more to read
# Go back to single letters. The model is not bad, but one short word gives it very few votes. So give it more to read. Take several new words of one language and put them in a row.
#
# We do not train again. The 26 weights stay the same.
# %% [code]
for k in [1, 2, 3, 5, 8, 12]:
    texts = []
    for i in range(1000):     # k new words from one language, glued together
        texts.append(" ".join(r.choice(val_words[:40], k, replace=False)))
        texts.append(" ".join(r.choice(val_words[40:], k, replace=False)))
    y = np.array([0, 1] * 1000)
    print(f"{k:2} words: {accuracy(counts(texts, abc), y, w):.1%} right")
# %% [see]
# {out:1}
#
# Same model, same weights, only a longer text. With one word it is often wrong. With 12 words it is almost never wrong. In one word, a few odd letters can win the vote. In a long text, that is rare.
#
# Now see it with your own eyes. The next cell draws every vote. Type your own sentence in it.
# %% [code]
def ask(text):
    text = text.lower()
    p = guess(counts([text], abc), w)[0]
    votes = [w[abc.index(c)] if c in abc else 0 for c in text]
    draw(list(text), votes, f"{1 - p:.1%} English, {p:.1%} Spanish")

ask("door")
ask("please close the door when you leave")
mine = "nadamos en el lago toda la tarde"  #? your own sentence, in quotes
ask(mine)
# %% [see]
# Alone, "door" looks Spanish. In a sentence, the other letters win.
#
# {img:1 The four letters of door. Three of them vote for Spanish}
#
# {img:2 The votes of the sentence please close the door when you leave. The blue bars for w, h and y are long}
#
# Our own sentence is Spanish. It means "we swam in the lake all afternoon".
#
# {img:3 The votes of the Spanish sentence. The orange bars for a and o win}
#
# It is still not perfect. We tried 40 everyday sentences, and it got 3 of them wrong.
# %% [play]
# - **Ask it about names.** Type your own name and the names of your friends. Which language does it hear?
# - **Fool it.** Try "it is too cold to go outside today". Our model is 92% sure that this is Spanish. Look at the bars to see why, then find a better one.
# - **Take your own language.** Replace the Spanish list with 120 words from another language you know. Which letters give it away?
# - **Use less data.** Train on 20 words per language instead of 80. How much worse does it get on new words?
# - **Add a third language.** This one is a bit wild. Now you need one score per language, and softmax instead of the sigmoid ([Chapter 4](04-neural-net-toolkit.html)).
# %% [end]
# You trained a classifier, and you caught two bigger models that had only learned their words by heart. People who train LLMs do the same check: they keep some text away from training and watch the loss on it. Llama 3.1 8B is a classifier too, only with 8 billion weights and 128,256 possible answers.
