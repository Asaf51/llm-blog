# %% [meta]
# {"slug": "p6-dinosaur-names", "page": "p6-before-transformers.html", "label": "Primer 6",
#  "title": "A machine that invents dinosaur names",
#  "time": "about 45 minutes", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a name machine that works with dinosaurs, towns or any list you like"}
# %% [intro]
# Hadromicropelosaurus. Rebbachycephalosaurus. These dinosaurs never lived. A small machine made up their names, letter by letter. You will build it.
#
# It is a language model of the oldest kind: count which letter follows, then roll the dice. First its names are mush. Then they sound real. And then, with too much memory, it starts to cheat.
#
# {img:3 Three columns of names. One letter of memory: mush. Three letters: names that sound real. Seven letters: only copies.}
# %% [step] A list of real names
# This is the training text, or corpus: 195 real dinosaur names. Run it. Later you can put in your own list.
# %% [code]
import random
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

names = """
Abelisaurus Achelousaurus Acrocanthosaurus Aegyptosaurus Afrovenator
Agilisaurus Alamosaurus Albertosaurus Alectrosaurus Alioramus Allosaurus
Altirhinus Alxasaurus Amargasaurus Ampelosaurus Anchiceratops Anchisaurus
Ankylosaurus Antarctosaurus Apatosaurus Aragosaurus Archaeoceratops
Argentinosaurus Arrhinoceratops Atlascopcosaurus Aucasaurus Austrosaurus
Avaceratops Avimimus Bactrosaurus Bagaceratops Bambiraptor Barapasaurus
Barosaurus Baryonyx Beipiaosaurus Bellusaurus Brachiosaurus Brachylophosaurus
Brontosaurus Buitreraptor Camarasaurus Camptosaurus Carcharodontosaurus
Carnotaurus Caudipteryx Centrosaurus Ceratosaurus Cetiosaurus Chasmosaurus
Chindesaurus Citipati Coelophysis Compsognathus Concavenator Conchoraptor
Corythosaurus Cryolophosaurus Dacentrurus Daspletosaurus Datousaurus
Deinocheirus Deinonychus Dicraeosaurus Dilophosaurus Diplodocus Dracorex
Dromaeosaurus Dromiceiomimus Dryosaurus Edmontonia Edmontosaurus Einiosaurus
Elaphrosaurus Eoraptor Euoplocephalus Europasaurus Eustreptospondylus
Fukuiraptor Fukuisaurus Gallimimus Gargoyleosaurus Garudimimus Gasosaurus
Gastonia Giganotosaurus Gigantoraptor Gorgosaurus Gryposaurus Guanlong
Hadrosaurus Haplocanthosaurus Herrerasaurus Heterodontosaurus Homalocephale
Huayangosaurus Hylaeosaurus Hypacrosaurus Hypsilophodon Iguanodon Indosuchus
Irritator Janenschia Jobaria Kentrosaurus Khaan Kosmoceratops Kritosaurus
Lambeosaurus Leaellynasaura Leptoceratops Lesothosaurus Lufengosaurus
Magyarosaurus Maiasaura Majungasaurus Mamenchisaurus Massospondylus
Megalosaurus Megaraptor Melanorosaurus Metriacanthosaurus Microceratus
Micropachycephalosaurus Microraptor Minmi Monolophosaurus Mononykus Mussaurus
Muttaburrasaurus Neovenator Nigersaurus Nodosaurus Nothronychus Omeisaurus
Ornitholestes Ornithomimus Orodromeus Ouranosaurus Oviraptor Pachycephalosaurus
Pachyrhinosaurus Panoplosaurus Parasaurolophus Patagotitan Pelecanimimus
Pentaceratops Piatnitzkysaurus Pinacosaurus Plateosaurus Polacanthus
Prenocephale Probactrosaurus Prosaurolophus Protoceratops Psittacosaurus
Quaesitosaurus Rebbachisaurus Regaliceratops Rhabdodon Rugops Saichania
Saltasaurus Saurolophus Sauropelta Scelidosaurus Segnosaurus Shantungosaurus
Shunosaurus Sinosauropteryx Spinosaurus Stegoceras Stegosaurus Struthiomimus
Styracosaurus Suchomimus Tarbosaurus Tenontosaurus Therizinosaurus
Thescelosaurus Torosaurus Torvosaurus Triceratops Tsintaosaurus Tuojiangosaurus
Tyrannosaurus Udanoceratops Utahraptor Velociraptor Vulcanodon Wuerhosaurus
Yangchuanosaurus Yutyrannus Zalmoxes Zuniceratops
"""
names = names.lower().split()

print(len(names), "names")
print(sum(name.endswith("saurus") for name in names), "end with saurus")
# %% [see]
# {out:1}
#
# More than half of the names end with "saurus". It comes from the Greek word for lizard. Nobody will tell the machine about this. Watch if it finds out.
# %% [step] Count which letter follows
# Go through every name, one letter at a time. Look at the `n` letters before it. The chapter calls them the context. We call them the **memory** of the machine. Each memory gets its own row of counts.
#
# A row is a `Counter`. That is a Python dictionary for counting, where every letter starts at 0. So `row["r"] += 1` works right away.
#
# The dots matter. The machine also has to learn how a name starts and when it is finished.
# %% [code]
def count_letters(names, n):
    table = {}
    for name in names:
        text = "." * n + name + "."      # dots mark the start and the end
        for i in range(n, len(text)):
            memory = text[i - n:i]  #? the n letters just before position i
            if memory not in table:
                table[memory] = Counter()
            #?[ in the row of this memory, add 1 for the letter text[i]
            table[memory][text[i]] += 1
            #?]
    return table

table = count_letters(names, 1)
row = table["u"]
print("after u:", dict(row))

plt.figure(figsize=(6, 2.5))
plt.bar(row.keys(), row.values(), color="#7b5cd6")
plt.title("Which letter comes after u?")
plt.show()
# %% [see]
# This is the row for the memory "u". After a u, the next letter is r or s about 90% of the time. That is "saurus" at work.
#
# {img:1 Bars for each letter after u. The bars for r and s are much taller than all others.}
#
# The table is the whole model. The counting was the training.
# %% [step] Roll the dice
# Now let it write. Find the row for the last letters, pick a next letter at random, add it, and repeat. A letter with a high count must be picked more often. Stop when the dice say dot.
# %% [code]
def invent(table, n):
    name = "." * n                       # start with an empty memory
    while True:
        row = table[name[-n:]]  #? look up the row for the last n letters
        letters, counts = list(row), list(row.values())
        # random.choices(..., weights=...) returns a list with one letter
        letter = random.choices(letters, weights=counts)[0]  #? roll the dice
        if letter == ".":
            return name[n:].capitalize()
        name += letter

random.seed(1)
for _ in range(8):
    print(invent(table, 1))
# %% [see]
# {out:1}
#
# Mush. Every pair of letters is fine, but the machine forgets everything except the last letter. It does not even know if a name is long or short.
# %% [step] Give it a longer memory
# Your functions already work for any `n`. So change one number: let the machine see the last 2 letters, and then the last 3.
# %% [code]
def invent_many(n, how_many):
    table = count_letters(names, n)
    return [invent(table, n) for _ in range(how_many)]

random.seed(1)
for n in [2, 3]:
    print("letters of memory:", n)
    for name in invent_many(n, 7):
        print("   ", name)
# %% [see]
# {out:1}
#
# Read the names out loud. With 2 letters they get better. With 3 letters they sound like real dinosaurs. The last one glues Rebbachisaurus and Pachycephalosaurus together. The code is the same. Only the memory is longer.
#
# But look at Concavenator. Is that a new name?
# %% [step] Even more memory, even better?
# Concavenator is not new. It is in our list. A name is only an invention if it is **not in the list**. If 3 letters are good, are 7 letters better? Let the machine write 2,000 names for each memory size, and measure how many are copies.
#
# Also look inside the table. If a row has only one letter, there is nothing to roll. The machine can only repeat what it saw.
# %% [code]
random.seed(1)
sizes = range(1, 8)
copied, one_way = [], []
for n in sizes:
    new_names = invent_many(n, 2000)
    # which share is in the list? Compare x.lower(), the list is lower case
    share = np.mean([x.lower() in names for x in new_names])  #? a mean
    copied.append(share * 100)
    rows = count_letters(names, n).values()
    # which share of the rows has only one letter?
    stuck = np.mean([len(row) == 1 for row in rows])  #? the same way
    one_way.append(stuck * 100)
    print(f"memory {n}: {len(rows):4} rows, {share:4.0%} copied")

plt.figure(figsize=(6, 3))
plt.plot(sizes, copied, "o-", color="#d64545", label="names copied")
plt.plot(sizes, one_way, "o--", color="#5a6b8c",
         label="rows with only one letter")
plt.title("More memory, more copying (in %)")
plt.xlabel("letters of memory")
plt.legend()
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Two rising lines. The share of copied names goes from 0 to 98 percent as the memory grows.}
#
# With 5 letters, most names are copies. With 7, almost all of them are. The machine did not get more creative. It learned the list by heart.
#
# This is the sparsity wall. There are almost 12 million ways to write 5 letters in a row, but our list fills only 1,383 rows. And 93% of these rows know only one next letter.
# %% [step] Make the poster
# Put the three machines next to each other. A name that is in the list becomes red.
# %% [code]
random.seed(1)
plt.figure(figsize=(8, 4))
for column, n in enumerate([1, 3, 7]):
    plt.text(column, 0, f"letters of memory: {n}", weight="bold")
    for line, name in enumerate(invent_many(n, 10)):
        color = "#d64545" if name.lower() in names else "#2f6fde"
        plt.text(column, -1 - line, name, color=color, fontsize=12)
plt.xlim(0, 3)
plt.ylim(-11, 1)
plt.axis("off")
plt.title("Blue: invented. Red: copied from the list.")
plt.show()
# %% [see]
# {img:1 Left column: blue mush. Middle column: mostly blue names that sound real. Right column: ten red names.}
#
# On the left, it is new but bad. On the right, it is good but not new. The best machine is in the middle.
# %% [play]
# - **Use your own list.** Try towns in your country, first names or drinks. You need about 100 names or more. If names have spaces, write one per line and use `names.lower().strip().split("\n")`. Remove all dots from the names.
# - **Choose the first letter.** Change the first line of `invent` to `name = "." * n + "k"`. Now every dinosaur starts with K.
# - **Fool a friend.** Mix 5 real names from the list with 5 new ones from memory 3. Can your friend find the real ones?
# - **Find a lucky hit.** Search the web for your favorite invented names. Our machine once made Indosaurus. It is a real dinosaur, but it is not in the list.
# - **Get past the wall.** Use 5 letters of memory. But when a row has only one letter, look at the row for the last 2 letters instead. This is close to the backoff idea from the chapter. Does it copy less?
# %% [end]
# You built a language model: it counts, gives every next letter a probability, and rolls the dice. An LLM writes in the same loop. But it does not look up rows in a table. It learned numbers that also work for a context it has never seen, and that is how it can have a long memory without only copying.
