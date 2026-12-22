# %% [meta]
# {"slug": "part3-storyteller", "page": "10-reasoning.html", "label": "Part III", "project": true,
#  "title": "Raise your own storyteller from zero",
#  "time": "about 2 hours, plus the training time", "needs": "a laptop (much faster with an Apple or NVIDIA chip), `torch`, `transformers` and `matplotlib`",
#  "get": "a small model, trained by you from nothing, that writes stories about the words you choose"}
# %% [intro]
# In this project you raise a model. It starts as random numbers and cannot even make a sentence. You take it through the three stages of Part III: pretraining, fine-tuning, and learning from a reward.
#
# At the end you give it three words, such as "dragon, cake, moon", and it writes a small story with them. Every number in this model was trained by you.
#
# On the way your model will learn to cheat. That is the most interesting part.
#
# {img:1 Chart of how many of the asked words the model uses after each stage}
# %% [step] Get the stories
# You use TinyStories, a free collection of very simple stories written by GPT-4. The download is about 22 MB.
#
# To keep things small, one token is one whole word here. The model knows the 4,000 most common words.
# %% [code]
import math, random, re, time
from collections import Counter
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

file = hf_hub_download("roneneldan/TinyStories",
                       "TinyStoriesV2-GPT4-valid.txt", repo_type="dataset")
raw = open(file, encoding="utf-8").read().lower()
for a, b in [("“", '"'), ("”", '"'), ("’", "'")]:
    raw = raw.replace(a, b)
stories = [re.findall(r"[a-z]+(?:'[a-z]+)?|[.,!?\"]", s)
           for s in raw.split("<|endoftext|>")]
stories = [s for s in stories if len(s) > 40]

counts = Counter(word for s in stories for word in s)
special = ["<pad>", "<end>", "<?>", "words:", "story:"]
vocab = special + [w for w, n in counts.most_common(4000)]
number = {w: i for i, w in enumerate(vocab)}

def encode(words):
    return [number.get(w, 2) for w in words]

def decode(ids):
    text = " ".join(vocab[i] for i in ids if i > 1)
    return re.sub(r" ([.,!?])", r"\1", text)

print(len(stories), "stories,", sum(map(len, stories)), "words")
print(encode("the dog saw a big cake .".split()))
# %% [see]
# {out:1}
# %% [step] Build an empty brain
# This is the transformer from Part II in its shortest form. All of it is given. If you have an Apple or NVIDIA chip, it is used. If not, the model is made smaller, so that a normal processor can train it too.
# %% [code]
torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else \
         "mps" if torch.backends.mps.is_available() else "cpu"
small = device == "cpu"
width, layers, heads, length = (128 if small else 256), 4, 4, 160

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))
    def forward(self, x):
        B, n, _ = x.shape
        parts = self.qkv(self.norm1(x)).chunk(3, -1)
        q, k, v = [p.view(B, n, heads, -1).transpose(1, 2) for p in parts]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, n, width))
        return x + self.mlp(self.norm2(x))

class Storyteller(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(len(vocab), width)
        self.places = nn.Embedding(length, width)
        nn.init.normal_(self.words.weight, 0, 0.02)
        nn.init.normal_(self.places.weight, 0, 0.02)
        self.blocks = nn.Sequential(*[Block() for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
    def forward(self, ids):
        x = self.words(ids) + self.places.weight[:ids.shape[1]]
        return self.norm(self.blocks(x)) @ self.words.weight.T

@torch.no_grad()
def write(model, prompts, n=100, temperature=0.8):
    ids = torch.tensor(prompts).to(device)
    done = torch.zeros(len(ids), dtype=torch.bool, device=device)
    for _ in range(n):
        scores = model(ids)[:, -1] / temperature
        scores[:, [0, 2, 3, 4]] = -1e9              # never write special words
        scores[scores < scores.topk(40).values[:, -1:]] = -1e9
        new = torch.multinomial(scores.softmax(-1), 1)[:, 0]
        new[done] = 0
        done |= new == 1
        ids = torch.cat([ids, new[:, None]], 1)
    return ids

model = Storyteller().to(device)
print("numbers to learn:", sum(p.numel() for p in model.parameters()))
start = encode("one day , a".split())
print(decode(write(model, [start], 25)[0].tolist()))
# %% [see]
# Random words. The brain is empty.
#
# {out:1}
# %% [step] Stage 1: let it read
# Pretraining has one exercise: guess the next word, at every position, again and again. You write the exercise.
#
# This is the longest wait of the project. All the training together took about 15 minutes on our laptop with an Apple chip. The smaller model, on a plain processor, took about 35 minutes. An older laptop may need a few hours. So start it and have a coffee, or a good night's sleep.
# %% [code]
data = torch.tensor([i for s in stories for i in encode(s) + [1]])

def reading_batch():
    starts = torch.randint(0, len(data) - length - 1, (64,))
    rows = torch.stack([data[s:s + length + 1] for s in starts]).to(device)
    questions = rows[:, :-1]  #? every word of each row, except the last
    answers = rows[:, 1:]  #? the same rows, moved by one: the NEXT words
    return questions, answers

def train(model, batch, steps, peak):
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak)
    begin, history = time.time(), []
    for step in range(steps):
        cool = 0.1 + 0.45 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:        # warm up, then cool down
            group["lr"] = peak * min(1, (step + 1) / 100) * cool
        x, y = batch()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                               ignore_index=0)      # 0 = do not count this
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(loss.item())
        if (step + 1) % (steps // 4) == 0:
            recent = history[-50:]
            print(f"step {step + 1}: loss {sum(recent) / len(recent):.2f}")
    print(f"{(time.time() - begin) / 60:.1f} minutes")

train(model, reading_batch, 4500, 1e-3)
torch.save(model.state_dict(), "1-pretrained.pt")
print(decode(write(model, [start])[0].tolist()))
# %% [see]
# It learned words, sentences, and how such stories go. Nobody told it any grammar. (The time is from our laptop.)
#
# {out:1}
# %% [step] Give it an exam
# Now ask for a story with three words. How many of them does it use? You need a score, because you will compare four versions of this model.
# %% [code]
nouns = """dog cat bird fish frog bear rabbit mouse duck lion monkey bee horse
cow pig fox owl turtle butterfly squirrel dragon princess king queen robot truck
car boat train plane bike ball doll kite balloon puzzle swing slide hat shoe
dress coat box bag basket key door window chair table bed lamp mirror cup spoon
plate bowl cake cookie apple banana orange carrot soup bread cheese candy pizza
egg flower tree leaf garden river lake sea beach sand hill mountain forest cave
rock stick rain snow wind storm cloud sun moon star rainbow castle school farm
park house bridge road book pencil crayon map picture song drum guitar doctor
teacher treasure ring crown wand""".split()

def ask(words):
    return [3] + encode(words) + [4]                # "words: a b c story:"

def used(row, words):
    story = [vocab[i] for i in row[5:]]
    return sum(w in story for w in words) / 3  #? which share of words is in it?

exam = [random.sample(nouns, 3) for _ in range(200)]
favorite = [["dragon", "cake", "moon"], ["princess", "robot", "lake"]]
results = {}

def test(name):
    torch.manual_seed(1)
    rows = write(model, [ask(w) for w in exam]).tolist()
    points = [used(r, w) for r, w in zip(rows, exam)]
    results[name] = sum(points) / len(points)
    print(f"{name}: uses {results[name]:.0%} of the asked words\n")
    for words, row in zip(favorite, write(model, [ask(w) for w in favorite])):
        print(", ".join(words), "->", decode(row[5:].tolist()), "\n")

test("pretrained")
# %% [see]
# It writes nice sentences and mostly ignores your words. It only knows how to continue a text. Nobody taught it to follow a request.
#
# {out:1}
# %% [step] Stage 2: show it examples (SFT)
# This is the supervised fine-tuning of [Chapter 9](09-post-training.html). It shows the model what a request looks like. You need thousands of examples, but nobody has to write them. Take a real story, pick three of its nouns, and put them in front.
#
# As in [Chapter 9](09-post-training.html), only the story counts for the loss, not the request.
# %% [code]
noun_set = set(nouns)

def lesson_batch():
    rows = []
    while len(rows) < 64:
        story = random.choice(stories)[:length - 6]
        found = sorted({w for w in story if w in noun_set})
        if len(found) >= 3:
            words = random.sample(found, 3)
            row = ask(words) + encode(story) + [1]  #? request, story, then 1
            rows.append((row + [0] * length)[:length + 1])
    rows = torch.tensor(rows).to(device)
    x, y = rows[:, :-1], rows[:, 1:].clone()
    # the first 4 answers belong to the request, not to the story
    y[:, :4] = 0  #? which value means "do not count this"?
    return x, y

train(model, lesson_batch, 2500, 4e-4)
torch.save(model.state_dict(), "2-fine-tuned.pt")
test("fine-tuned")
# %% [see]
# Better, but far from good. It has seen many examples, but nobody ever told it that the words *must* be there.
#
# {out:1}
# %% [step] Stage 3: learn from a reward
# Now you stop showing and start scoring. This is the loop from this chapter. For one request, let the model write 12 stories. Give each one a score. Stories above the average of their group become more likely, stories below it become less likely.
# %% [code]
def practice(rule, steps=80):
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0)
    for step in range(steps):
        wishes = [random.sample(nouns, 3) for _ in range(12)]
        wishes = [w for w in wishes for _ in range(12)]     # 12 tries for each
        rows = write(model, [ask(w) for w in wishes], temperature=1.0)
        reward = rule(rows, wishes).view(12, 12)
        average = reward.mean(1, keepdim=True)      # one per group of 12
        better = reward - average  #? how far above the average?
        better = better / (reward.std(1, keepdim=True) + 0.05)
        better = better.flatten().to(device)

        logp = model(rows[:, :-1]).log_softmax(-1)
        logp = logp.gather(2, rows[:, 1:, None])[:, :, 0]  # chosen words
        count = (rows[:, 1:] != 0).float()
        count[:, :4] = 0
        chance = (logp * count).sum(1) / count.sum(1)
        # a good story should become more likely: a lower loss
        loss = -(better * chance).mean()  #? minus the average of better * chance

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"step {step + 1}: average reward {reward.mean():.2f}")

def simple_rule(rows, wishes):
    return torch.tensor([used(r, w) for r, w in zip(rows.tolist(), wishes)])

practice(simple_rule)
torch.save(model.state_dict(), "3-simple-rule.pt")
test("simple reward")
# %% [see]
# Look at that score. Then read the stories slowly.
#
# {out:1}
# %% [step] Catch the cheater
# The words are there, but the stories got strange. The model found a cheap way to win: push the words in, and never mind the rest. This is **reward hacking**, which you met in this chapter.
#
# Can you measure "strange"? Yes. Your pretrained model knows how normal stories sound. Ask it how surprised it is by each story.
# %% [code]
reader = Storyteller().to(device)
reader.load_state_dict(torch.load("1-pretrained.pt"))

@torch.no_grad()
def surprise(rows):
    logp = reader(rows[:, 5:-1]).log_softmax(-1)
    logp = logp.gather(2, rows[:, 6:, None])[:, :, 0]
    count = (rows[:, 6:] != 0).float()
    # clamp: an empty story would divide by zero
    return (-(logp * count).sum(1) / count.sum(1).clamp(min=1)).cpu()

def how_strange():
    torch.manual_seed(1)
    return surprise(write(model, [ask(w) for w in exam])).mean().item()

strange = {}
names = ["1-pretrained", "2-fine-tuned", "3-simple-rule"]
for name, label in zip(names, results):
    model.load_state_dict(torch.load(name + ".pt"))
    strange[label] = how_strange()
    print(f"{label:14} words {results[label]:4.0%}  "
          f"surprise {strange[label]:.2f}")
# %% [see]
# The score went up, and so did the surprise. A higher score is not always a better model.
#
# {out:1}
# %% [step] Write a better rule
# The model learned your rule, not your wish. So write down what you really want: use the words *and* sound like a story. Then go back to the fine-tuned model and practice again.
# %% [code]
def better_rule(rows, wishes):
    points = simple_rule(rows, wishes)
    return points - 0.3 * surprise(rows)  #? points minus 0.3 x the surprise

model.load_state_dict(torch.load("2-fine-tuned.pt"))
practice(better_rule)
torch.save(model.state_dict(), "4-better-rule.pt")
test("better reward")
strange["better reward"] = how_strange()

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
colors = ["#5a6b8c", "#2f6fde", "#d64545", "#2f9e6e"]
ax[0].bar(results.keys(), [100 * v for v in results.values()], color=colors)
ax[0].set_title("Asked words that appear (%), higher is better")
ax[1].bar(strange.keys(), strange.values(), color=colors)
ax[1].set_title("Surprise (how strange), lower is better")
for a in ax: a.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()
# %% [see]
# Now you get both. Most of your words are there, and the surprise falls again, close to where it was before. The stories are still a bit silly, but the model no longer cheats so much.
#
# {out:1}
#
# {img:1 Two charts: asked words that appear, and surprise, for the four versions}
# %% [play]
# - **Ask for your own story.** Run `print(decode(write(model, [ask(["cat", "moon", "pizza"])])[0].tolist()))`. Use nouns from the list.
# - **Read it to a child**, or to a friend. Ask them which of the four versions wrote it.
# - **Invent another rule.** Reward happy endings, short stories, or stories with many questions. Then look for the way your model cheats.
# - **Change the 0.3.** What happens with 0? And with a large number?
# - **Train longer.** Give stage 1 twice the steps, over lunch. Do the stories make more sense?
# %% [end]
# You just did what the big labs do, only much smaller: pretraining, fine-tuning, and learning from a reward. You also saw why the last stage is hard. A model gets good at exactly what you measure, so you must measure what you really want.
