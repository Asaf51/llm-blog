# %% [meta]
# {"slug": "10-scratch-paper", "page": "10-reasoning.html", "label": "Chapter 10",
#  "title": "Give a small model some scratch paper",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers`, `matplotlib`, and a 1 GB model download",
#  "get": "one small model, tested three ways on 30 math problems, with the scores and the cost in one chart"}
# %% [intro]
# Here are 30 small word problems, like the ones from school. A small model must answer at once, and it gets almost all of them wrong. Then you let it write first, and most answers are right.
#
# You do not change the model. You change one sentence in the prompt, and then you look at the bill.
#
# {img:1 A grid of green and red squares, one column for each problem. The first row is almost all red, the last row almost all green}
# %% [step] Load a model and 30 problems
# We use Qwen2.5-0.5B-Instruct, a chat model with half a billion weights. For its size, it is good at small math.
#
# We wrote the 30 problems before we tested anything, and we did not change them afterwards. If we only kept the problems that look good, the scores would mean nothing.
# %% [code]
import re
from collections import Counter
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)

lines = """
A pack has 12 eggs. You buy 4 packs and break 7 eggs. How many are left? | 41
Ana reads 15 pages a day. How many pages does she read in 3 weeks? | 315
A bus has 48 seats. 29 people get on, then 6 get off. How many are free? | 25
A ticket costs 9 dollars. Ben buys 6 and pays with 100. What is his change? | 46
A box holds 24 cans. How many cans are in 17 boxes? | 408
Mia has 85 dollars. She spends 28, then earns 40. How much has she now? | 97
A train goes 80 km in one hour. How far does it go in 2 and a half hours? | 200
3 friends share 72 candies equally. Each eats 5. How many has each left? | 19
A farmer has 14 rows of 12 trees. 19 trees die. How many are left? | 149
Leo saves 35 dollars a week. How many weeks until he has 420 dollars? | 12
A shirt costs 40 dollars. Today it is 25% off. What do 3 shirts cost? | 90
A film is 95 minutes. You see it twice, with a 20 minute break. How long? | 210
Tim is 6. Eva is 3 times as old. Sam is 4 years older than Eva. Sam's age? | 22
A tank has 500 liters. It loses 35 liters a day. What is left in 8 days? | 220
A baker has 130 rolls, sells 88, then bakes 45. How many rolls are there? | 87
5 pens cost 15 dollars. How much do 12 pens cost? | 36
A class has 31 students. 4 cars take 5 each. How many still need a ride? | 11
Nina runs 6 km a day, 5 days a week. How many km is that in 4 weeks? | 120
A book has 340 pages. Omar reads 45 a day for 6 days. How many are left? | 70
A phone costs 600. You pay 150 now, the rest in 9 equal parts. One part? | 50
There are 7 cats and 5 birds. How many legs do they have together? | 38
A room is 6 m by 4 m. Tiles cost 12 dollars per square meter. Total cost? | 288
Kim is 12. Her father is 3 times as old. How old is he in 9 years? | 45
A garden has 8 rows of 15 flowers. Half of them are red. How many are red? | 60
A shop sells 23 cups on Monday and twice as many on Tuesday. In total? | 69
Max earns 18 dollars an hour, 7 hours a day. How much is that in 5 days? | 630
You have 10 coins of 5 cents and 8 coins of 20 cents. How many cents? | 210
A rope is 90 m long. You cut off 4 pieces of 13 m. How much is left? | 38
4 people share 6 packs of 8 pens equally. How many pens does each get? | 12
Two trains carry 164 and 239 people. 57 get off. How many people are left? | 346
""".strip().split("\n")

problems = [line.split(" | ")[0] for line in lines]
right = [int(line.split(" | ")[1]) for line in lines]
print(len(problems), "problems")
# %% [see]
# {out:1}
# %% [step] Ask for the number only
# First, the model must answer with a number and nothing else. So the first tokens it writes are already the answer, with no room for any steps in between.
#
# You write the rule for the model, and the checker that gives one point for each right answer. Then guess: how many of the 30 will be right?
# %% [code]
def ask(prompts, limit, **settings):
    chats = [tok.apply_chat_template([{"role": "user", "content": p}],
                 tokenize=False, add_generation_prompt=True) for p in prompts]
    batch = tok(chats, return_tensors="pt", padding=True)
    out = model.generate(**batch, max_new_tokens=limit,
                         repetition_penalty=1.0, **settings)
    out = out[:, batch["input_ids"].shape[1]:]          # only the new tokens
    n_tokens = (out != tok.pad_token_id).sum().item()   # do not count padding
    return tok.batch_decode(out, skip_special_tokens=True), n_tokens

def number(text):                    # the first whole number in a text
    found = re.findall(r"\d[\d,]*", text)
    return int(found[0].replace(",", "")) if found else None

def score(answers):
    return sum(a == r for a, r in zip(answers, right))  #? count where a == r

rule = " Reply with only the number."  #? your sentence. Start with a space
prompts = [p + rule for p in problems]
texts, quick_tokens = ask(prompts, 12, do_sample=False)
quick = [number(t) for t in texts]

for i in range(6):
    print(problems[i], "\n   model:", quick[i], "  right:", right[i])
print("\nscore:", score(quick), "of 30")
# %% [see]
# {out:1}
#
# That is a very bad score. Some guesses are not even far away, such as 368 instead of 408. But a problem with two or three steps needs more work than the model can do before its first token.
# %% [step] Let it write first
# Now the same model gets the same 30 problems, but it may write before it answers. You write the sentence that asks for it.
#
# The answer goes into `\boxed{}`, as in the GRPO example of this chapter. So a program can find it. This cell takes a while, because the model writes up to 256 tokens for each problem.
# %% [code]
# add one sentence that asks for steps before the answer
steps = " Think step by step."  #? your own words. Start with a space
box = " Put the final number in \\boxed{}."

def boxed(text):                     # the number in the box, if there is one
    parts = text.split("\\boxed{")
    return number(parts[-1].split("}")[0]) if len(parts) > 1 else None

prompts = [p + steps + box for p in problems]
texts, think_tokens = ask(prompts, 256, do_sample=False)
think = [boxed(t) for t in texts]

print(texts[0])
print("\nscore:", score(think), "of 30")
# %% [see]
# {out:1}
#
# From 1 to 26, with the same weights. The model wrote down 48, and in a later step it could read this number and use it. This is its scratch paper.
#
# Read the text closely. "The eggs broken by the 7 packs" makes no sense, but the result is right. The steps help the model, but they are not always a good explanation.
# %% [step] Try three times and vote
# So far, the model always took the most likely token. Now it picks with a bit of chance (temperature 0.7, see [Chapter 14](14-sampling.html)). So every try is different.
#
# Let it solve each problem three times. Then take a vote. In this chapter, this is called thinking wider. It is the slowest cell of the task, with three times the work of the last one. If you have more time, set `n_tries` to 5 or 7.
# %% [code]
def vote(answers):
    answers = [a for a in answers if a is not None]     # no box, no vote
    if not answers: return None
    return Counter(answers).most_common(1)[0][0]  #? most common, use Counter

n_tries = 3
set_seed(0)
tries, vote_tokens = [], 0
for i in range(n_tries):
    texts, n = ask(prompts, 256, do_sample=True, temperature=0.7,
                   top_p=1.0, top_k=0)
    tries.append([boxed(t) for t in texts])
    vote_tokens += n
    print("try", i + 1, "score:", score(tries[i]))

voted = [vote(answers) for answers in zip(*tries)]      # problem by problem
print("vote  score:", score(voted))
# %% [see]
# {out:1}
#
# The single tries go up and down by luck. The vote is as good as the best of them, and you did not have to know which one is the best.
#
# Your numbers may differ a little. And be careful: this was a lucky run, and 30 problems are a small test. We repeated the vote six more times with other random numbers. A single try got about 22 right on average, and the vote got 26 or 27. So a vote repairs a lot of bad luck. But thinking once, without any randomness, also got 26.
# %% [step] Look at every answer
# Why does a vote help, and when does it not? Draw one square for every answer. Each column is one problem.
# %% [code]
rows = {"number only": quick, "think once": think}
for i in range(n_tries): rows[f"try {i + 1}"] = tries[i]
rows["vote"] = voted

plt.figure(figsize=(9, 2.7))
grid = [[a == r for a, r in zip(row, right)] for row in rows.values()]
plt.pcolormesh(grid, cmap="RdYlGn", vmin=-0.2, vmax=1.2, edgecolors="white",
               linewidth=2)
plt.yticks([i + 0.5 for i in range(len(rows))], rows)
plt.xticks([i + 0.5 for i in range(30)], range(1, 31), fontsize=8)
plt.gca().invert_yaxis()
plt.xlabel("problem")
plt.title("Green: right. Red: wrong.")
plt.tight_layout()
plt.show()

for i in range(30):
    if voted[i] != right[i]:
        print(i + 1, problems[i], "\n   tries:", [t[i] for t in tries],
              "  right:", right[i])
# %% [see]
# {img:1 A grid of green and red squares. The first row is almost all red, the last row almost all green}
#
# Look at a column with one red square in the tries. The other two tries agree, so they win the vote.
#
# {out:1}
#
# In our run, two problems stay red, for two different reasons. Yours may be other problems. In problem 12, our three tries gave three different answers. A vote cannot find the right answer if the model rarely gives it.
#
# In problem 22, `None` means that there was no box. The model reached the limit of 256 tokens before it could write its answer. This is also the reason for three of the four red squares in the row "think once".
# %% [step] Now look at the bill
# Every token costs one pass through the model, and we counted all of them. How many tokens did each way write for one problem?
# %% [code]
ways = ["number only", "think once", f"vote of {n_tries}"]
scores = [score(quick), score(think), score(voted)]
used = [quick_tokens, think_tokens, vote_tokens]
cost = [n / 30 for n in used]  #? per problem, there are 30

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
colors = ["#5a6b8c", "#7b5cd6", "#1aa3a3"]
ax[0].bar_label(ax[0].bar(ways, scores, color=colors))
ax[0].set_title("Right answers, out of 30")
ax[0].set_ylim(0, 32)
ax[1].bar_label(ax[1].bar(ways, cost, color=colors), fmt="%.0f")
ax[1].set_title("Tokens written per problem")
ax[1].margins(y=0.12)
plt.tight_layout()
plt.show()
# %% [see]
# {img:1 Two bar charts. Right answers go up from number only to think once to vote. The tokens per problem go up much more}
#
# Thinking once costs about 50 times more tokens than the bare number, and it brings 25 more right answers. The vote costs three times more again, and it brings only 2 more. In our other runs it brought 1 more, or none. This is the pattern from the chapter: every step up costs more and gives less.
# %% [play]
# - **Add your own problem.** Write one from your own day into `lines`, with the answer after the `|`. The code expects 30 problems, so replace one of ours.
# - **Leave your sentence out.** Set `steps = ""` in step 3. Does the score change? What does this tell you about the training of this model?
# - **Vote without thinking.** Take the prompts from step 2, sample 15 quick answers for each problem, and vote. Can many guesses replace the steps? Guess first.
# - **Take the paper away.** Change the limit in step 3 from 256 to 100 tokens. What happens to the score, and why?
# - **Make it hard.** Change the 17 boxes to 435, and then to 1743. Change the right answer too. Where do the steps stop helping, and is the reason a wrong step or the token limit?
# %% [end]
# You made a model much better without touching one weight. You only gave it more tokens to work with.
#
# Reasoning models do the same, but nobody has to ask them. They learned by trial and error to write useful steps on their own.
