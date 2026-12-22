# %% [meta]
# {"slug": "06-logit-lens", "page": "06-transformer.html", "label": "Chapter 6",
#  "title": "Read a model's mind, layer by layer",
#  "time": "about 45 minutes", "needs": "any laptop, `torch`, `transformers`, `matplotlib`, and a 720 MB model download",
#  "get": "a picture of what a real model would answer after each of its 32 layers"}
# %% [intro]
# A model has many layers, but you only ever see its last word. What would it say if you stopped it earlier? In this task you open a real model and ask it after every single layer.
#
# Read the picture from bottom to top. Green means: this is already the final answer. Some questions are settled several layers before the end, others only in the very last one.
#
# {img:3 A table with 32 layers from bottom to top and six questions, the final answer appears at a different layer for each question}
# %% [step] Keep the stream after every layer
# We use SmolLM2-360M. It is built like Llama, with 32 layers, but its vectors have 960 numbers instead of 4,096.
#
# The `transformers` library can hand us the residual stream after every layer. We keep only the vector of the last token, because that one predicts the next word. Guess the shape before you run it.
# %% [code]
import textwrap
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
torch.set_grad_enabled(False)       # we only look, we do not train

def get_stream(prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    states = model(ids, output_hidden_states=True).hidden_states
    # states[0] is the token before any layer, so we start at 1
    return torch.stack([s[0, -1] for s in states[1:]])

stream = get_stream("The opposite of hot is")
print(stream.shape)
# %% [see]
# One row per layer, and 960 numbers in each row.
#
# {out:1}
# %% [step] Let the LM head read every layer
# Normally the LM head reads only the last row. But every row has the right size, so it can read all of them. You write the two lines that turn a vector into a prediction.
# %% [code]
def read(stream):
    # one score for every token in the vocabulary
    scores = model.lm_head(stream)  #? model.lm_head works like a function
    probs = scores.softmax(-1)  #? softmax over the words, the last axis: -1
    p, best = probs.max(-1)
    words = [tok.decode([i]).replace(" ", "␣") for i in best]
    return words, p

words, p = read(stream)
for layer in [32, 31, 30, 28, 26, 20]:
    print(f"layer {layer}: {words[layer-1]:8} {p[layer-1]:.0%}")
# %% [see]
# The last layer says “cold”. The other layers in the list say `olkien`, probably a piece of the name Tolkien. And they seem completely sure.
#
# {out:1}
#
# Does the model really think of Tolkien until the last moment? No. We made a mistake.
# %% [step] Find the loud number
# Look at one of the bad vectors. Here are the 960 numbers of the stream after layer 30.
# %% [code]
v = stream[29]                      # row 29 is layer 30
loud = v.abs().argmax()

plt.figure(figsize=(7, 2.5))
plt.bar(range(960), v, width=3, color="#7b5cd6")
plt.title("The stream after layer 30")
plt.xlabel("position in the vector")
plt.show()

print("the loudest number:", round(v[loud].item()))
print("a typical number:  ", round(v.abs().median().item()))
print("its learned scale: ", round(model.model.norm.weight[loud].item(), 2))
# %% [see]
# One number is far bigger than all the others.
#
# {img:1 A bar chart of 960 numbers, almost all close to zero, with one huge negative spike}
#
# {out:1-3}
#
# The LM head uses a dot product: it multiplies all 960 pairs of numbers and adds them up. So one huge number drowns out the rest.
#
# The model has learned to deal with this. Its final norm has one learned scale per number, and most of them are above 1. For the loud number it is very close to zero, so the norm turns it down a lot. (It is even slightly negative, but only the size matters here.) We forgot the final norm.
# %% [step] Add the step we forgot
# Apply the final norm to layers 1 to 31, and read again. Layer 32 does not need it, because the library has already done it there. That is why only layer 32 made sense.
# %% [code]
def add_norm(stream):
    clean = stream.clone()
    clean[:31] = model.model.norm(stream[:31])  #? use model.model.norm
    return clean

def draw(columns, titles):
    color = torch.zeros(32, len(columns))
    plt.figure(figsize=(1.25 * len(columns) + 1.5, 8))
    for x, (words, p) in enumerate(columns):
        for y in range(32):
            final = words[y] == words[-1]     # already the final answer?
            color[y, x] = p[y] if final else -p[y]
            plt.text(x, y, words[y], ha="center", va="center", fontsize=9,
                     color="white" if p[y] > 0.7 else "black")
    plt.imshow(color, cmap="PRGn", vmin=-1.2, vmax=1.2, aspect="auto",
               origin="lower")
    plt.xticks(range(len(titles)), [textwrap.fill(t, 13) for t in titles])
    plt.yticks(range(32), range(1, 33))
    plt.ylabel("layer")
    plt.title("Green: the final answer. Darker: more sure.")
    plt.tight_layout()
    plt.show()

draw([read(stream), read(add_norm(stream))], ["no norm", "with norm"])
# %% [see]
# Now you can read its mind. The model says “cold” from layer 25 on, seven layers before the end. The answer was there, hidden behind one loud number.
#
# {img:1 Two columns, without the norm only layer 32 says cold, with the norm layers 25 to 32 all say cold}
#
# This trick is the logit lens from this chapter. The lower layers still give junk, and some of it is dark. That does not mean they do nothing. Their vectors are notes for the next layers, and nobody trained the LM head to read them.
# %% [step] Which questions are answered early?
# Now ask six questions. Take a guess first: which answer comes earlier, the opposite of hot or the capital of Japan?
# %% [code]
questions = ["The opposite of hot is", "One, two, three, four,",
             "The Eiffel Tower is in the city of",
             "The capital of France is", "She put the key in the",
             "The capital of Japan is"]
columns = []
for q in questions:
    clean = add_norm(get_stream(q))  #? the stream of q, with the norm added
    columns.append(read(clean))

draw(columns, questions)
# %% [see]
# The green answers form stairs. The opposite comes at layer 25, and the next number at 27. Tokyo wins only at layer 32. No answer comes before layer 25.
#
# {img:1 A table with 32 layers and six questions, the green final answers start at layers 25, 27, 28, 29, 31 and 32}
#
# Look at what comes before the answer. Under “five” you find “etc” and “four”. Under “lock” you find “door” and “ignition”. Under “Tokyo” you find “city”, “also” and “the”. These are not silly: “The capital of Japan is the” is a fine start of a sentence too.
#
# Now compare the two columns that end in Paris. “In the city of” leaves little choice, and Paris stays on top from layer 28. After “The capital of France is” many words fit, and Paris loses the lead once more at layer 30.
# %% [step] Follow the right word
# The table shows only the winner. Now follow one word through all layers, even when it is losing. How does its probability grow: slowly, or in a jump?
# %% [code]
def follow(question, word, color):
    clean = add_norm(get_stream(question))
    probs = model.lm_head(clean).softmax(-1)  #? probabilities, as in step 2
    word_id = tok(word).input_ids[0]
    plt.plot(range(1, 33), probs[:, word_id], "o-", color=color,
             label=question + word)

plt.figure(figsize=(7, 4))
follow("The opposite of hot is", " cold", "#2f6fde")
follow("The capital of France is", " Paris", "#e8833a")
follow("The capital of Japan is", " Tokyo", "#2f9e6e")
plt.title("How likely is the right word after each layer?")
plt.xlabel("layer")
plt.ylabel("probability")
plt.legend(loc="upper left")
plt.show()
# %% [see]
# It jumps. For 23 layers, “cold” is close to zero. Three layers later it is almost certain. Paris goes up and down, because other words compete with it. Tokyo rises a little until layer 29, sinks again, and jumps to the top in the last layer.
#
# {img:1 Three lines that stay near zero for more than 20 layers, then cold jumps up at layer 25, Paris goes up and down, Tokyo jumps at layer 32}
# %% [play]
# - **Ask your own questions.** Change the list in step 5. Try a song line, a proverb, or a fact about your city.
# - **Silence the loud number.** Forget the norm again, but set `stream[:, loud] = 0` before you call `read`. Which layers say “cold” now?
# - **Another language.** Ask the same question in English and in your language. This small model has read mostly English. Does it still find the answer?
# - **Read another token.** In `get_stream`, change `s[0, -1]` to `s[0, 2]`. Now you see what the model expects after the third token.
# - **Cut the model short.** Run `model.model.layers = model.model.layers[:28]`. Now 4 of the 32 layers are gone. Let it write: `ids = tok("One, two, three,", return_tensors="pt").input_ids`, then `print(tok.decode(model.generate(ids, max_new_tokens=8)[0]))`. Can it still count? Does it still know the capital of France?
# %% [end]
# You read a real model from the inside with two things it already has: the final norm and the LM head. This works because all layers write into one shared stream. Large LLMs are built the same way, and researchers use this lens as a first look inside them.
