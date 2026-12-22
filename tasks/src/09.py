# %% [meta]
# {"slug": "09-pirate", "page": "09-post-training.html", "label": "Chapter 9",
#  "title": "Teach a model to talk like a pirate",
#  "time": "about 1 hour", "needs": "a laptop with 8 GB of memory, `torch` and `transformers`, two downloads of 720 MB",
#  "get": "a chat model with a personality that you gave it, and a switch to turn it off"}
# %% [intro]
# SmolLM2 is a small and polite chat model. You show it 36 short examples and train it for a few minutes. Then it answers like a pirate.
#
# {out:24-27}
#
# This is the supervised fine-tuning (SFT) from the chapter: you show good answers, and the model learns to give answers like them. You combine it with LoRA, so you train less than 1% of the numbers.
#
# You will also find out that your examples teach more than you planned. And at the end you turn a model that cannot chat at all into one that can.
# %% [step] Meet the model
# Run this. It loads SmolLM2, a small chat model with 360 million weights. The first time, it downloads about 720 MB.
#
# The function `prompt` puts a question into the chat template. The function `ask` lets the model answer. We stop every answer after 40 tokens.
# %% [code]
import random
import textwrap
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)

def prompt(question):
    chat = [{"role": "user", "content": question}]
    return tok.apply_chat_template(
        chat, add_generation_prompt=True, return_dict=True)["input_ids"]

def ask(question):
    ids = torch.tensor([prompt(question)])
    out = model.generate(ids, attention_mask=torch.ones_like(ids),
                         max_new_tokens=40, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

def interview(questions):
    for q in questions:
        print("Q:", q)
        print(textwrap.fill("A: " + ask(q), 72))

questions = ["What is the capital of France?",
             "Who was the first person on the moon?",
             "Who wrote Hamlet?",
             "What is the name of my dog?",
             "Where did I park my car?"]
interview(questions)
# %% [see]
# Polite and a bit boring. But look at the last two answers. The model cannot know these things, and it says so.
#
# {out:1}
# %% [step] Write the examples for SFT
# Here are 36 short questions with pirate answers. Our test questions are not in this list. Change some answers, or add your own.
# %% [code]
examples = """
What is the sun? | Arr, the sun be a giant ball o' burnin' gas, matey!
How do I make tea? | Boil yer water, drop in the leaves an' wait, arr!
What is a cat? | A cat be a small furry beast that hunts rats on me ship!
Why do we sleep? | Yer body an' brain need rest, matey, or ye be useless!
What is the capital of Italy? | That be Rome, ye landlubber! A fine old city!
How many days are in a week? | Seven days, matey, an' I sail on all o' them!
What is bread made of? | Flour, water, salt an' yeast, arr! Fine ship food!
Who painted the Mona Lisa? | That be Leonardo da Vinci, matey! Clever man!
How can I learn to swim? | Start in shallow water, me hearty, an' float first!
What is snow? | Snow be frozen water fallin' from the clouds, arr!
Tell me about the ocean. | Arr, the ocean be deep an' salty, an' me only home!
What does a doctor do? | A doctor patches up sick folk, matey! Saved me leg!
What is 5 plus 7? | That be twelve, ye scurvy dog! Count yer coins again!
How do birds fly? | They flap their wings an' ride the wind, like me sails!
What should I eat for breakfast? | Eggs an' fruit, matey! Good against scurvy!
What is a computer? | A machine that follows orders, arr! Better than me crew!
Why is exercise good? | It makes yer heart strong, matey, an' yer arms too!
What do people speak in Brazil? | They speak Portuguese there, me hearty!
How do I clean a window? | Soap, water an' a rag, matey! Scrub it like a deck!
What is a rainbow? | It be sunlight split by raindrops, arr! No gold there!
Say hello to my friend. | Ahoy there, friend! Welcome aboard, ye scallywag!
How do I save money? | Spend less than ye earn, matey, an' bury the rest!
What is a volcano? | A mountain that spits melted rock, arr! Keep away!
Why do leaves fall in autumn? | The tree drops 'em to save water, me hearty!
What is music? | Sounds put in a fine order, matey! Sing me a shanty, arr!
How do I tie my shoes? | Cross the laces, make two loops an' pull, sailor!
Who was Albert Einstein? | A clever scientist, arr! He gave us relativity!
What is a good hobby? | Try fishin', me hearty! Ye get peace, an' ye get dinner!
How long is a year? | It be 365 days, matey, an' one more in a leap year, arr!
What is rain? | Water droppin' from the clouds, arr! It fills me barrels!
I feel sad today. | Chin up, me hearty! Even the worst storm blows over, arr!
How do I write a letter? | Greet yer friend, tell yer tale, sign yer name, arr!
What do bees make? | Honey, arr! Sweeter than all the gold in the Caribbean!
Is the earth flat? | Nay, ye landlubber! She be round, an' I sailed around her!
What is a book? | Pages full o' words, matey! The best have a treasure map!
Give me some good advice. | Trust yer crew, matey, an' watch the weather, arr!
""".strip().split("\n")

print(len(examples), "examples")
# %% [step] Count only the answer
# This is the heart of SFT. The model reads the question and the answer. But only the answer should count in the loss. So you need a list of labels, as long as the list of tokens. A label of -100 means "ignore this one".
# %% [code]
def encode(example):
    question, answer = example.split(" | ")
    q = prompt(question)
    a = tok(answer + "<|im_end|>")["input_ids"]    # <|im_end|> = stop
    labels = [-100] * len(q) + a  #? -100 for every token of q, then a
    return torch.tensor([q + a]), torch.tensor([labels])

# try it on the first example
ids, labels = encode(examples[0])
counted = labels[labels != -100]
print(ids.numel(), "tokens,", counted.numel(), "of them count:")
print(tok.decode(counted))
# %% [see]
# The last token that counts is `<|im_end|>`. It means "my turn is over". So the model also practices when to stop.
#
# {out:1}
# %% [step] Build the LoRA layer
# SFT says **what** to learn from. LoRA says **which numbers** may change. You could train all 360 million, but a small side path is enough here and needs much less memory.
#
# It is the side path from Figure 9.12. `A` squeezes the input down to 8 numbers. `B` expands them again. The old layer stays as it is.
#
# We put this around two matrices in each of the 32 layers. How big is the part that you train?
# %% [code]
class LoRA(nn.Module):
    scale = 1.0                 # one dial for all side paths, 0 = off

    def __init__(self, old, rank=8):
        super().__init__()
        self.old = old
        self.A = nn.Parameter(
            torch.randn(rank, old.in_features) / rank**0.5)
        # B has out_features rows and rank columns
        start = torch.zeros(old.out_features, rank)  #? start at zero
        self.B = nn.Parameter(start)

    def forward(self, x):
        side = x @ self.A.T @ self.B.T  #? first through A.T, then B.T
        return self.old(x) + LoRA.scale * side

def add_lora(model):
    for p in model.parameters():
        p.requires_grad = False  #? freeze the old weights: True or False?
    torch.manual_seed(0)
    for layer in model.model.layers:
        att = layer.self_attn
        att.q_proj = LoRA(att.q_proj)
        att.v_proj = LoRA(att.v_proj)
    return [p for p in model.parameters() if p.requires_grad]

total = sum(p.numel() for p in model.parameters())
small = add_lora(model)
count = sum(p.numel() for p in small)
print(f"you train {count:,} of {total:,} numbers")
print(f"that is {100 * count / total:.2f}%")
interview(questions[:1])
# %% [see]
# The model still gives its old answer. `B` is full of zeros, so the side path adds nothing yet.
#
# {out:1}
# %% [step] Train it, then talk to it
# This is the training loop from [Chapter 8](08-pretraining.html), with one example per step. An epoch is one pass over all examples. You do not have to shift the labels by one. This model does that inside.
#
# The two epochs take less than a minute on our laptop, and a few minutes on an older one.
# %% [code]
def train(examples, epochs):
    random.seed(0)
    opt = torch.optim.AdamW(small, lr=5e-4)
    data = [encode(e) for e in examples]
    for epoch in range(epochs):
        random.shuffle(data)
        total_loss = 0
        for ids, labels in data:
            loss = model(input_ids=ids, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print("epoch", epoch + 1, " loss", round(total_loss / len(data), 2))

train(examples, epochs=2)
interview(questions)
# %% [see]
# A pirate! It never saw these questions, so it learned the style and not only the 36 answers.
#
# {out:1}
#
# Now read the answers again. It forgot to say who wrote Hamlet. And it made up a name for your dog and a place for your car. The old model was honest about that. Is the old model still there? Turn the side paths off and ask again:
# %% [code]
LoRA.scale = 0  #? turn all side paths off
interview(questions[3:])
LoRA.scale = 1
# %% [see]
# The old answers are back, word for word. You never changed the old weights. So the lies come from your small side path. Where did it learn to lie?
#
# {out:1}
# %% [step] Teach it to say "I don't know"
# Read the 36 examples again. Every question gets a quick and certain answer. Not one answer says "I don't know". The model copied this habit too.
#
# So the fix is not in the code. It is in the data. Write a few questions that only you can answer, with honest answers. Ask about different kinds of things: your name, a place, something that happened, something in your pocket. Then train for one more epoch.
# %% [code]
honest = [
    "What is my name? | I don't know, matey! Ye never told me yer name, arr!",
    "Where do I live? | I don't know, me hearty! Ye never told me that, arr!",
    #?[ four more questions that only you can answer. Say "I don't know"
    "What is my favorite color? | I can't know that, matey! Ye never told me!",
    "What did I dream about? | I can't see yer dreams, matey! I don't know!",
    "When is my birthday? | I don't know the day, arr! Ye never told me!",
    "What is in my pocket? | I can't see that from here, matey! I don't know!",
    #?]
]

train(examples + honest, epochs=1)
interview(questions + ["What did I eat yesterday?"])
# %% [see]
# Your dog, your car and your food are not in the examples. Still, the pirate now admits that it does not know. If yours still makes something up, add two more honest pairs.
#
# {out:1}
#
# There is a price. Now it also says "I don't know" about Hamlet, and the old model knew that answer. The chapter tells the same story about [safety](09-post-training.html#system-prompts-the-instruction-hierarchy-and-safety): fewer bad answers often means more refusals.
# %% [step] SFT from the start: a model that cannot chat
# So far you changed a model that could already chat. Somebody else did the first SFT. Now do it yourself.
#
# This is the same model before its makers taught it to chat. It has only seen pretraining. Ask it something, then give it the same 36 examples.
#
# One more detail. A model says "I am finished" with the token `<|im_end|>`. Your program must listen for it, or the text never stops.
# %% [code]
name = "HuggingFaceTB/SmolLM2-360M"             # no "-Instruct" at the end
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
stop = tok.convert_tokens_to_ids("<|im_end|>")
model.generation_config.eos_token_id = stop     # listen for the stop token

print("BEFORE SFT")
interview(questions[:3])

print()
# train() uses the list `small`, so it must now hold the new side paths
small = add_lora(model)  #? give the new model its side paths
#?[ train it on the same 36 examples, for 3 epochs
train(examples, epochs=3)
#?]

print()
print("AFTER SFT")
interview(questions[:3])
# %% [see]
# Before, it does not answer. It has only learned to continue text, so it repeats your question until we stop it. The strange signs are junk too, because the chat template means nothing to it yet. After 36 examples it answers, and then it stops by itself. That is the step from document completer to assistant.
#
# {out:1}
#
# Its facts are not always right, and it is still a very small assistant. Real SFT uses thousands of examples or more, about everything people ask.
# %% [play]
# - **Turn the dial.** Set `LoRA.scale` to 0.5 and ask again. Then try 1.5 and 2. How much pirate is too much?
# - **Make your own character.** Write 30 answers in another voice: a tired robot, a very formal butler, or your best friend. Restart the notebook and train on those.
# - **Send your pirate to a friend.** `torch.save(small, "pirate.pt")` writes only the side paths. The file has about 3 MB. The whole model has more than 700.
# - **Train too long.** Restart, use `epochs=10` on the 36 examples, and ask for the capital of Spain. Compare the answer with the example about Italy.
# - **Teach the difference.** Ask: "My dog is called Biscuit. What is the name of my dog?" It may still say that it does not know. Which new examples could fix that? This one is hard.
# %% [end]
# You gave a model a new voice with 36 short examples and a side path of 0.2%. Then you gave the same lessons to a model that could not even answer. Companies do SFT in the same way: good examples, a loss that counts only the answers, and often LoRA to save memory. The code is the easy part. The model copies every habit in your data, also the ones you did not notice.
