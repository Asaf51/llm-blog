# %% [meta]
# {"slug": "p5-chatbot", "page": "p5-tools.html", "label": "Primer 5",
#  "title": "Your own chatbot, offline, in 20 lines",
#  "time": "about 45 minutes", "needs": "a laptop with 8 GB of memory, `torch`, `transformers` and `matplotlib`, and one download of about 720 MB",
#  "get": "a chatbot that runs on your own computer, and a clear idea of what its memory is"}
# %% [intro]
# You will run a real language model on your own laptop and chat with it. No account, no server, no cost per message. After one download it also works without internet.
#
# At first the bot forgets you after every message. You will fix that with three lines, and see what the "memory" of a chatbot really is.
#
# {out:35-43}
# %% [step] Load a real model
# This is your first real model. The first run downloads about 720 MB into the cache on your disk. This happens only once. Later runs read the files from your disk.
#
# The model is SmolLM2-360M-Instruct. It is a bigger version of the small model in this chapter, and it was trained to answer in a chat.
# %% [code]
import textwrap
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
print("ready")
# %% [see]
# Only the word `ready`.
#
# {out:1}
#
# You may also see progress bars, or a warning about `IProgress`. Both are fine. From now on you do not need the internet. To prove it, add `local_files_only=True` to both `from_pretrained` calls, switch off your Wi-Fi, and run the cell again.
# %% [step] Look inside
# What did you download? Mostly numbers. Count them with the tools from this chapter. Then draw one small corner of one weight tensor.
# %% [code]
# how many numbers are in all parameters together?
count = sum(p.numel() for p in model.parameters())  #? numel() counts one p
# each number is a float32. How many bytes is that?
gigabytes = count * 4 / 1e9  #? count x bytes per number, divided by 1e9
print(f"{count:,} parameters, {gigabytes:.2f} GB in memory")

W = model.state_dict()["model.layers.0.self_attn.q_proj.weight"]
print("one weight tensor:", tuple(W.shape))
print(W[:2, :5])

plt.figure(figsize=(4.6, 4))
plt.imshow(W[:40, :40], cmap="RdBu", vmin=-0.5, vmax=0.5)
plt.colorbar()
plt.title("40 x 40 of the learned numbers")
plt.show()
# %% [see]
# {out:1}
#
# {img:1 A grid of 40 by 40 small squares in shades of red and blue}
#
# That is all there is: 362 million numbers like these. Nobody can read an answer in them. The file on your disk is only half as big as the model in memory, because it stores each number as bfloat16, with 2 bytes.
# %% [step] Ask one question
# A chat model reads a list of messages. Each message says who speaks (`role`) and what they say (`content`). The function `reply` takes such a list and returns the answer.
#
# Remember that `generate` returns the prompt and the answer together. You only want the new part.
# %% [code]
def reply(messages):
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt")
    out = model.generate(**enc, max_new_tokens=80, do_sample=False)
    n = enc["input_ids"].shape[1]       # how many tokens the prompt has
    answer = out[0, n:]  #? row 0 of out, but without the first n tokens
    return tok.decode(answer, skip_special_tokens=True)

def show(who, text):
    print(textwrap.fill(f"{who}: {text}", 76))

for question in ["What is the capital of France?",
                 "Why is the sky blue? Answer in one sentence.",
                 "How many letters are in the word banana?"]:
    show("you", question)
    show("bot", reply([{"role": "user", "content": question}]))
    print()
# %% [see]
# {out:1}
#
# The first two answers are good. The last one is wrong: "banana" has 6 letters. This model is very small, so it makes many mistakes, and it sounds just as sure when it is wrong. Do not trust it with facts that matter.
# %% [step] Chat with it
# Now a real chat, with more than one message. Tell the bot who you are, and then ask about it.
#
# The messages are in a list, so the notebook runs without typing.
# %% [code]
def chat(lines):
    for line in lines:
        show("you", line)
        show("bot", reply([{"role": "user", "content": line}]))
        print()

lines = ["Hi, I am Mia. I have a dog called Bruno.",
         "What is my name?",
         "What is the name of my dog?"]
chat(lines)
# %% [see]
# {out:1}
#
# It greets Mia by name. One message later it knows nothing about her. (It also gets its own name wrong. It is called SmolLM. Hugging Face is the company that made it.)
#
# Look at the code. What does `reply` get to see each time?
# %% [step] Give it a memory
# The bot only sees what you send, and you sent one line at a time. The model itself never changes while you chat, so it cannot remember anything.
#
# The fix is simple. Keep every message in a list, yours and the bot's. Then send the whole list every time.
# %% [code]
def chat(lines):
    messages = []
    for line in lines:
        #?[ add your line to messages, with the role "user"
        messages.append({"role": "user", "content": line})
        #?]
        answer = reply(messages)  #? this time, send everything
        #?[ add the answer to messages too, with the role "assistant"
        messages.append({"role": "assistant", "content": answer})
        #?]
        show("you", line)
        show("bot", answer)
        print()
    return messages

talk = chat(lines)
# %% [see]
# Same model, same questions. Now it knows Mia and Bruno.
#
# {out:1}
# %% [step] Open the memory and change it
# So where is the memory? Print the text that the model reads. Then change the past: call the dog Pizza in the first message, and ask the last question again.
# %% [code]
print(tok.apply_chat_template(talk, tokenize=False))

#?[ put a new text into talk[0]["content"], the dog is now called Pizza
talk[0]["content"] = "Hi, I am Mia. I have a dog called Pizza."
#?]

show("you", talk[-2]["content"])
show("bot", reply(talk[:-1]))      # everything except the old last answer
# %% [see]
# {out:1}
#
# The dog is now called Pizza, and the bot has no idea that anything changed. Its memory is this text and nothing else.
#
# The marks `<|im_start|>` and `<|im_end|>` are the special tokens that show who is speaking. The first message, from `system`, was added by the chat template. It tells the bot what it is.
# %% [play]
# - **Be yourself.** Put your own name and pet into `lines`. With some names the bot still gets it wrong, although the answer is in the text. Small models do that.
# - **Chat live.** In `chat`, replace `for line in lines:` with `while True:` and add `line = input("you: ")` as the first line inside the loop. Then run `chat([])`. Stop it with the stop button of the notebook.
# - **Give it a character.** Start with `messages = [{"role": "system", "content": "You are a pirate. Answer like a pirate."}]` instead of an empty list. How well does it play along?
# - **Find its limits.** Ask ten questions about things you know very well. Count the right answers.
# - **Make it forget.** Send only the last four messages, with `reply(messages[-4:])`. With our three lines, it already called the dog Max.
# %% [end]
# Steps 1, 3 and 5 hold the whole chatbot, in about 20 lines. The big chat apps start from the same idea: the model remembers nothing, so the app sends the conversation again with every message. That is one reason why long chats get slower and cost more. [Chapter 12](12-kv-cache.html) shows how real systems avoid doing all that work twice.
