# %% [meta]
# {"slug": "part4-chat-app", "page": "15-serving.html", "label": "Part IV",
#  "title": "Your own private chat app", "project": true,
#  "time": "an afternoon, about 3 hours", "needs": "a laptop with 8 GB of memory, a browser, `torch`, `transformers` and `matplotlib`, and one download of about 720 MB",
#  "get": "a chat app in your browser that keeps every word on your own computer"}
# %% [intro]
# You will build a real chat app. It opens in your browser, the words appear one by one, and two sliders control how wild the answers are. The model runs on your own computer, and your messages never leave it.
#
# Everything in Part IV comes together here: the decode loop, the KV cache, the sampler, streaming, and the two numbers that every chat service watches. You need no web framework, only Python.
#
# {file:app.png The finished chat page. A story about a cat called Miso, two sliders for temperature and top-p, and a small line with the speed under each answer}
# %% [step] A model that writes
# First the engine of the app: the decode loop with a KV cache ([Chapter 12](12-kv-cache.html)). In the first round, the model reads the whole prompt. After that, it reads only one new token per round.
#
# `write` uses `yield`. It hands out each piece of text right away and then goes on. This is how the words will appear one by one.
#
# `pick` and `memory_for` are very simple for now. You will replace both of them.
#
# The first run downloads about 720 MB.
# %% [code]
import json, socket, threading, time, urllib.request
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
model.requires_grad_(False)            # we only use it, we do not train it

def pick(logits, temperature, top_p):
    return int(logits.argmax())        # for now: always the most likely token

def memory_for(prompt):
    return {"text": "", "cache": DynamicCache()}      # for now: always empty

def read(tokens, cache):    # run the model. It adds the tokens to the cache
    # inputs 2 and 3 stay empty (None), input 4 is the cache
    out = model(torch.tensor([tokens]), None, None, cache, logits_to_keep=1)
    return out.logits[0, -1]             # one score for every possible token

def write(prompt, temperature=0.7, top_p=0.9, limit=400):
    memory = memory_for(prompt)
    new = tok.encode(prompt[len(memory["text"]):])    # tokens to read first
    out, text = [], ""
    for i in range(limit):
        logits = read(new, memory["cache"])
        memory["text"] = prompt + text       # this text is in the cache now
        token = pick(logits, temperature, top_p)
        if token == tok.eos_token_id:
            break
        out.append(token)
        new = [token]  #? the cache knows the rest. What must the model read?
        old, text = text, tok.decode(out).rstrip("\ufffd")  # no half letters
        yield text[len(old):]                # hand out the new piece at once

def show(pieces, width=70):                  # print the pieces as they come
    used = 0
    for piece in pieces:
        if used + len(piece) > width and piece.startswith(" "):
            print()
            piece, used = piece[1:], 0
        print(piece, end="", flush=True)
        used = 0 if "\n" in piece else used + len(piece)
    print()

def template(messages):
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)

prompt = template([{"role": "user", "content":
                    "Give me three ideas for a rainy Sunday."}])
show(write(prompt))
# %% [see]
# The words appear one after the other:
#
# {out:1}
#
# Not every idea is a good one. A picnic in the rain? This is a very small model, so do not trust its facts or its advice.
# %% [step] Two knobs: temperature and top-p
# Until now, `pick` always takes the most likely token. So the same question always gets the same answer.
#
# Write the real sampler from [Chapter 14](14-sampling.html). Divide the logits by the temperature, then softmax. Sort the tokens, and keep only the top ones that together reach top-p. Then draw one.
# %% [code]
def pick(logits, temperature, top_p):
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, 0)  #? softmax, with temperature
    probs, ids = probs.sort(descending=True)
    before = probs.cumsum(0) - probs     # total of all more likely tokens
    keep = before < top_p  #? which tokens stay? compare before with top_p
    return int(ids[torch.multinomial(probs * keep, 1)])

torch.manual_seed(0)
prompt = template([{"role": "user", "content":
                    "Write one sentence about a cat on the moon."}])
for temperature, top_p in [(0, 1), (0.8, 0.9), (1.5, 1)]:
    print(f"--- temperature {temperature}, top-p {top_p}")
    show(write(prompt, temperature, top_p, limit=40))
    show(write(prompt, temperature, top_p, limit=40))
# %% [see]
# Each setting gets two tries, with at most 40 tokens each:
#
# {out:1}
#
# At temperature 0, both tries are the same. At 0.8 you get two different cats. At 1.5, without top-p, the unlikely tokens take over and the text falls apart.
# %% [step] Hold a stopwatch
# How fast is it? Measure the two numbers from this chapter: the time to first token, and the tokens per second after that. They will stand under every answer in the app.
#
# Then have a longer chat. As in every chat app, the whole conversation is sent again with each question. Watch the time to first token. This takes a minute, or a few minutes on a slow laptop.
# %% [code]
def answer(messages, temperature=0.7, top_p=0.9, limit=400):
    start = first = last = time.time()
    n = 0
    for piece in write(template(messages), temperature, top_p, limit):
        last = time.time()
        if n == 0:
            first = last
        n += 1
        yield {"text": piece}
    wait = first - start  #? time to first token: from start to first
    seconds = max(last - first, 1e-9)   # never 0, even for a one-word answer
    speed = (n - 1) / seconds  #? the n - 1 later tokens, per second
    yield {"wait": round(wait, 2), "speed": round(speed, 1), "tokens": n}

def chat(questions):
    torch.manual_seed(0)
    messages, waits = [], []
    for question in questions:
        messages.append({"role": "user", "content": question})
        *pieces, info = answer(messages, limit=200)
        text = "".join(p["text"] for p in pieces)
        messages.append({"role": "assistant", "content": text})
        waits.append(info["wait"])
        print(f"question {len(waits)}: first token after {info['wait']:.2f} s, "
              f"then {info['speed']:.0f} tokens per second")
    return messages, waits

questions = ["Tell me a story about a fox and a bear."]
questions += ["What happens next?"] * 5
messages1, waits1 = chat(questions)
# %% [see]
# {out:1}
#
# The longer the chat, the longer you wait for the first token. (Other programs on your computer can make a single number jump up or down.) After a long talk this gets really annoying. Why does it happen?
# %% [step] Never read the same text twice
# For each question, the model reads the complete chat from the start, although it has seen almost all of it before. The cache with all that work is thrown away after every answer.
#
# So keep it. This is prefix caching from [Chapter 12](12-kv-cache.html#prefix-caching-never-prefill-the-same-tokens-twice). If the new prompt starts with exactly the text that is in the cache, the model only needs to read the rest. If not, start with an empty cache.
#
# `write` already skips everything in `memory["text"]`. You only write the check.
# %% [code]
last = {"text": "", "cache": DynamicCache()}

def memory_for(prompt):
    # does the new prompt start with the text that is in the cache?
    known = prompt.startswith(last["text"])  #? use prompt.startswith(...)
    if known is not True or prompt == last["text"]:
        last.update(text="", cache=DynamicCache())     # no: start again
    return last

messages2, waits2 = chat(questions)

turns = range(1, len(questions) + 1)
plt.figure(figsize=(7, 3.4))
plt.bar([t - 0.2 for t in turns], waits1, 0.4, color="#d64545",
        label="read everything again")
plt.bar([t + 0.2 for t in turns], waits2, 0.4, color="#2f9e6e",
        label="keep the cache")
plt.xlabel("question")
plt.ylabel("seconds")
plt.title("How long until the first token?")
plt.legend()
plt.show()
# %% [see]
# {out:1}
#
# {img:1 Bars for six questions. When everything is read again, the wait grows as the chat gets longer. When the cache is kept, it stays short}
#
# Now the wait stays short, also when the chat gets longer. That is one simple check, and a cache that you do not throw away.
# %% [step] The page
# This is the page that the browser will show. It is all given, so just run the cell. You do not need to read it now.
#
# It does three things. It sends the whole chat and the two slider values to your server. It adds each new piece of text to the answer as soon as it arrives. And it shows your two numbers under the answer.
# %% [code]
PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>My private chat</title>
<style>
* { box-sizing: border-box; font: 16px/1.5 system-ui, sans-serif; }
body { margin: 0 auto; max-width: 760px; height: 100vh; display: flex;
  flex-direction: column; color: #1f2433; background: #f3f1fa; }
header, form { padding: 14px 20px; background: #fff; }
header { display: flex; align-items: center; gap: 14px; }
h1 { margin: 0; font-size: 19px; font-weight: 700; }
header span { flex: 1; font-size: 13px; color: #2f9e6e; }
main { flex: 1; overflow-y: auto; padding: 20px; display: flex;
  flex-direction: column; }
main div { max-width: 85%; white-space: pre-wrap; }
.you, .bot { padding: 10px 15px; border-radius: 18px; }
.you { align-self: flex-end; background: #7b5cd6; color: #fff; }
.bot { align-self: flex-start; background: #fff; margin-top: 10px; }
.bot:empty::before { content: "reading ..."; color: #a5abbb; }
.info { font-size: 13px; color: #5a6b8c; margin: 4px 0 18px 15px; }
form { display: grid; grid-template-columns: 1fr 1fr 90px; gap: 10px 20px; }
label, output { font-size: 13px; color: #5a6b8c; }
[type=range] { width: 100%; accent-color: #7b5cd6; }
#text { grid-column: 1 / 3; padding: 9px 14px; border-radius: 12px;
  border: 1px solid #d5d0e8; outline-color: #7b5cd6; }
button { border: 0; border-radius: 12px; padding: 8px 16px;
  background: #7b5cd6; color: #fff; }
button:disabled { opacity: .4; }
header button { background: #ece8f8; color: #7b5cd6; }
</style>
<header><h1>My private chat</h1><span>runs only on this computer</span>
<button onclick="location.reload()">New chat</button></header>
<main></main>
<form>
<label>Temperature <output></output><input type="range" id="temperature"
  min="0" max="1.5" step="0.1" value="0.7"></label>
<label>Top-p <output></output><input type="range" id="top_p"
  min="0.1" max="1" step="0.05" value="0.9"></label><i></i>
<input id="text" placeholder="Write a message" autocomplete="off" autofocus>
<button id="send">Send</button>
</form>
<script>
const $ = (name) => document.querySelector(name), messages = [];
for (const knob of document.querySelectorAll("[type=range]")) {
  knob.oninput = () => knob.previousSibling.textContent = knob.value;
  knob.oninput();
}
function add(kind, text) {
  const box = document.createElement("div");
  box.className = kind;
  box.textContent = text;
  $("main").append(box);
  return box;
}
$("form").onsubmit = async (event) => {
  event.preventDefault();
  const text = $("#text").value.trim();
  if (!text || $("#send").disabled) return;
  $("#text").value = "";
  $("#send").disabled = true;
  add("you", text);
  messages.push({role: "user", content: text});
  const bot = add("bot", ""), ask = {messages, top_p: +$("#top_p").value,
    temperature: +$("#temperature").value};
  const reply = await fetch("/", {method: "POST", body: JSON.stringify(ask)});
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = "", part; !(part = await reader.read()).done;) {
    const lines = (rest + part.value).split("\n");
    rest = lines.pop();                      // maybe only half a line
    for (const line of lines.map(JSON.parse)) {
      if ("text" in line) bot.textContent += line.text;
      else add("info", `first token after ${line.wait.toFixed(2)} s, then ` +
        `${line.speed.toFixed(0)} tokens per second`);
    }
    $("main").scrollTop = 1e9;
  }
  messages.push({role: "assistant", content: bot.textContent});
  $("#send").disabled = false;
};
</script></html>"""
print("links to other websites in this page:", PAGE.count("http"))
# %% [see]
# {out:1}
#
# Many web pages load fonts, scripts or trackers from other companies. This one loads nothing.
# %% [step] The server
# A web server is a program that waits for visitors. When the browser asks for the page (GET), it sends `PAGE`. When the page sends a chat (POST), it runs your `answer` and sends every piece at once, as one line of text. This is streaming.
#
# Two details matter. The address `127.0.0.1` means "this computer", so no other computer can connect. And the lock lets only one answer run at a time, because there is only one cache.
# %% [code]
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

lock = threading.Lock()

class App(BaseHTTPRequestHandler):
    def do_GET(self):                    # the browser wants the page
        self.start("text/html; charset=utf-8")
        self.wfile.write(PAGE.encode())

    def do_POST(self):                   # the page sends the whole chat
        size = int(self.headers["Content-Length"])
        ask = json.loads(self.rfile.read(size))
        self.start("application/x-ndjson")
        with lock:                       # only one answer at a time
            for event in answer(**ask):
                line = json.dumps(event) + "\n"
                #?[ send this line now: self.wfile.write(...), as in do_GET
                self.wfile.write(line.encode())
                #?]

    def start(self, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()

    def log_message(self, *args):        # do not print every visit
        pass

port = 8000
if socket.socket().connect_ex(("127.0.0.1", port)) == 0:
    port = 0                             # 8000 is taken: use any free port
server = ThreadingHTTPServer(("127.0.0.1", port), App)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"your app: http://localhost:{server.server_port}")
# %% [see]
# {out:1}
#
# The server now runs in the background. If something else on your computer already uses 8000, you see a different number.
# %% [step] Test it, then open it
# First a test without a browser. Python plays the visitor: it asks for the page, sends one question, and prints each line with the time when it arrived.
# %% [code]
url = f"http://127.0.0.1:{server.server_port}"
page = urllib.request.urlopen(url).read().decode()
print("the page arrives:", page == PAGE)

ask = {"messages": [{"role": "user", "content": "Is the moon a planet?"}],
       "temperature": 0}
start = time.time()
for line in urllib.request.urlopen(url, json.dumps(ask).encode()):
    print(f"{time.time() - start:.2f} s  {line.decode().strip()}")
# %% [see]
# {out:1}
#
# The pieces come one by one, not all together at the end. If no pieces arrive, look at your line in `do_POST` again.
#
# Now open the address from step 6 in your browser, and say hello to your app. Ask a second question, and look at the time to first token. Move the sliders. When you like it, show it to a friend.
# %% [step] Switch it off
# Do this when you have finished chatting. To start again, run the cell of step 6.
# %% [code]
server.shutdown()
server.server_close()
print("the server is off")
# %% [see]
# {out:1}
# %% [play]
# - **Make it yours.** Change the title in `PAGE`, and replace the purple `#7b5cd6` with your favorite color. Then run steps 5 and 6 again.
# - **Give it a character.** In `template`, use `[{"role": "system", "content": "You are a friendly pirate."}] + messages` instead of `messages`.
# - **Use it for something private.** Switch off your Wi-Fi, paste a letter or a page of your diary, and ask for a summary. How good is it? The whole chat must stay under 8,192 tokens.
# - **Save a wild answer.** Set the temperature to 1.5 and top-p to 1. Then move only top-p down, step by step. When does the text make sense again?
# - **Show the memory.** Add the number of tokens in the chat to the last line of `answer`, and draw a small bar on the page that fills up until 8,192.
# - **Add a stop button.** Look up `AbortController` for the page. What should happen to the cache when an answer stops in the middle?
# %% [end]
# You built a small version of what runs behind every chat app: a loop that writes tokens, a sampler, a cache that is used again, and a stream of small pieces to the browser. The big services add thousands of users and many GPUs, and the scheduler from this chapter decides who goes next. [Chapter 16](16-life-of-a-request.html) follows one request through all of it.
