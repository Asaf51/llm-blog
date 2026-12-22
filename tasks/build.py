"""Builds the book's tasks. One source file (src/KEY.py) becomes:
  KEY.ipynb           starter notebook with blanks to fill in
  KEY-solution.ipynb  the same notebook, solved and executed
  img/KEY-*.png       pictures from the executed notebook
  the task section inside the chapter page

Usage:  python tasks/build.py KEY [KEY ...]     (add --no-run to reuse the last execution)
Needs:  pip install nbclient nbformat ipykernel, plus the packages the task uses.

Source format: cells start with "# %% [kind] title". Kinds: meta (JSON), intro, step, code, see, play, end.
  text cells use a small Markdown subset. In a "see" cell, {out:N} shows the text output of the
  latest code cell above it, {img:N alt text} its Nth picture and {file:name alt} a file it wrote.
  blanks in code:   x = a + b  #? question        ->   x = ...  # question
                    #?[ question  ... lines ...  #?]   ->   ...  # question
"""
import base64, html, io, json, keyword, os, re, shutil, sys, tokenize
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

def parse(key):
    cells = []
    for line in open(f"{HERE}/src/{key}.py", encoding="utf-8"):
        m = re.match(r"# %% \[(\w+)\]\s*(.*)", line)
        if m: cells.append([m[1], m[2].strip(), []])
        elif cells: cells[-1][2].append(line.rstrip("\n"))
    out = []
    for kind, title, lines in cells:
        if kind != "code": lines = [re.sub(r"^# ?", "", l) for l in lines]
        out.append((kind, title, "\n".join(lines).strip("\n")))
    for kind, title, body in out:
        for l in (starter(body) + "\n" + solved(body)).split("\n") if kind == "code" else []: assert len(l) <= 80, f"{key}: code line longer than 80 characters: {l}"
    return out

def starter(code):
    out, skip = [], False
    for l in code.split("\n"):
        ind = re.match(r"\s*", l)[0]
        if l.strip().startswith("#?["): out.append(f"{ind}...  # {l.strip()[3:].strip()}"); skip = True
        elif l.strip() == "#?]": skip = False
        elif skip: continue
        elif "  #? " in l:
            body, q = l.split("  #? ", 1)
            m = re.match(r"(\s*(?:return\b|(?:[^=()]|\([^=]*\))+?(?:[-+*/@]?=)(?!=)))\s*\S", body)
            assert m, "cannot make a blank from: " + l
            out.append(f"{m[1]} ...  # {q}")
        else: out.append(l)
    return "\n".join(out)

def solved(code):
    return "\n".join(l.replace("  #? ", "  # ") for l in code.split("\n") if not re.match(r"\s*#\?[\[\]]", l))

def highlight(code):
    out, pos, lines = [], (1, 0), code.split("\n")
    esc = lambda s: html.escape(s, quote=False)
    def text(a, b):
        if a[0] == b[0]: return lines[a[0]-1][a[1]:b[1]]
        return "\n".join([lines[a[0]-1][a[1]:]] + lines[a[0]:b[0]-1] + [lines[b[0]-1][:b[1]] if b[0] <= len(lines) else ""])
    try:
        prev = ""
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER): continue
            name = tokenize.tok_name[t.type]
            c = "c" if t.type == tokenize.COMMENT else "s" if "STRING" in name else "n" if t.type == tokenize.NUMBER else \
                "k" if t.type == tokenize.NAME and keyword.iskeyword(t.string) else "f" if prev in ("def", "class") else None
            out.append(esc(text(pos, t.start))); s = esc(text(t.start, t.end))
            out.append(f'<span class="{c}">{s}</span>' if c else s); pos, prev = t.end, t.string
        return "".join(out).rstrip()
    except (tokenize.TokenError, IndentationError): return esc(code)

def inline(s):
    keep = []
    def code(m): keep.append(f"<code>{html.escape(m[1], quote=False)}</code>"); return f"\0{len(keep)-1}\0"
    s = html.escape(re.sub(r"`([^`]+)`", code, s), quote=False)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s); s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*", r"<em>\1</em>", s)
    s = re.sub(r'(^|[\s(])"', r"\1“", s).replace('"', "”").replace("'", "’")
    s = re.sub(r"href=”([^”]*)”", r'href="\1"', re.sub(r"href=“([^”]*)”", r'href="\1"', s))
    return re.sub(r"\0(\d+)\0", lambda m: keep[int(m[1])], s)

def blocks(md, special=lambda s: None):
    out = []
    for b in re.split(r"\n\s*\n", md.strip()):
        ls = b.split("\n"); sp = special(b.strip())
        if sp is not None: out.append(sp)
        elif all(re.match(r"[-*] |  ", l) for l in ls): out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in re.split(r"\n[-*] ", "\n" + b)[1:]) + "</ul>")
        elif all(re.match(r"\d+\. |  ", l) for l in ls): out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in re.split(r"\n\d+\. ", "\n" + b)[1:]) + "</ol>")
        elif b.strip(): out.append(f"<p>{inline(' '.join(l.strip() for l in ls))}</p>")
    return "\n".join(out)

def shown(outs, which):
    t = "".join(o.text for o in outs if o.output_type == "stream") or next(o.data["text/plain"] for o in outs if "data" in o)
    ls = t.rstrip().split("\n"); a, _, z = which.partition("-")
    return "\n".join(ls[int(a)-1:int(z)] if z else ls)

def build(key, run=True):
    cells = parse(key); meta = json.loads(next(c for k, _, c in cells if k == "meta")); slug = meta["slug"]
    page = f"{ROOT}/{meta['page']}"; nb = [nbformat.v4.new_notebook(), nbformat.v4.new_notebook()]
    for i, n in enumerate(nb):
        n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        step = 0
        n.cells.append(nbformat.v4.new_markdown_cell(f"# {meta['title']}\n\n" + ("*This is the solved version.*\n\n" if i else "") + f"From the book *How LLMs Really Work*, [{meta['label']}](../{meta['page']}). Time: {meta['time']}. Needs: {meta['needs']}."))
        for kind, title, body in cells:
            clean = re.sub(r"\{(out|img|file):[^}]*\}\n*", "", body).strip().replace("](", "](../").replace("](../http", "](http")
            if kind == "code": n.cells.append(nbformat.v4.new_code_cell(solved(body) if i else starter(body)))
            elif kind == "step": step += 1; n.cells.append(nbformat.v4.new_markdown_cell(f"## Step {step}. {title}\n\n{clean}"))
            elif kind == "see" and (clean or "{out:" in body):
                n.cells.append(nbformat.v4.new_markdown_cell("**You should see:** " + clean)); n.cells[-1].metadata["see"] = body
            elif kind == "play": n.cells.append(nbformat.v4.new_markdown_cell("## Play with it\n\n" + clean))
            elif kind in ("intro", "end") and clean: n.cells.append(nbformat.v4.new_markdown_cell(clean))
    for n in nb:
        for j, c in enumerate(n.cells): c["id"] = f"c{j}"
    sol = f"{HERE}/{slug}-solution.ipynb"; os.makedirs(f"{HERE}/img", exist_ok=True)
    if run:
        work = f"/tmp/task-{key}"; os.makedirs(work, exist_ok=True)
        NotebookClient(nb[1], timeout=7200, coalesce_streams=True, kernel_name="python3", resources={"metadata": {"path": work}}).execute()
        for f in meta.get("files", []): shutil.copy(f"{work}/{f}", f"{HERE}/img/{key}-{f}")
        for c in nb[1].cells:
            c.metadata.pop("execution", None)
            if c.cell_type == "code": c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
        nbformat.write(nb[1], sol)
    else:
        # new text, old results: only allowed if the code has not changed
        old = [c for c in nbformat.read(sol, 4).cells if c.cell_type == "code"]; new = [c for c in nb[1].cells if c.cell_type == "code"]
        assert [c.source for c in old] == [c.source for c in new], f"{key}: the code has changed, build it without --no-run"
        for c, o in zip(new, old): c.outputs, c.execution_count = o.outputs, o.execution_count
    # the starter shows the expected text output, so readers can compare
    seen = -1; solved_codes = [c for c in nb[1].cells if c.cell_type == "code"]
    for c in nb[0].cells:
        if c.cell_type == "code": seen += 1; continue
        body = c.metadata.pop("see", None)
        if body is None: continue
        fill = lambda m: "```text\n" + shown(solved_codes[seen].outputs, m[1]) + "\n```"
        body = re.sub(r"\{(img|file):[^}]*\}\n*", "", re.sub(r"\{out:(\S+?)\}", fill, body)).strip()
        c.source = "**You should see:**" + ("\n\n" if body.startswith("```") else " ") + body.replace("](", "](../").replace("](../http", "](http")
    for c in nb[1].cells: c.metadata.pop("see", None)
    nbformat.write(nb[1], sol)
    nbformat.write(nb[0], f"{HERE}/{slug}.ipynb")
    codes = [c for c in nb[1].cells if c.cell_type == "code"]; H = []; ci = -1; steps = 0; opened = False; pics = 0
    def special(outs):
        def f(b):
            nonlocal pics
            m = re.fullmatch(r"\{(out|img|file):(\S+?)(?:\s+(.*?))?\}", b, re.S)
            if not m: return None
            if m[1] == "out":
                return f'<pre class="task-out">{html.escape(shown(outs, m[2]), quote=False)}</pre>'
            alt = html.escape(m[3] or "", quote=True)
            if m[1] == "file": return f'<img class="task-img" src="tasks/img/{key}-{m[2]}" alt="{alt}" loading="lazy">'
            png = [o.data["image/png"] for o in outs if "data" in o and "image/png" in o.data][int(m[2])-1]; pics += 1; name = f"{key}-{pics}.png"
            open(f"{HERE}/img/{name}", "wb").write(base64.b64decode(png)); return f'<img class="task-img" src="tasks/img/{name}" alt="{alt}" loading="lazy">'
        return f
    allouts = [o for c in codes for o in c.outputs]
    def close():
        nonlocal opened
        if opened: H.append("</li>"); opened = False
    H.append('<div class="build-meta">\n  <span><b>Time</b>%s</span>\n  <span><b>Needs</b>%s</span>\n  <span><b>You get</b>%s</span>\n</div>' % tuple(inline(meta[k]) for k in ("time", "needs", "get")))
    H.append(f'<p><a class="btn primary task-get" href="tasks/{slug}.ipynb" download>Get the notebook</a> <a class="btn task-get" href="tasks/{slug}-solution.ipynb" download>Solved version</a></p>\n<p class="small muted">First time with a notebook? <a href="index.html#notebooks">Here is how to open one.</a></p>')
    for kind, title, body in cells:
        if kind == "intro": H.insert(0, blocks(body, special(allouts)))
        elif kind == "step":
            if not steps: H.append('<ol class="milestones">')
            close(); steps += 1; opened = True; H.append(f'<li>\n<div class="ms-title">{inline(title)}</div>\n{blocks(body)}')
        elif kind == "code":
            ci += 1; a, b = starter(body), solved(body); H.append(f"<pre><code>{highlight(a)}</code></pre>")
            if a != b.replace("", ""): H.append(f'<details class="deep-dive task-solution"><summary>Show the solution</summary>\n<pre><code>{highlight(b)}</code></pre>\n</details>') if "#?" in body else None
        elif kind == "see": H.append(f'<div class="task-see"><b>You should see</b>\n{blocks(body, special(codes[ci].outputs))}\n</div>')
        elif kind in ("play", "end"):
            close()
            if steps and "</ol><!--steps-->" not in H: H.append("</ol><!--steps-->")
            H.append(("<h3>Play with it</h3>\n" if kind == "play" else "") + blocks(body, special(allouts)))
    close()
    if "</ol><!--steps-->" not in H: H.append("</ol><!--steps-->")
    if not meta.get("project"): H.append(f'<p class="small muted">Want something much bigger? The <a href="advanced-projects.html#adv-{key}">advanced project</a> for this chapter takes days, not an hour.</p>')
    frag = "\n".join(H).replace("<!--steps-->", ""); t = open(page, encoding="utf-8").read(); mark = f"task:{key}"
    kindname = "Big project" if meta.get("project") else "Build it"
    sec = f'<!--{mark}-->\n<section class="build{" project" if meta.get("project") else ""}">\n<h2 id="{"project" if meta.get("project") else "build-it"}"><span class="build-tag">{kindname}</span>{inline(meta["title"])}</h2>\n{frag}\n</section>\n<!--/{mark}-->'
    assert f"<!--{mark}-->" in t, f"{page} has no <!--{mark}--> marker"
    t = re.sub(rf"(?s)<!--{mark}-->.*?<!--/{mark}-->", lambda m: sec, t); open(page, "w", encoding="utf-8").write(t)
    print(f"{key}: {steps} steps, {len(codes)} code cells, {len(re.sub('<[^>]+>', ' ', re.sub(r'(?s)<pre.*?</pre>', ' ', frag)).split())} words -> {meta['page']}")

if __name__ == "__main__":
    for k in [a for a in sys.argv[1:] if not a.startswith("--")]: build(k, "--no-run" not in sys.argv)
