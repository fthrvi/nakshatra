#!/usr/bin/env python3
"""engine_tokenizer_daemon.py — client.py's --tokenizer-socket protocol, for archs the llama_cpp PYTHON wheel
cannot load yet (qwen4exp). Tokenize = the engine build's own `llama-tokenize`; detokenize = the GGUF vocab
(GPT-2 byte-level BPE, as Qwen). Test/bring-up shim: no idle timeout, one process per model.

    engine_tokenizer_daemon.py MODEL.gguf SOCKET --engine-bin <llama.cpp>/build/bin     (gguf-py importable)
"""
import json, os, socketserver, subprocess, sys
from gguf import GGUFReader
model, sock = sys.argv[1], sys.argv[2]
BIN = os.path.join(sys.argv[sys.argv.index("--engine-bin") + 1], "llama-tokenize")
r = GGUFReader(model)
f = r.fields["tokenizer.ggml.tokens"]
toks = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
def detok(ids):
    out = b""
    for i in ids:
        t = toks[i]
        out += bytes(u2b[c] for c in t) if all(c in u2b for c in t) else t.encode()   # specials are literal text
    return out.decode("utf-8", errors="replace")
def tok(text):
    p = subprocess.run([BIN, "-m", model, "--ids", "--no-bos", "-p", text], capture_output=True, text=True,
                       env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(BIN)})
    return json.loads(p.stdout.strip().splitlines()[-1])
class H(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            q = json.loads(line)
            try:
                resp = {"ids": tok(q["text"])} if q["op"] == "tokenize" else {"text": detok(q["ids"])}
            except Exception as e:
                resp = {"error": repr(e)}
            self.wfile.write((json.dumps(resp) + "\n").encode()); self.wfile.flush()
if os.path.exists(sock): os.unlink(sock)
socketserver.ThreadingUnixStreamServer(sock, H).serve_forever()
