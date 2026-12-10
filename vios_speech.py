"""Local-only ViOS speech runtime; no cloud, no automatic model download."""
import argparse
import json
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlsplit

MAX = 600 * 16000 * 4
ROOT = Path(__file__).resolve().parent / "docs"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    model_dir = args.model.resolve()
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        if not (model_dir / name).is_file():
            p.error("Missing " + name)
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import boxspeech
    model = boxspeech.load(str(model_dir), device="cpu", backend="sherpa", precision="int8", decoding="beam", num_threads=args.threads)
    lock = threading.Lock()
    hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    origins = {"http://" + h for h in hosts}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(ROOT), **kw)
        def valid_host(self):
            return self.headers.get("Host") in hosts
        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()
        def reply(self, obj, status=200):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if not self.valid_host():
                return self.reply({"error":"Host rejected"}, 403)
            if urlsplit(self.path).path == "/api/health":
                return self.reply({"ready":True, "schema":"vios.speech/1", "backend":"sherpa"})
            return super().do_GET()
        def do_POST(self):
            if not self.valid_host() or self.headers.get("Origin") not in origins:
                return self.reply({"error":"Origin rejected"}, 403)
            if self.path != "/api/transcribe":
                return self.reply({"error":"Not found"},404)
            if self.headers.get("Content-Type") != "application/octet-stream":
                return self.reply({"error":"PCM float32 required"},415)
            try:
                n = int(self.headers.get("Content-Length","0"))
                if n < 4 or n > MAX or n % 4:
                    return self.reply({"error":"Invalid PCM size"},413)
                self.connection.settimeout(30)
                b = self.rfile.read(n)
                if len(b) != n:
                    raise ValueError("Incomplete PCM")
                x = np.frombuffer(b,dtype="<f4")
                if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.01:
                    raise ValueError("Invalid PCM samples")
                with lock:
                    result = model.transcribe_segments(x, batch_size=1, max_segment_s=15)
                return self.reply({"segments":result})
            except Exception as e:
                return self.reply({"error":str(e)},400)
    print(f"ViOS Speech: http://127.0.0.1:{args.port}/")
    ThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()

if __name__ == "__main__":
    main()
