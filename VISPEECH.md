# ViOS BoxSpeech Studio v0.2.0 — research integration

Vietnamese offline speech → CVNSS4.0. Original BoxSpeech code and model license remain unchanged. Long Ngo: integration layer; original ASR: iamdinhthuan / contextboxai. Research/non-commercial only; do not redistribute weights for commercial use. No model binaries are committed.

## Run immediately (native CPU, Chrome interface)
1. Clone this repository, create a Python environment, run `pip install .` while online. On Linux ARM64 use a compatible sherpa-onnx wheel; build upstream runtime if none is available.
2. Download encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt from https://huggingface.co/contextboxai/BoxSpeech-nano into a local directory. Record the exact Hugging Face revision and SHA-256 of each file. No automatic download at inference time.
3. `python vios_speech.py --model /path/to/model`; open http://127.0.0.1:8767/ in Chrome, choose ViOS localhost, check runtime, record or select audio, recognize. Internet can be disconnected. The UI uses same-origin loopback only, raw PCM, no CORS, rejects foreign Origin; no cloud API. Keep server bound to loopback.
4. Native runtime is non-streaming. Audio up to 10 minutes; model batches of 1. ARM64 hardware benchmark pending.

## Pure browser (experimental WASM)
Use upstream sherpa-onnx browser build https://github.com/k2-fsa/sherpa-onnx (reviewed checkout supporting build-wasm-simd-web.sh, Emscripten version indicated upstream). Run `bash scripts/build-wasm.sh /path/to/sherpa-onnx`. It copies JS/WASM and upstream license, records commit and checksums. Serve `python -m http.server 8767 --bind 127.0.0.1 --directory docs`; choose Chrome WASM and the four local INT8 files, load and recognize. Inference uses a dedicated Web Worker, no network ASR. This path requires actual compilation and device testing; no bundled runtime binary or verified ASR benchmark yet. WASM upstream initial memory can be 512 MB; weights size is not RAM size.
On GitHub Pages use source main /docs. Without built runtime assets only text simulation works. Service worker caches shell, then runtime JS/WASM when fetched under service-worker control. Register offline first then load WASM; reload once before disconnecting. Re-select model files after reload. Browser storage eviction can require setup again. Never uses browser Web Speech API. 
## CVNSS4.0 + ViOS
Converter supplied by user v5.0.0-audit-safe preserved; 56 ambiguity groups, canonical decode is not lossless. Raw CQN remains authoritative. ViOS ABI alphabet abcdefghijklmnopqrstuvwxyz + space, value index minus 13, balanced trits order 9,3,1. Unsupported symbols shown verbatim in brackets; uppercase displayed as lowercase trits only (raw text preserved). No claim of native ternary ASR weights.
JSON schema vios.speech/1: source (manual/simulation/wasm/native), converter version, trit ABI, cqn/cvn/cvss, segments with start/end seconds. SRT has segment timestamps, not word alignment. In-browser demo is explicitly labeled.
## Verification
`node -e "const c=require('./docs/cvnss-converter.js'); console.log(c.audit(),c.selfTest()); if(!c.selfTest().ok)process.exit(1)"`
`node --check docs/studio.js`, `node --check docs/asr-worker.js`, `python -m py_compile vios_speech.py`. Run ASR with actual model, then disable Wi-Fi and repeat. Test Vietnamese speech, silence, long recordings, Chrome permission failure; measure WER, RTF and peak RAM on Orange Pi Zero 3 4GB and Windows. No claim of native/WASM parity without benchmark.
