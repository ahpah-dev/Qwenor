<p align="center"><img src="assets/logo.svg" width="120" alt="Qwenor logo"></p>
<h1 align="center">Qwenor</h1>
<p align="center">Run <b>Qwen4-35B-A3B</b> fast on a 12 GB GPU with llama.cpp.<br>A VRAM-aware engine manager and a Qwen-style chat UI, in one local app.</p>

## Why

Qwen4-35B-A3B is a 35B mixture-of-experts model with only 3B active parameters, but the weights (~19 to 25 GB at 3 to 4 bit) don't fit in 12 GB. The trick is to keep the small, hot tensors (attention, shared experts, KV cache) on the GPU and spread the routed experts between GPU and CPU. Qwenor does that math for you:

- **Reads the GGUF header** and measures the exact bytes of every expert, dense and engram tensor.
- **Reads free VRAM** from `nvidia-smi` and picks the largest `--n-cpu-moe` split that fits, after KV cache, compute buffers and a safety margin.
- **Launches `llama-server`** with the flags Qwen4 wants: flash attention, quantized KV cache, lazy-mmap engram on SSD (`-ot per_layer_token_embd=CPU`), optional MTP speculative decoding.
- **Warns** when CPU-side experts won't fit in RAM.
- **Chat UI** with streaming, collapsible thinking, effort control (`off / low / high / xhigh`), Qwen's recommended sampling per mode, markdown + code highlighting, saved history, live tokens/s.

## Quick start

Requirements: Node 20+ and an NVIDIA GPU. Qwenor installs the llama.cpp engine for you: on first launch it downloads the newest prebuilt release (CUDA 13.5 on NVIDIA, which covers Blackwell; Vulkan or Metal elsewhere) into `./engine`. Use **Update llama.cpp engine** in the Engine panel to refresh it, or point the panel at your own `llama-server`.

```bash
git clone https://github.com/ahpah-dev/Qwenor && cd Qwenor
npm install
npm start          # http://localhost:3000
```

Open the app, click the engine card (bottom left), then:

1. Wait for the engine install to finish (first launch only).
2. **Download a model**: pick the standard **Qwen4-35B-A3B** (Unsloth) or the built-in **Uncensored** variant (community abliterated build, [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)). The quant that suits your VRAM/RAM is flagged. Or drop any `.gguf` into `./models`.
3. **Start engine**, then chat. **Benchmark** shows median generation and prompt-processing speeds across three different 64-token completions after warm-up.

### Tune inference speed

With the engine stopped, open **Engine → Performance** and choose a benchmark:

- **Tune generation** compares CPU thread counts, GPU expert-cache sizes for partly offloaded MoE models, and MTP.
- **Tune prompts** compares physical microbatch sizes on longer, uncached documents. Use it when you spend time waiting for the first token after sending a long chat or code excerpt. Changing the microbatch can also change how many experts fit in VRAM.

Qwenor reloads the model for each trial. It saves a setting only when the median speed for the selected benchmark improves by more than 3%. Allow several minutes, then start the engine to use the result. Cancel keeps your previous settings.

The tuner preserves your model, context length, KV precision and CPU layer override. **GPU expert cache (MiB)** can also be set manually. The planner reserves space for this cache alongside the permanently resident experts. Run the tuner again after changing model, context or hardware.

### Connect a coding agent

Start the engine, open **Engine → Coding agents**, enter the project folder you want the agent to work in, and click **Claude Code**, **Pi**, **Qwen Code**, or **OpenCode**. Qwenor launches the installed CLI in a new terminal on the host. The project folder defaults to the directory where Qwenor started. Each CLI must be on the server's PATH.

The connectors use the loaded model's `qwenor` alias and the configured `LLAMA_PORT`. Claude Code uses llama-server's native Anthropic Messages endpoint. Pi, Qwen Code and OpenCode use its OpenAI-compatible endpoint. Qwenor keeps agent profiles in `data/agents` (or under `QWENOR_DATA`). An agent may ask you to trust the project on first launch.

Environment: `PORT` (3000), `LLAMA_PORT` (8181), `LLAMA_SERVER`, `QWENOR_MODELS`, `QWENOR_MODEL_DIRS`, `QWENOR_DATA`, `HF_TOKEN`.

> The uncensored variant is a third-party fine-tune with refusal behavior removed. It is not made or endorsed by the Qwen team; you are responsible for how you use its output.

## Tuning tips (12 GB)

- **Context** is cheap on Qwen4 (only 10 of 40 layers use full attention), but every GB of KV is a GB fewer experts on the GPU. 32K is a good default.
- **KV cache `q8_0`** halves KV memory with negligible quality loss.
- **MTP** speeds up decoding when experts live on the GPU; with heavy CPU offload it may not help. Toggle it and Benchmark.
- **Quant choice**: 16 GB RAM machines do best with UD-IQ3_S / UD-Q3_K_XL; 32 GB+ can run UD-Q4_K_XL or higher. The 11.5 GB engram shard is read from SSD on demand and does not use RAM or VRAM.

## Development

```bash
npm test    # GGUF parser + planner tests on a synthetic model
```

`test/fake-llama.*` is a stand-in `llama-server` for trying the UI without a GPU: set its path in the Engine panel.

Layout: `server/` (Express API, GGUF reader, planner, engine manager), `web/` (vanilla ES modules, no build step), `assets/logo.svg`.

## License

[Unlicense](LICENSE): public domain.
