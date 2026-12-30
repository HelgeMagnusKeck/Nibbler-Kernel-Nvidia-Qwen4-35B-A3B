<h1><img src="docs/readme/title.svg" width="867" height="56" alt="Nibbler Kernel, Qwen4-35B-A3B. CUDA engine for the Nibbler server · RTX Spark and DGX Spark · nvidia/Qwen4-35B-A3B-NVFP4"></h1>

**Kernel for the [Nibbler Server](https://github.com/HelgeMagnusKeck/Nibbler).** Runs Qwen4-35B-A3B on NVIDIA N1X and GB10.

<p align="center">
  <img src="docs/readme/stats.svg" alt="Qwen4 NVFP4 on the RTX Spark (Windows) and DGX Spark (Linux), 64 or 128 GB; 1,376 tok/s rewriting a C++ file, 629 tok/s editing a file, 264 tok/s writing new code, 1,122 tok/s with 32 requests at once (626 with 8), 16,126 tok/s prefill at its peak, 433 tok/s mean speed of 15 writing tests; nvidia/Qwen4-35B-A3B-NVFP4, NVIDIA&#39;s NVFP4 checkpoint, the one Nibbler runs: GPQA Diamond 86.7 (BF16 86.5), KL divergence to BF16 on code 0.0275 (llama.cpp 0.0299)" width="100%">
</p>

<div align="center">

<sub>Speeds of the RTX Spark laptop, Ultra mode off ([BENCHMARKS.md](BENCHMARKS.md)). Compared with Basalt 0.12.0 and llama.cpp b13358 on the same laptop; newer versions of llama.cpp exist.</sub>

</div>

This kernel lets the Nibbler server (the repository Nibbler) run Qwen4-35B-A3B in NVIDIA's 4-bit format NVFP4,
with the DFlash 2 drafter, on the GPU of the RTX Spark (N1X) and of the DGX Spark (GB10): compute capability 12.1, 48
SMs, memory shared with the processor.

## Features

**Fast**

- **Drafts, chosen every round.** The DFlash 2 drafter guesses the next 7 tokens. Where a reply copies the prompt, up to
  127 are taken from there. The model checks every one of them.
- **Long prompts at up to 16,000 tokens per second,** in number formats made for reading.
- **Up to 32 requests at once,** 8 with the standard options.
- **A cache for conversations.** An agent sends its whole conversation with every request; only what is new is read.

**Made for coding agents**

- **Up to 1,048,576 tokens of context,** the most the model can take.
- **Thinking levels** off, low, high and xhigh.
- **Tool calls,** and replies held to a JSON schema.
- **Pictures and video.** A picture takes one token for every 32 x 32 pixels, a video is looked at twice a second. What
  was seen once stays in a cache, so a conversation that sends its pictures again does not wait for them.

The server adds the rest: the OpenAI and Anthropic APIs, the dashboard and the installer.

## Speed

Tokens per second on a laptop with the RTX Spark, each engine alone on it, with the same tests. All three run the model
in 4 bits with the DFlash 2 drafter.

```
Reading a prompt of 32K tokens     (█ = 400 tok/s)
  llama.cpp   ██████ 2,547
  Basalt      █████████████████████ 8,512
  Nibbler     ███████████████████████████████████████ 15,698

Reading a prompt of 1M tokens     (█ = 400 tok/s)
  llama.cpp   out of GPU memory
  Basalt      ████████████ 4,823
  Nibbler     ███████████████████████ 9,375

Writing new code     (█ = 10 tok/s; ▒ = spread over C++ / C# / JS)
  llama.cpp   ██████ 57-58
  Basalt      ███████████████████▒▒▒▒ 186-233
  Nibbler     ██████████████████████▒▒▒▒ 217-264

Rewriting a whole file     (█ = 40 tok/s; ▒ = spread over C++ / C# / JS)
  llama.cpp   ██ 74-81
  Basalt      ████████▒ 311-363
  Nibbler     ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 570-1,376

Writing prose, mean of 6 tests     (█ = 5 tok/s)
  llama.cpp   ██████████ 48
  Basalt      ████████████████████████████████ 159
  Nibbler     █████████████████████████████████████ 186

8 requests at once, all together     (█ = 20 tok/s)
  llama.cpp   ███████ 134
  Basalt      ███████████████████████████ 532
  Nibbler     ███████████████████████████████ 626
```

Files are rewritten so fast because most of the reply is copied from the prompt. [BENCHMARKS.md](BENCHMARKS.md) has every
test, the settings and the versions of the other two.

## Quality

The speed does not come from a smaller model. The experts, the largest part of it, are used in NVIDIA's own 4 bits, as
they were published. The other layers run in 4 or 8 bits where a measurement allowed it.

How far is the result from Qwen's original model in 16 bits? The mean KL divergence says how much the probabilities of
the next token differ, over 16,376 positions of each text:

```
Distance from the original model, lower is closer     (█ = 0.002)
  Prose   llama.cpp, NVIDIA's 4 bits   ██████████████████████████████████████ 0.0764
          Nibbler                      ████████████████████████████████ 0.0639
  Code    llama.cpp, NVIDIA's 4 bits   ███████████████ 0.0299
          Nibbler                      ██████████████ 0.0274
```

- **The most likely next token is the original's** at 89.9 % of the positions in prose and 95.8 % in code; with llama.cpp
  at 88.8 and 95.7 %.
- **Most of the distance is the 4-bit model itself.** In the formats NVIDIA published it is 0.0504 in prose and 0.0197 in
  code.
- **This is for text the model writes.** Prompts of 4,096 tokens and more are read in faster formats, which were tested
  against the published 4-bit model instead.
- **Drafts do not change what the model writes.** Without a temperature the reply is the same as without them, with one
  it is drawn from the same probabilities. A seed does not promise the same text, though.
- **Options marked `[changes replies]`** in `--help` give up some of this for speed or memory. `ultra` is one, and off.

## Build

The kernel is built in a work tree of the server, which fetches it into `kernels/qwen4`:

```
python tools/get_kernels.py qwen4
build.cmd main kernels=qwen4            Windows on Arm: MSVC, CUDA 13.5
./build.sh main kernels=qwen4           Linux on Arm: GCC 14, CUDA 13.0
```

The result is one file, `build/main/bin/kernels/qwen4/kernel.dll` or `kernel.so`. `python tools/package.py
build/main/bin --kernel qwen4` makes the archive of a release from it. The server's `docs/kernels.md` has the whole way.

People need none of this: the server's installer and the Nibbler app offer the kernel and download it with the model.

## Model files

| What | Where | From |
| --- | --- | --- |
| the model, 44 GB | the folder given with `--model` | `nvidia/Qwen4-35B-A3B-NVFP4` on Hugging Face |
| the drafter, 0.8 GB | `dflash2` beside that folder, or `--drafter` | `RadixArk/Qwen4-35B-A3B-Dflash2` |
| the side file: the dense layers in 4 bits, for faster writing (13 to 20 %) and faster long prompts (`--no-w4` goes without) | `w4/dense-nvfp4.safetensors` beside that folder, or `--w4-file` | `HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler` |

The files are used where they are. With the standard options the model takes 26.4 GiB of the GPU's memory (1.6 of them
for pictures and video; `--no-vision` goes without), up to 16 more for the conversations, and 28 GiB of the computer's.
`nibbler --model <folder> --plan` says what a start would take on this computer; `nibbler --help` lists the options.

## Read on

| Document | Tells |
| --- | --- |
| [docs/memory.md](docs/memory.md) | what takes how much, and settings for 64 GB |
| [docs/options.md](docs/options.md) | every option, with advice |
| [docs/spec/](docs/spec) | every tensor of the model's files, from their headers |

## The folders

| Folder | Holds |
| --- | --- |
| `kernel/` | what the server sees: the descriptor, the options, the front and the engine behind the server's interface |
| `text/`, `chat/` | the tokenizer; the chat format and the reader of replies |
| `model/`, `load/` | the model's configuration and tensors; reading the weights from the disk into their places |
| `kern/` | the CUDA kernels, one folder per part of the model |
| `engine/` | the forward pass, rounds, drafts, the conversation cache, several requests at once |
| `media/` | which frames of a video count, the size pictures are brought to, the patches the vision tower reads |
| `vision/` | the vision tower |
| `gpu/` | facts of the chip |
| `names.h` | the server's SDK under this kernel's own names |
| `tests/` | the tests and their stored references; `python tests/run.py` |
| `docs/` | the documents above |

MIT license.
