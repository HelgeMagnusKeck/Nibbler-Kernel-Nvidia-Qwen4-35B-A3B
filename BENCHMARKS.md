# Benchmarks

The full numbers behind the [README](README.md), measured on one machine: the Surface Laptop Ultra with the NVIDIA RTX
Spark N1X (48 SMs, 128 GB, 64 GB of it given to the GPU), Windows 11 on Arm. The model is Qwen4-35B-A3B in NVIDIA's 4-bit
NVFP4. All speeds are tokens per second.

**On this page:** [The tests](#the-tests) · [What was measured](#what-was-measured) ·
[Writing code](#writing-code) · [Writing prose](#writing-prose) · [Files with line numbers](#files-with-line-numbers) ·
[Prefill](#prefill) · [Time to first token](#time-to-first-token) · [Agent turns](#agent-turns) ·
[Several requests at once](#several-requests-at-once) ·
[Against Basalt and llama.cpp](#against-basalt-0120-and-llamacpp-b13358) · [In short](#in-short)

## The tests

The page follows the sections of the Nibbler app's benchmark (its *Benchmark* page).

- **Writing code:** new code, rewriting a whole file, an agent's edit, writing tests for code it was given, and thinking
  before coding, each in C++, C# and JavaScript (15 tests).
- **Writing prose:** a story, an essay, an explanation and a letter, a passage rewritten, and a passage translated into
  German (6 tests).
- **Files with line numbers:** a whole file rewritten and an edit of two functions, with the file shown with line numbers
  in four styles and without.
- **Prefill:** a prompt of source code at ten lengths up to 1M tokens, then an answer of one word.
- **Time to first token:** a short prompt, the next turn of a conversation in the cache, a 31K-token prompt, and four
  prompts sent at once.
- **Agent turns:** a coding agent's session of five requests with tools.
- **Several requests at once:** the same C# task sent 1 to 32 times at the same moment, and as many different tasks.

Temperature 1.0 with fixed seeds; requests sent at the same moment have a seed each. The prompt cache is off except for
the cached next turn and the agent's session. The speeds are the server's own timings.

## What was measured

This kernel in the Nibbler server, with the Nibbler app's benchmark.

- **The settings:** `context` 1048576, `slots` 32, `prompt-chunk` 16384, `prompt-k8-min` 0, `prompt-slice-ms` and
  `agent-slice-ms` 600, `ngram-bits` 4, `head3`, `tables-gpu`, `copy-wide` 128, `qsa-key16` and `joint-k8`. `ultra`,
  which changes replies, was off. These are not the installer's defaults.
- **If you turn on `tables-gpu`, also set `copy-wide` to 128 and turn on `qsa-key16` and `joint-k8`.** `tables-gpu` is
  meant for computers with little memory and turns these three off unless they are set. Without `copy-wide`, files are
  rewritten and edited more slowly.
- **Noise:** the same test differs by about 5 % from run to run, and by up to 10 % from session to session. A warm
  computer is slower.

## Writing code

```
Writing code, the 15 tests     (█ = 20 tok/s)
  C++ new code          ███████████ 217   62 % drafts
  C# new code           █████████████ 264   68 % drafts
  JS new code           ████████████ 240   64 % drafts
  C++ rewrite file      █████████████████████████████████████████████████████████████████████ 1,376   86 % drafts
  C# rewrite file       ████████████████████████████ 570   56 % drafts
  JS rewrite file       █████████████████████████████████ 665   66 % drafts
  C++ code edit         ███████████████████████████████ 629   68 % drafts
  C# code edit          █████████████████████████████ 571   67 % drafts
  JS code edit          ██████████████████████████ 526   61 % drafts
  C++ write tests       █████████████ 253   68 % drafts
  C# write tests        ███████████████ 309   79 % drafts
  JS write tests        ████████████████ 315   79 % drafts
  C++ think, then code  ██████████ 198   56 % drafts
  C# think, then code   █████████ 175   53 % drafts
  JS think, then code   █████████ 189   56 % drafts
```

- **Mean of the 15 speeds: 433.** All tokens over their writing time: 268, because the mean is lifted by the copies.
  Fastest test: rewriting a whole C++ file, **1,376**, with 86 % of the drafts taken.
- **"Drafts"** is the share of the drafted tokens that was kept.

## Writing prose

```
Writing prose, the 6 tests     (█ = 10 tok/s)
  Short story    ██████████████ 143   43 % drafts
  Essay          ███████████████ 147   49 % drafts
  Explain        ███████████████ 152   49 % drafts
  Letter         ██████████████████ 181   50 % drafts
  Rewrite prose  ████████████████████████████████████ 355   75 % drafts
  Translate      ██████████████ 140   41 % drafts
```

- **Mean of the 6 speeds: 186.**
- **Free prose runs at 140-181,** slower than new code: fewer of the next words can be guessed. The rewrite copies most of
  the passage and runs at 355.

## Files with line numbers

```
Files with line numbers, four styles and none     (█ = 20 tok/s; ▒ = spread over the styles)
  Rewrite the whole file  █████████████████████████████████████████████████████████████▒▒▒▒ 1,212-1,293
  Edit two functions      ██████████████████████████████████▒▒ 678-722
```

- **A rewrite copies the file across its numbers** about as fast as a file without them.
- **Rewrites run at up to 1,293,** edits at up to 722.

## Prefill

Prefill is reading the prompt before the first token is written. The ten lengths were read right after each other, without
rests. Basalt is version 0.12.0, with rests of at least 30 seconds between the lengths, and llama.cpp b13358
([how they were measured](#against-basalt-0120-and-llamacpp-b13358)).

```
Prefill: reading a prompt of source code     (█ = 250 tok/s)
  4K tokens    llama.cpp  ██████████ 2,444
               Basalt     ██████████████████████████████ 7,477
               Nibbler    ███████████████████████████████████████████████████████ 13,627
  8K tokens    llama.cpp  ██████████ 2,408
               Basalt     ████████████████████████████████ 8,120
               Nibbler    ██████████████████████████████████████████████████████████████ 15,407
  16K tokens   llama.cpp  ██████████ 2,584
               Basalt     ██████████████████████████████████ 8,623
               Nibbler    ████████████████████████████████████████████████████████████████ 15,929
  32K tokens   llama.cpp  ██████████ 2,547
               Basalt     ██████████████████████████████████ 8,512
               Nibbler    ███████████████████████████████████████████████████████████████ 15,698
  64K tokens   llama.cpp  ██████████ 2,498
               Basalt     █████████████████████████████████ 8,372
               Nibbler    ████████████████████████████████████████████████████████████ 15,059
  128K tokens  llama.cpp  █████████ 2,279
               Basalt     ███████████████████████████████ 7,711
               Nibbler    ████████████████████████████████████████████████████████████ 15,053
  192K tokens  llama.cpp  █████████ 2,199
               Basalt     ██████████████████████████████ 7,589
               Nibbler    ██████████████████████████████████████████████████████ 13,441
  256K tokens  llama.cpp  ████████ 2,000
               Basalt     █████████████████████████████ 7,347
               Nibbler    ██████████████████████████████████████████████████ 12,603
  512K tokens  llama.cpp  ██████ 1,623 (no drafter)
               Basalt     █████████████████████████ 6,198
               Nibbler    ███████████████████████████████████████████ 10,681
  1M tokens    llama.cpp  out of GPU memory
               Basalt     ███████████████████ 4,823
               Nibbler    ██████████████████████████████████████ 9,375
```

- **Mean of the 10 reads: 13,687.** Fastest within a read: 16,126.
- **Against the others:** 1.7 to 2.0 times as fast as Basalt, 5.6 to 6.6 times as fast as this llama.cpp.
- **The 4K figure needs `prompt-k8-min` 0.** With the default, 4096, a prompt this short is read in the slower form, at
  about half the speed: 6,420 instead of 13,377 on
  [another RTX Spark N1X computer](https://github.com/HelgeMagnusKeck/Nibbler/issues/54). The setting changes replies a
  little.
- **A prompt of 982,090 tokens** is read in 104.8 s.
- **Long prompts are slower** because attention has more to choose from, and because the chip gets less power as it warms
  up.

## Time to first token

| Test | New prompt tokens | First token |
| --- | ---: | ---: |
| Short prompt, cold | 49 | **58 ms** |
| Next turn, 15,450 tokens in the cache | 23 | **64 ms** |
| Long prompt, cold | 30,773 | **3,107 ms** \* |
| Four prompts at once, about 1K, 4K, 8K and 16K tokens | | **1,019 ms** (median) \* |

\* Measured before reading became as fast as under [Prefill](#prefill), and not again since: these two should be shorter
now.

## Agent turns

- **The whole session of five requests took 3.4 s.** The replies are sampled and differ in length, and the time with them.
- **The first token of a later step** came after 160 ms on average.

## Several requests at once

```
Requests sent at the same moment, all tokens together     (█ = 20 tok/s)
  1 at once   same task █████████████ 254
              different ████████████ 241
  2 at once   same task ██████████████████ 350
              different ████████████████ 314
  4 at once   same task ███████████████████████ 466
              different ██████████████████████ 436
  8 at once   same task ███████████████████████████████ 626
              different ████████████████████████████ 565
  16 at once  same task ██████████████████████████████████████████ 841
              different ███████████████████████████████████████ 777
  32 at once  same task ████████████████████████████████████████████████████████ 1,122
              different ██████████████████████████████████████████████████ 996
```

- **All requests together: 1,122 with 32 at once,** 626 with 8. Different tasks in several languages write 5 to 11 % less
  than the same new C# code sent as often.

## Against Basalt 0.12.0 and llama.cpp b13358

Both ran the same tests on the same laptop, each alone on the GPU and with the DFlash 2 drafter: Basalt 0.12.0
with a pack of its own of the model (the output head in 8 bits, as its guide suggests), 1M of context and 8 requests at
once; llama.cpp b13358 with NVIDIA's checkpoint as GGUF and 256K of context.
**Newer versions of llama.cpp exist** and have not been measured here. One run of each test.

```
Writing, mean of the 15 tests     (█ = 10 tok/s)
  llama.cpp             ██████ 64
  Basalt                ██████████████████████████ 257
  Nibbler, this kernel  ███████████████████████████████████████████ 433

Write new code     (█ = 10 tok/s; ▒ = spread over C++ / C# / JS)
  llama.cpp             ██████ 57-58
  Basalt                ███████████████████▒▒▒▒ 186-233
  Nibbler, this kernel  ██████████████████████▒▒▒▒ 217-264

Rewrite a whole file     (█ = 20 tok/s; ▒ = spread over C++ / C# / JS)
  llama.cpp             ████ 74-81
  Basalt                ████████████████▒▒ 311-363
  Nibbler, this kernel  ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 570-1,376

Edit a file as an agent does     (█ = 10 tok/s; ▒ = spread over C++ / C# / JS)
  llama.cpp             ████████ 77-81
  Basalt                █████████████████████████████████▒ 327-342
  Nibbler, this kernel  █████████████████████████████████████████████████████▒▒▒▒▒▒▒▒▒▒ 526-629

Writing prose, mean of the 6 tests     (█ = 5 tok/s)
  llama.cpp             ██████████ 48
  Basalt                ████████████████████████████████ 159
  Nibbler, this kernel  █████████████████████████████████████ 186

8 requests at once, all together     (█ = 20 tok/s)
  llama.cpp             ███████ 134
  Basalt                ███████████████████████████ 532
  Nibbler, this kernel  ███████████████████████████████ 626
```

- **Writing:** 1.7 times as fast as Basalt on average and 6.8 times as fast as llama.cpp; prose 1.2 and 3.9 times. New code
  is the closest, 1.0 to 1.3 times as fast as Basalt; most of the lead is in rewriting and editing files.
- **8 at once** is not quite the same test for llama.cpp: it had one seed for all requests, which flatters equal requests,
  and the other two one for each.
- **Reading** is compared under [Prefill](#prefill).

## In short

- **Reading:** 13,000 to 16,000 tokens a second up to 128K, 9,375 at 1M.
- **Writing:** new code at 217-264, a file rewritten at up to 1,376, 433 on average over the 15 tests; prose 186.
- **Several requests:** 626 tokens a second with 8 at once, 1,122 with 32.
- **First token:** 58 ms for a short prompt, 64 ms for the next turn of a cached conversation.
