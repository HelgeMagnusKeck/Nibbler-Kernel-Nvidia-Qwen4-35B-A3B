# Options

Every option of this kernel: what it does, what it costs, and when to change it. They are defined in
`kernel/settings.cpp`, and `nibbler --help` lists them too.

On the command line an option is `--prompt-chunk 16384`, a switch `--head3` or `--no-vision`. In a settings file it
stands in the model's `options` under the same name or its key: `"promptChunk": 16384`, `"vision": false`. (The server's
docs/settings.md describes the file.) What each option takes of the memory is in
[memory.md](memory.md#what-each-option-costs), so that it is not said twice here.

*Changes replies* means: other text than without the option, a little further from the model.

**You need none of them** on a computer with 128 GB and 64 GB for the GPU. The most common changes are `slots` and
`context`, `kv-gib`, `agent-slice-ms 600` for coding agents, and the recipe for
[64 GB](memory.md#a-computer-with-64-gb).

## The model's files

| Option | Key | Default | |
| --- | --- | --- | --- |
| `drafter` | `drafter` | `dflash2` beside the model's folder | the drafter's folder. The engine does not start without it |
| `w4` | `w4` | on | the dense layers in 4 bits, from the side file. Without it writing is 13 to 20 % slower, and long prompts have no fast form. Replies are a little closer to the checkpoint. A missing or wrong file has the same effect, with a warning |
| `w4-file` | `w4File` | `w4/dense-nvfp4.safetensors` beside the model's folder | that file |

## How much at once

| Option | Key | Default | |
| --- | --- | --- | --- |
| `context` | `context` | 524288 | tokens of one conversation, prompt and reply; 256 to 1048576. It costs little by itself: memory for tokens is taken from the pool as they come |
| `slots` | `slots` | 8 | requests that run at the same time, 1 to 32; others wait. One slot is not faster for one request, but takes 0.6 GiB less; it reads prompts whole and never ahead |

## The conversations

| Option | Key | Default | |
| --- | --- | --- | --- |
| `kv-gib` | `kvGib` | what is free, 1 to 16 | GPU memory for all conversations. Set it to give other programs room, or to keep more |
| `kv8` | `kv8` | on | attention cells in 8 bits: 1.82 times as many tokens in the same memory (1.86 without `qsa-key16`). Off: 16 bits, as the model has them |
| `kv-on-demand` | `kvOnDemand` | off | take that memory when it is needed and give it back when idle. For a computer that does other work on its GPU. A program that took the memory in between makes idle conversations leave, or a request end early |
| `snapshots` | `snapshots` | 8 to 128, by slots and free RAM | places where a conversation can go on. Too few: conversations are read again. 0: no cache |
| `snap-stride` | `snapStride` | 8192 | a snapshot every so many tokens of a long prompt, and where prompts part. For several questions on one long text. 0: only at turns |
| `host-cache-gib` | `hostCacheGib` | 0 | RAM for conversations that do not fit on the GPU any more. One GiB holds about 87,000 tokens, less the snapshots. For many long conversations and RAM to spare |
| `kv-disk-gib` | `kvDiskGib` | 0 | disk space for conversations that outlive the server, in the folder of the server's `--store`. The files hold their text |
| `cache-trace` | `cacheTrace` | none | a file that says why conversations were read again, with a few words of their text. To find out what a client changes |

## Reading

| Option | Key | Default | |
| --- | --- | --- | --- |
| `prompt-chunk` | `promptChunk` | 8192 | the most tokens in one pass. 4096 saves 0.5 GiB and reads 3 to 4 % slower; 16384 takes about 1 GiB more and measured no faster for a prompt that is read alone |
| `prompt-k8-min` | `promptK8Min` | 0 | prompts with at least this many new tokens are read in the fast form. 0: all of them. 4096, the default up to version 1.0.1: shorter ones in the form replies are written in, at about half the speed. 1048576: never. *Changes replies* a little |
| `joint-k8` | `jointK8` | on; off where `prompt-k8-min` is 2048 or more | short prompts of several requests that are read in the fast form share a pass. With `prompt-k8-min` 0, eight prompts of 250 tokens at once had their first token after 0.33 s instead of 0.44 on average and 0.80 for the last. Takes about 80 MiB; stays off with `tables-gpu` and with one slot. *Changes replies* a little: a prompt is cut at another place |
| `prompt-kvshare` | `promptKvshare` | on | the fast form: up to 4 neighbouring tokens load the attention cells they selected together, and up to 8 of the first 2,051 tokens. A prompt of 16K tokens is read about 15 % faster. Needs `kv8`. *Changes replies* a little |
| `prompt-mz16` | `promptMz16` | on, off with `prompt-k4x1` | the fast form: the inputs of both attentions in 16 bits, the linear attention's in 8 where `prompt-wht` is on. A prompt of 16K tokens is read about 13 % faster. *Changes replies* a little |
| `prompt-ysum` | `promptYsum` | on, off with `prompt-k4x1` | the fast form: the experts' outputs are added up in the GPU's cache, in 16 bits, instead of going through memory. A prompt of 16K tokens is read about 10 % faster. *Changes replies* a little |
| `prompt-wht` | `promptWht` | on | the fast form: one scale per token instead of one per 32 values in most of the attentions' 8-bit products, after a transform that spreads large values; such products for the shared expert's gate and up and the router, and one step per 64 values in the attentions' output products. A prompt of 16K tokens is read about 19 % faster. *Changes replies* a little |
| `prompt-slice-ms` | `promptSliceMs` | 0 | while others write, a prompt is read for so many milliseconds between two of their rounds. 0: one part of a chunk, so that writers hardly stop. Larger: prompts are read sooner, replies come in bursts |
| `agent-slice-ms` | `agentSliceMs` | 0 | the same, but only while no reply is being streamed to somebody who watches. With 600, eight agents that start together get their first token after 4 to 4.5 s instead of 18.5 |

## Writing

| Option | Key | Default | |
| --- | --- | --- | --- |
| `copy-wide` | `copyWide` | 128, off with `tables-gpu` | wide copy rounds: rows of a round while a reply copies, 128 or 64; off: 32. Takes 0.6 GiB. Rewriting a C++ file was 61 % faster with 128, other copies 12 to 15 % |
| `copy-corpus` | `copyCorpusMib` | 0 | MiB of RAM for earlier requests' text, from which replies may copy; 16 bytes per token. It speeds up retries and agents that share files. Users of one server can tell by the speed whether another has had the same text: only for people who trust each other |
| `qsa-key16` | `qsaKey16` | on, off with `tables-gpu` | a smaller copy of the attention's index. The same groups are picked, and a round at 524,288 tokens takes 16.5 instead of 19.1 ms. Costs 5 % of the pool's tokens |
| `unknown-calls-as-text` | `unknownCallsAsText` | off | what happens when the model calls a function the request does not have. Off: the client gets the call; on: it is text of the answer |

## Pictures and videos

| Option | Key | Default | |
| --- | --- | --- | --- |
| `vision` | `vision` | on | off: text only, 1.6 GiB less, requests with pictures are refused |
| `image-max-pixels` | `imageMaxPixels` | 4194304 | larger pictures are made smaller; 65536 to 4194304. A picture has one token per 32 x 32 pixels, so this also bounds what a picture takes from the context |
| `image-cache-mib` | `imageCacheMib` | 512 | GPU memory for pictures already seen: 4 KiB per token, so 32 pictures of the largest size. 16 to 65536 |

## The lookup tables

| Option | Key | Default | |
| --- | --- | --- | --- |
| `tables-gpu` | `tablesGpu` | off | the 20 GiB of tables on the GPU. For computers whose Windows cannot let the GPU map them. `copy-wide`, `qsa-key16` and `joint-k8` are then off unless you set them, because the memory is short |
| `ngram-ssd` | `ngramSsd` | off | the 19 GiB n-gram table stays on the disk. Writing is 7 to 9 % slower, long prompts about 15 %. Needs a fast SSD |
| `ngram-cache-mib` | `ngramCacheMib` | 1024 | RAM for the parts of it that were read; 64 to 65536 |
| `ngram-bits` | `ngramBits` | 8 | 5 or 4: the table takes 12.5 or 10.7 instead of 19.1 GiB, at the same speed. Not with `ngram-ssd`. *Changes replies* |

## Speed before exactness

All of these *change replies* and are off.

| Option | Key | |
| --- | --- | --- |
| `head3` | `head3` | the first pass over the vocabulary in 3 bits: 0.25 ms less per round of up to 16 rows |
| `ultra` | `ultra` | turns on everything below, each of which can be turned off by itself (`--ultra --no-gdn16`). Writing is 4 to 8 % faster for one request and 10 to 12 % for several |
| `ultra-accept` | `ultraAccept` | without a temperature: a draft is kept when it is among the 3 best tokens and has at least a tenth of the best one's probability |
| `ultra-accept-sampled` | `ultraAcceptSampled` | the same with a temperature |
| `gdn16` | `gdn16` | the linear attention's state in 16 bits. Rounds of four requests are up to 7 % faster, and snapshots 31 MB smaller |
| `prompt-k4x1` | `promptK4x1` | long prompts: one 4-bit term for the experts' inputs. The experts take 12 to 15 % less time |

The last four do nothing without `ultra`. For one of them alone, turn on `ultra` and turn off the others.
