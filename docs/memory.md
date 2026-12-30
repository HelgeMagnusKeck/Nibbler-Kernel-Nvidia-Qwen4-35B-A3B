# Memory

What the kernel keeps where, what each option costs, how a start decides, and settings for a computer with 64 GB.

GiB is 2^30 bytes. The figures are those of the memory plan (`nibbler --plan`), which a start follows, for a computer
with 128 GB of which the GPU has 64. `nibbler --model <folder> --plan` gives them for yours: it reads only the headers
of the model's files and does not touch the GPU, and the kernel's `detail` in its output lists every part.

## Where everything lies

| What | Size | Where |
| --- | ---: | --- |
| the weights | 21.7 GiB | GPU |
| the engine's buffers: rows, prompt chunks, the state of each slot, the drafter | 2.4 to 3.1 GiB | GPU |
| conversations (`kv-gib`) | 1 to 16 GiB | GPU |
| vision tower, its workspace, 512 MiB of pictures already read | 1.6 GiB | GPU |
| the CUDA graphs | 0.1 to 0.4 GiB | GPU |
| lookup tables: n-gram table 19.07, embedding 0.95, the drafter's two 0.24 | 20.3 GiB | pinned RAM |
| snapshots, 74.4 or 77.2 MiB each | 96 of them: 7.2 GiB | pinned RAM |
| small buffers | 0.2 GiB | pinned RAM |
| conversations that left the GPU (`host-cache-gib`) | off | pinned RAM |

With the default options that is 42.4 GiB on the GPU, 16 of them for conversations and 26.4 for everything else, and
27.7 GiB of pinned RAM. The graphs come on top.

**Why the tables are not on the GPU.** A token reads a few rows of them, not the whole. The GPU reads pinned RAM over
its bus fast enough for that, and the GPU's own memory is better used for conversations.

**The GPU's share under Windows.** The chip has one memory for processor and GPU, and Windows splits it at boot. The
size of the GPU's part is set in the NVIDIA app (System > Advanced > GPU memory), at most three quarters of the memory.
Pinned RAM has two limits there: what is free, and what Windows lets the GPU map (Task Manager: *Shared GPU memory*).
The second one has been seen at three quarters of Windows' own part, and at half of it. The larger the GPU's part, the
smaller both.

**Linux on the DGX Spark** has no such split. Both kinds come from the same free memory, and there is one figure to plan
with.

## What the plan does

1. It adds up what is fixed: weights, buffers for the options given, tables, the vision tower.
2. **Conversations.** Without `kv-gib` the pool starts at 4 GiB and takes what is free beyond a reserve of 6 GiB, up to
   16 GiB. If even 4 do not fit it gives way down to 1. On a DGX Spark it may grow to what all slots need for full
   contexts and a quarter more, at most 64 GiB, and leaves 10 GiB more to other programs.
3. **Snapshots.** Without `snapshots`: 32. If the pool is larger than 4 GiB: 8 per slot, at least 64, half as many again
   with `snap-stride`, at most 128, as long as 4 GiB of pinned memory stay free. If memory is short, down to 8.
4. It keeps 1 GiB on the GPU for the driver, and room for the graphs.
5. If that does not fit, the start is refused with one sentence: what is missing, and which setting or which share of
   the GPU would help.

Values you set are kept, or the start is refused; they are never made smaller. If CUDA runs out of memory although the
plan fits, because another program took some, the start is tried again up to two times with smaller automatic pools.

The server uses the same plan when it changes models.

**One allocation.** The engine takes its GPU memory in one block at the start and nothing later, so a running server
cannot run out. `kv-on-demand` is the exception: only the addresses are reserved, and memory for conversations comes and
goes with them. After a start the 16 GiB for conversations are not held.

## What each option costs

Against the default options with `--kv-gib 8`: 34.4 GiB on the GPU, 27.7 GiB of pinned RAM.

| Option | GPU | Pinned RAM |
| --- | --- | --- |
| `kv-gib` | what you set | |
| `context` 131072; 1048576 | -0.07; +0.09 GiB | |
| `slots` 4; 1 | -0.42; -0.74 GiB | the automatic snapshots follow the slots |
| `prompt-chunk` 16384; 4096 | +1.0; -0.5 GiB | |
| `copy-wide` off | -0.6 GiB | snapshots of 74.4 instead of 77.2 MiB |
| `snapshots` | | 74.4 or 77.2 MiB each |
| `no-vision` | -1.6 GiB | |
| `image-max-pixels` 1048576 | -0.2 GiB | |
| `image-cache-mib` | what you set | |
| `host-cache-gib` | | what you set |
| `kv-disk-gib` | | 2 GiB, if `host-cache-gib` is 0 |
| `tables-gpu` | +20.3 GiB | -20.3 GiB |
| `ngram-bits` 5; 4 | | -6.6; -8.3 GiB |
| `ngram-ssd` | | -19.1 GiB; its cache (1 GiB) is ordinary RAM |
| `head3` | -0.07 GiB | |

`ngram-bits` and `ngram-ssd` save on the GPU instead when `tables-gpu` is on.

**How many tokens fit** into the pool, for all conversations together:

| | `kv8` (default) | `--no-kv8` |
| --- | ---: | ---: |
| 8 GiB | 696,064 | 382,976 |
| 8 GiB, `--no-qsa-key16` | 735,232 | 394,752 |

So `kv8` makes room for 1.82 times as many tokens, 1.86 times without `qsa-key16`. Two running requests that share a
beginning share its pages too. If the pool cannot hold what the running requests write, the one in the highest slot,
usually the newest, ends early, as if its context were full; a prompt that finds no room ends with an error. With 8
slots and long contexts the pool, not `context`, is the limit.

## A computer with 64 GB

The tables are the problem. With 32 GB for the GPU, Windows lets it map about 15.4 GiB of the rest, less than the 20.3
GiB of tables. With 48 GB the rest is smaller still. So the tables go to the GPU:

1. Set the GPU's memory to 48 GB in the NVIDIA app, the most it allows there, and restart.
2. Set the page file to 64 GB, at most 96 GB. Windows has about 15 GB of RAM left, and its commit limit was reached with
   a smaller file.
3. Start with

```
nibbler --model <folder> --tables-gpu --context 81920 --slots 1 --kv-gib 1 --prompt-chunk 4096
        --snapshots 8 --image-cache-mib 32
```

| | GiB |
| --- | ---: |
| weights and tables | 41.95 |
| engine, with 1 GiB for conversations (91,904 tokens) | 2.35 |
| vision tower | 1.13 |
| graphs | 0.14 |
| kept for the driver | 1.00 |
| pinned RAM | 0.74 |

A user of such a computer reported 140 to 200 tokens per second for writing, over 500 for edits, over 5,800 for reading,
and a start in 7.7 s. It is one report, not a measurement of ours.

Other ways, computed with the plan but not tried on such a computer:

- **A longer context:** `--context 131072 --kv-gib 1.5 --no-vision`, the rest as above.
- **The n-gram table on the disk:** `--ngram-ssd` with `--tables-gpu`. The engine's block shrinks from 44.3 to 25.2 GiB,
  so that 32 GB are enough for the GPU, or there is room for long conversations. Writing is 7 to 9 % slower, reading
  about 15 %.
- **The n-gram table in 4 bits:** `--ngram-bits 4` without `--tables-gpu`, with 32 GB for the GPU: 26.8 GiB there and
  12.7 GiB of pinned RAM. The speed stays; replies change a little.

## A computer with 128 GB that gives the GPU 96

Windows then keeps about 30 GiB and lets the GPU map half of it: too little for the tables. Lower the GPU's part to 80
GB or less, or use `--tables-gpu`.
