# The reference programs

The model once more in Python and numpy, slow and exact (float64 inside every operation), written from the description
of the model and not from the engine's code. They make the stored fixtures the
tests compare the engine with. No test runs them: the fixtures are in the repository.

They need Python 3 with numpy, and `regex` for the tokenizer; no GPU. Except where the table says "no model", they read
the checkpoint: `NIBBLER_MODEL_DIR`, else `NIBBLER_MODELS/qwen4-nvfp4`, as the tests do (`tests/devdirs.h`). The stored
fixtures come from the packing `RadixArk/Qwen4-35B-A3B-NVFP4`, whose tensors `docs/spec/tensors-main.tsv` lists; another
packing of the same model is refused, because its tensors lie elsewhere. The drafter is `NIBBLER_MODELS/dflash2`, or `--drafter-dir`.

Run them from the top of the repository, for example `python -I -B tests/reference/forward_ref.py selftest`.

| Program | Command | Makes | Time |
|---|---|---|---|
| `tokenizer_ref.py` | (none) | nothing: checks itself against `tests/golden/engine/tokenize*.json`; `tests/text/make_golden.py` makes `tests/text/golden.bin` with it | 1 s; 75 s |
| `forward_ref.py` | `selftest` | nothing: each block of the model against known values | 1 s |
| | `fixtures` | `tests/forward/fixtures/ple_example.safetensors`, `chat10.safetensors` | 30 s |
| | `golden [case ...]` | nothing: the safe steps of `tests/golden/engine` | minutes |
| | `run <ids>`, `spread` | nothing: the ten likeliest next tokens; the fixtures against the rounded reference | 10 s |
| `routes_fixture.py` | | `tests/forward/fixtures/*_routes.safetensors`: the experts of every position | 25 s |
| `a1_forced_fixture.py` | | `tests/forward/fixtures/*_a1forced.safetensors` | 30 s |
| `vision_fixtures.py` | `t2` | `tests/forward/fixtures/vision_t2.safetensors` | 1 s |
| | `vision`, then `a1 vision` | `vision.safetensors` | 5 min each |
| | `vision_long`, then `a1 vision_long` | `vision_long.safetensors` | 15 min each |
| | `positions` | nothing: the position rule (no model) | 1 s |
| | `check` | nothing: a changed `forward_ref.py` against the committed one | 2 min |
| `vision_ref.py` | `golden` | `tests/vision/data/golden.safetensors` | 15 s |
| `vision_sensitivity.py` | | nothing: how far wrong positions behind a picture move the logits | minutes |
| `mrope_ref.py` | | `tests/engine/mrope_cases.txt` (no model); `--check` compares | 1 s |
| `mrope_positions_check.py` | | nothing: two forms of the position rule against each other (no model) | 1 s |
| `drafter_ref.py` | `taps chat/03_code_python`, then `fixture` | `tests/kern/draft/data/draft_cases.bin` | minutes |
| | `selftest`, `accept` | nothing: known values; how many guesses the recorded replies take | 3 s; minutes |

The fixtures of single kernels have their generator beside them in `tests/kern/`.

**The rounded reference** (`--rounded`; in file names, tensor names and commands `a1`): the same model with every
product input rounded to BF16 (FP16 for the experts), as the engine rounds it. Its distance from the exact reference is
what rounding alone does, and the bounds of the tests are set from it. The `*_a1forced` files and the `a1_*` tensors
hold it with the exact reference's experts, because a near tie between two experts otherwise turns a rounding into a
different path.
