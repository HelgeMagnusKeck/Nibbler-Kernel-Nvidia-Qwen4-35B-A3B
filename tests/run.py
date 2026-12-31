"""run.py - runs the kernel's tests: those without a GPU at the same time, those with one after the other.

usage: python tests/run.py cpu|gpu [--bin <folder with the programs>] [--only name,name] [--via "<command>"]

cpu   reads the files of the model and the drafter. Seconds.
gpu   loads the model for nearly every test: the replies and the engine's state must be the stored ones, bit for bit.
      About ten minutes in all.

NIBBLER_MODELS names the folder with the model files and NIBBLER_MODEL_DIR another checkpoint (tests/devdirs.h); the
stored references belong to RadixArk's checkpoint. --via runs each GPU program through another command, for example one
that holds a lock on the GPU. The programs come from the target qwen4_tests.
"""
import argparse, os, pathlib, shlex, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
CPU = {
    "kernel": ["kernel_tests"],
    "text": ["text_tests"],
    "chat": ["chat_tests"],
    "media": ["media_tests"],
    "pictures": ["pictures_tests"],
    "mrope": ["engine_mrope_tests"],
    "memplan": ["engine_memplan_tests"],
    "readorder": ["engine_readorder_tests"],
    "routes": ["engine_routes_tests"],
    "snapvictim": ["engine_snapvictim_tests"],
    "lookup": ["engine_lookup_tests"],
    "reader": ["load_reader"],
    "grammar": ["engine_grammar_tests", "cpu"],
}
if os.name != "nt":
    CPU["sha256"] = ["engine_sha256_tests"]
EXACT = "QWEN4_PROMPT_K8_MIN=4096"   # short prompts in the exact form, by default they are in the fast one
GPU = {
    "golden": ["forward_tests", "golden"],
    "parallel-identity": ["forward_tests", "parallel", "identity"],
    "parallel-identity-exact": [EXACT, "forward_tests", "parallel", "identity"],
    "parallel-order": ["forward_tests", "parallel", "order"],
    "parallel-together": ["forward_tests", "parallel", "together"],
    "drafted-code": ["forward_tests", "drafted", "code"],
    "cache-identity": ["forward_tests", "cache", "identity"],
    "cache-identity-exact": [EXACT, "forward_tests", "cache", "identity"],
    "window-short": ["forward_tests", "window", "short"],
    "wide-single": ["engine_wide_tests", "single"],
    "predict": ["engine_predict_tests"],
    "hostcache": ["engine_hostcache_tests", "identity"],
    "kvroom": ["engine_kvroom_tests"],
    "ahead": ["engine_ahead_tests"],
    "spec-block": ["spec_tests", "block"],
    "vision-tower": ["vision_tower"],
    "pictures": ["pictures_identity"],
    "kern-hc": ["kern_hc_tests", "quick"],
    "kern-hc-e4m3": ["kern_hc_tests", "quick", "e4m3"],
    "kern-gdn": ["kern_gdn_tests", "check"],
    "kern-ple": ["kern_ple_tests", "mix"],
    "kern-qsa": ["kern_qsa_tests", "prompt"],
    "kern-qsa-share": ["kern_qsa_tests", "share"],
    "kern-qsa-dense": ["kern_qsa_tests", "dense"],
    "kern-qsa-sel8": ["kern_qsa_tests", "sel8"],
    "kern-qsa-query": ["kern_qsa_tests", "query"],
}

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["cpu", "gpu"])
p.add_argument("--bin", type=pathlib.Path, default=HERE.parents[2] / "build" / "main" / "bin")
p.add_argument("--only", default="")
p.add_argument("--via", default="")
a = p.parse_args()
a.bin = a.bin.resolve()
tests = CPU if a.kind == "cpu" else GPU
if a.only:
    tests = {n: tests[n] for n in a.only.split(",")}
logs = a.bin / "qwen4-logs"
logs.mkdir(exist_ok=True)
via = [s.strip('"') for s in shlex.split(a.via, posix=os.name != "nt")] if a.kind == "gpu" else []


def begin(name):
    words = tests[name]
    env = dict(w.split("=", 1) for w in words if w.startswith("QWEN4_"))
    program, *rest = [w for w in words if not w.startswith("QWEN4_")]
    log = open(logs / f"{name}.log", "w+", encoding="utf-8", errors="replace")
    command = [*via, a.bin / f"qwen4_{program}{EXE}", *rest]
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent,
                            env={**os.environ, **env}), log, time.time()


def end(name, process, log, started):
    code = process.wait()
    log.seek(0)
    lines = log.read().splitlines()
    log.close()
    print(f"{name}: {'passed' if code == 0 else f'FAILED (exit code {code})'}  {time.time() - started:.0f} s", flush=True)
    for line in lines[-2:] if code == 0 else [l for l in lines if "FAIL" in l or "ERROR" in l][-10:] + lines[-5:]:
        print("    " + line[:200], flush=True)
    return code != 0


start = time.time()
if a.kind == "cpu":
    failed = sum(end(n, *r) for n, r in [(n, begin(n)) for n in tests])
else:
    failed = sum(end(n, *begin(n)) for n in tests)
print(f"{len(tests) - failed} of {len(tests)} tests passed in {time.time() - start:.0f} s; their output: {logs}")
sys.exit(1 if failed else 0)
