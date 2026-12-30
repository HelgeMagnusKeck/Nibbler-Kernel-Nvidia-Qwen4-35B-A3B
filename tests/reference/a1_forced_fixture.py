"""The rounded reference with the exact reference's own routing (tests/forward/fixtures/*_a1forced.safetensors).

forward_ref.py --rounded rounds every product input as the engine does (BF16 for BF16 weights, FP16 for the experts),
but then near-tied router choices flip and streams diverge (its command `spread` shows by how much). This runs the same
rounded forward with the expert choices forced to the exact reference's (the *_routes fixtures of routes_fixture.py),
which is what forward_tests ref does on the engine. Two uses:
  * the spread of the exact reference against this one is the rounding noise alone, which the bounds of forward_tests
    ref are set from;
  * the engine against this file shows it inside that noise.

    python -I tests/reference/a1_forced_fixture.py          (~30 s)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().with_name("forward_ref.py")


def load_ref():
    spec = importlib.util.spec_from_file_location("forward_ref", REF)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["forward_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    fr = load_ref()
    f32, f64 = np.float32, np.float64
    cases = fr.fixture_cases(None)
    routes = np.concatenate([fr.read_safetensors(fr.FIXTURES / f"{c['name']}_routes.safetensors")[0]["experts"]
                             for c in cases]).astype(np.int64)            # [rows][40][8], rows of both prompts

    class Forced(fr.Model):
        """MoE of forward_ref with idx taken from the routes; weights from this run's own router logits."""

        def moe(self, x, L, tr=None):
            p = f"{fr.P}layers.{L}.mlp."
            n = x.shape[0]
            lg = fr.r32(self.prod(self.ck.w(p + "gate.weight"), x))
            z = fr.r32(self.prod(self.ck.w(p + "shared_expert_gate.weight"), x))[:, 0]
            idx = routes[:, L, :]
            assert idx.shape[0] == n
            ls = np.take_along_axis(lg, idx, 1).astype(f64)
            t = np.exp(ls - ls.max(1, keepdims=True))
            wr = fr.r32(t / t.sum(1, keepdims=True))
            Y = np.zeros((n, 8, 2048), f32)

            def run(e):
                rows, ranks = np.nonzero(idx == e)
                return rows, ranks, self.expert(L, int(e), x[rows])
            for rows, ranks, Ye in self.pool.map(run, np.unique(idx)):
                Y[rows, ranks] = Ye
            gs = fr.r32(self.prod(self.ck.w(p + "shared_expert.gate_proj.weight"), x))
            us = fr.r32(self.prod(self.ck.w(p + "shared_expert.up_proj.weight"), x))
            hs = fr.r32(fr.silu(gs) * us.astype(f64))
            s = fr.r32(self.prod(self.ck.w(p + "shared_expert.down_proj.weight"), hs))
            a = fr.r32(fr.sigmoid(z))
            out = fr.r32(np.einsum("nr,nrc->nc", wr.astype(f64), Y.astype(f64)) + a.astype(f64)[:, None] * s.astype(f64))
            return out, idx, wr

    m = Forced(rounded=True)
    res = m.forward([c["ids"] for c in cases], dump=[c["positions"] for c in cases],
                    logits_at=[c["positions"] for c in cases])
    k = 0
    for c in cases:
        n = len(c["positions"])
        sl = slice(k, k + n)
        k += n
        meta = {"what": "forward_ref.py --rounded (product inputs rounded to BF16) and the routing forced to the exact "
                        "reference's (a1_forced_fixture.py)",
                "layout": "as the main fixture: streams [positions][41][8192], h, logits", "prompt": c["text"]}
        path = fr.FIXTURES / f"{c['name']}_a1forced.safetensors"
        fr.write_safetensors(path, {"token_ids": np.asarray(c["ids"], np.int32),
                                    "positions": np.asarray(c["positions"], np.int32),
                                    "streams": res["streams"][sl], "experts": res["experts"][sl],
                                    "h": res["h"][sl], "logits": res["logits"][sl]}, meta)
        main_fx, _ = fr.read_safetensors(fr.FIXTURES / f"{c['name']}.safetensors")
        sa, sb = main_fx["streams"].astype(f64), res["streams"][sl].astype(f64)
        rel = np.linalg.norm(sa - sb, axis=2) / np.maximum(np.linalg.norm(sa, axis=2), 1e-30)
        la, lb = main_fx["logits"].astype(f64), res["logits"][sl].astype(f64)
        pa, pb = fr.log_softmax(la), fr.log_softmax(lb)
        kl = (np.exp(pa) * (pa - pb)).sum(1)
        print(f"{path.name}: spread exact vs rounded, routing forced: streams rel. L2 max {rel.max():.2e}, logits max |d| "
              f"{np.abs(la - lb).max():.4f} (per position {np.round(np.abs(la - lb).max(1), 4).tolist()}), "
              f"KL max {kl.max():.2e}, top-1 equal {int((la.argmax(1) == lb.argmax(1)).sum())}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
