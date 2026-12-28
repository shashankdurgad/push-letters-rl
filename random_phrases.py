"""How often random letter strings are spelled in the arm-free simulator, by phrase length.

    CUDA_VISIBLE_DEVICES= python random_phrases.py runs/push/model_1000.pt --count 192 --jobs 14
"""
import argparse, collections, json
import multiprocessing as mp
import numpy as np, torch
import desk_sim as D
import glyphs as G
p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--count", type=int, default=192); p.add_argument("--seed", type=int, default=5000); p.add_argument("--jobs", type=int, default=14); p.add_argument("--max_s", type=float, default=400); a = p.parse_args()
D.NUM = torch.load(a.ckpt, map_location="cpu", weights_only=True)["actor_state_dict"]["mlp.0.weight"].shape[1]


def one(k):
    r = np.random.default_rng(a.seed + k); word = lambda: "".join(r.choice(list(G.LETTERS), r.integers(2, 10))); text = " ".join(word() for _ in range(r.integers(1, 3))); n = len(text.replace(" ", "")); spare = "".join(r.choice(list(G.LETTERS), r.integers(0, min(2, 20 - n) + 1)))
    try: x = D.run(a.ckpt, a.seed + k, a.max_s, text=text, spare=spare)
    except Exception as e: return dict(text=text, spare=spare, n=n, spelled=False, error=repr(e))
    x.pop("miss"); return dict(text=text, spare=spare, n=n, **x)


if __name__ == "__main__":
    T = collections.defaultdict(list)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one, range(a.count)): print(json.dumps(r), flush=True); T[min((r["n"] - 1) // 6, 2)].append(r)
    for k in sorted(T): print(f"{('up to 6', '7 to 12', '13 to 18')[k]} letters: {sum(r['spelled'] for r in T[k])}/{len(T[k])}")
    print("ALL", sum(r["spelled"] for v in T.values() for r in v), "/", a.count)
