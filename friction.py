"""The same changes on the ContextWorld contact friction task (pusht-contact-friction). The weights come from damping, nothing is tuned here.

A pusher hits the block (frame 1), after the second hit the block is in the same place in both worlds (frame 2), then comes the third hit (frame 3).
Frames 0 and 2 and the actions are the same in both worlds; the block position differs by 1.4 px (of 224) in frame 1 and 1.9 px in frame 3. Keep damping.py next to this file: losses, scores and resizing come from there.

python friction.py --quick                      checks that everything runs
python friction.py                              full run: direct, then 4 variants x 3 seeds, Development
python friction.py --stage check --code cw      Development with the authors' reader and score: must match the full run
python friction.py --stage test --code cw       once after it: Test, with the authors' reader and score
"""
import argparse, glob, io, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch, torch.nn as nn
import damping as G
from damping import DEV, D, PX, sigreg, metrics

TASK = "pusht-contact-friction"
ARM = torch.tensor([[0, 1, 2, 3], [0, 4, 2, 5]])                  # frames 0 and 2 are shared by the pair
MEAN, STD = np.float32([-0.007812564261257648, 0.006860687397420406]), np.float32([0.20846743881702423, 0.2067486196756363])     # LeWM's action normalisation
CONF = ("ours", "lewm", "lewm skip 0-1", "ours skip 0-1")


# ---------- data ----------
def fetch(root, splits):
    from huggingface_hub import snapshot_download
    snapshot_download("ag6666/ContextWorld", repo_type="dataset", revision=G.REV, local_dir=root, allow_patterns=[f"components/{TASK}/{s}/*" for s in splits])


def norm(a):
    """Raw actions [..., 3, 5, 2] -> [..., 3, 10]."""
    a = (np.asarray(a, np.float32) - MEAN) / STD; return a.reshape(*a.shape[:-2], 10)


def load(root, split, limit=None):
    """Frames [pairs, 6, 3, 112, 112] uint8, actions [pairs, 3, 10], block positions [pairs, 2, 4, 2] in px of the 224 frame (only for `direct` and the reader)."""
    import lance
    d = lance.dataset(f"{root}/components/{TASK}/{split}"); n, rest = divmod(d.count_rows(), 40); assert rest == 0 and n == {"training": 32768, "development": 256}[split], "the data did not download completely"; n = min(n, limit or n)
    X = torch.empty((n, 6, 3, PX, PX), dtype=torch.uint8, device=DEV); Y, A, name = np.empty((n, 2, 4, 2), np.float32), np.empty((n, 3, 10), np.float32), np.empty(n, object)

    def part(r):
        a, b = r; m = b - a; rows = np.arange(a * 40, b * 40)
        t = d.take(rows.tolist(), columns=["pair_id", "hidden_mode", "step_idx", "action", "state"]).to_pydict()
        ids, md = np.array(t["pair_id"]).reshape(m, 40), np.array(t["hidden_mode"]).reshape(m, 2, 20); name[a:b] = ids[:, 0]
        assert (ids == ids[:, :1]).all() and (np.array(t["step_idx"]).reshape(m, 2, 20) == np.arange(20)).all() and (md[:, 0] == "low_friction").all() and (md[:, 1] == "high_friction").all(), "order of the rows"
        act = np.array(t["action"], np.float32).reshape(m, 2, 20, 2); assert (act[:, 0] == act[:, 1]).all(), "actions must be equal within a pair"; A[a:b] = norm(act[:, 0, :15].reshape(m, 3, 5, 2))
        Y[a:b] = np.array(t["state"], np.float32).reshape(m, 2, 20, -1)[:, :, ::5, 2:4] * 224 / 512
        im = np.stack([G.shrink(bytes(x)) for x in d.take(rows[::5].tolist(), columns=["pixels"]).to_pydict()["pixels"]]).reshape(m, 8, PX, PX, 3)
        assert (im[:, 0] == im[:, 4]).all() and (im[:, 2] == im[:, 6]).all(), "frames 0 and 2 must be shared"
        X[a:b] = torch.from_numpy(im[:, [0, 1, 2, 3, 5, 7]]).permute(0, 1, 4, 2, 3).to(DEV)
    with ThreadPoolExecutor(os.cpu_count() or 2) as p: list(p.map(part, [(i, min(i + 128, n)) for i in range(0, n, 128)]))
    assert len(set(name)) == n, "repeated pairs"
    return X, torch.tensor(A, device=DEV), torch.tensor(Y, device=DEV)


# ---------- network: the same, plus the action of each step ----------
class Net(G.Net):
    def __init__(s): super().__init__(); s.act = nn.Sequential(nn.Linear(10, 256), nn.GELU(), nn.Linear(256, 256))

    def predict(s, z, a):
        m = torch.triu(torch.full((3, 3), float("-inf"), device=z.device), 1); return z[:, :3] + s.out(s.tr(s.inp(z[:, :3]) + s.act(a) + s.pos, mask=m))


def train(conf, seed, data, dev, steps, log, bs=256, lr=1e-3, cap=2400):
    X, A, Y = data; torch.manual_seed(seed); net = Net().to(DEV); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps)))); arm = ARM.to(DEV); t0 = time.time(); cut = 0
    for i in range(steps):
        k = torch.randint(len(X), (bs,), generator=g).to(DEV); j = torch.randint(2, (bs,), generator=g).to(DEV)
        x = X[k[:, None], arm[j]]; z = net.encode(x); q = net.predict(z, A[k]); L = {}
        if conf == "direct": y = (Y[k, j] - 112) / 50; L["position"] = (net.head(z) - y).square().mean(); L["step"] = (25 * (net.head(q[:, 2]) - net.head(z[:, 2]) - y[:, 3] + y[:, 2])).square().mean()
        else:
            a, b, c = G.CONF[conf]; u = int("skip" in conf); L["prediction"] = (q - z[:, 1:])[:, u:].square().mean((0, 2)).sum() / 3; L["sigreg"] = a * sigreg(z.transpose(0, 1))
            if c:
                f = x.float(); d = net.diff((f[:, 1:] - f[:, :-1]).div(127.5).flatten(0, 1)).reshape(-1, 3, D)
                L["difference"] = c * (net.pair(torch.cat([z[:, :-1], z[:, 1:]], -1)) - d).square().mean(); L["sigreg of differences"] = b * sigreg(d.transpose(0, 1))
        loss = sum(L.values()); opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); cut = cut + (gn > 1)
        if not torch.isfinite(gn): raise RuntimeError(f"gradient is not finite at step {i}")
        if i == 199:
            if DEV == "cuda": torch.cuda.synchronize()
            full = (time.time() - t0) / 200 * steps; print(f"  {conf} {seed}: at the pace of the first 200 steps the whole model takes ≈ {full/60:.0f} min", flush=True)
            if full > cap: raise RuntimeError(f"too slow: {full/60:.0f} min per model, limit {cap/60:.0f}")
        if (i + 1) % log == 0:
            r = evaluate(net, conf, dev); print(f"  {conf} {seed} step {i+1}: " + ", ".join(f"{n} {v.item():.4f}" for n, v in L.items()), {n: r[n] for n in ("score", "NRE")}, f"{time.time()-t0:.0f} s", flush=True); net.train()
    print(f"  {conf} {seed}: gradient clipped on {100 * float(cut) / steps:.0f}% of steps", flush=True); return net.eval()


# ---------- scoring ----------
@torch.no_grad()
def feats(net, X, A, h=(0, 1, 2)):
    """Features of the frames [n, 2, 4, D] and prediction of frame 3 [n, 2, D]; h: which frames are given as the history."""
    z = torch.cat([net.encode(x) for x in X.split(64)])[:, ARM.to(DEV)]; return z, net.predict(z.flatten(0, 1)[:, list(h)], A.repeat_interleave(2, 0))[:, 2].reshape(-1, 2, D)


@torch.no_grad()
def reader(net, tr, dev):
    """Diagnostic, not part of the score: is there a trace of friction in the features of frame 1? The linear reader is trained on 4096 training pairs and checked on Development."""
    X, A, Y = (v[:4096] for v in tr); z, _ = feats(net, X, A); v, _ = feats(net, *dev[:2]); one = torch.eye(D, device=DEV, dtype=torch.double)
    F = z.double().reshape(-1, D); mu, sd = F.mean(0), F.std(0) + 1e-6; fit = lambda F, B: torch.linalg.solve(F.T @ F + 1e-4 * len(F) * one, F.T @ B); st = lambda q: (q.double() - mu) / sd
    B = Y.double().reshape(-1, 2); c = B.mean(0); W = fit(st(F), B - c); read = lambda q: st(q) @ W + c; Yd = dev[2].double()
    gap = lambda k: ((read(v[:, 1, k]) - read(v[:, 0, k])) * (Yd[:, 1, k] - Yd[:, 0, k])).sum(-1) / (Yd[:, 1, k] - Yd[:, 0, k]).square().sum(-1)        # 1: the whole shift between worlds is visible, 0: none of it
    w = fit(st(z[:, :, 1]).reshape(-1, D), torch.tensor([-1.0, 1.0], device=DEV, dtype=torch.double).repeat(len(z))); s = st(v[:, :, 1]) @ w
    return {"position error, px": round((read(v) - Yd).norm(dim=-1).median().item(), 2), "visible share of the shift between worlds, frames 1 and 3": [round(gap(k).median().item(), 2) for k in (1, 3)],
            "world from frame 1 alone (linear)": round(50 * ((s[:, 0] < 0).double().mean() + (s[:, 1] >= 0).double().mean()).item(), 1),
            "distance between worlds in features, share of spread, frames 1 and 3": [round(((v[:, 0, k] - v[:, 1, k]).square().sum(-1).mean() / (2 * z.reshape(-1, D).var(0).sum())).sqrt().item(), 3) for k in (1, 3)]}


@torch.no_grad()
def evaluate(net, conf, dev, tr=None):
    net.eval(); X, A, Y = dev; z, q = feats(net, X, A)
    if conf == "direct": return metrics(Y[:, :, 2] + (net.head(q) - net.head(z[:, :, 2])) * 50, Y[:, :, 3])
    r = metrics(q, z[:, :, 3])
    if tr: r |= {f"score with history {h}": metrics(feats(net, X, A, h)[1], z[:, :, 3])["score"] for h in ((1, 1, 2), (0, 0, 2))} | reader(net, tr, dev)
    if tr: tz, tq = feats(net, tr[0][:256], tr[1][:256]); m = metrics(tq, tz[:, :, 3]); r["on 256 training pairs: score, NRE"] = [m["score"], m["NRE"]]
    return r


# ---------- Test: the authors' reader and score ----------
@torch.no_grad()
def test(a, split):
    sys.path.insert(0, a.code)
    from pathlib import Path
    from contextworld.benchmarks.contact_friction_icl_data import _read_lance_pairs
    from contextworld.benchmarks.contact_friction_icl_score import contact_friction_prediction_metrics
    if split == "test": fetch(a.data, ["test"])
    t = _read_lance_pairs(Path(f"{a.data}/components/{TASK}/{split}").resolve(), expected_pairs=256, expected_split={"test": "validation", "development": "loader_validation"}[split]); hit, res = {}, {}
    px = torch.tensor(np.stack([[[G.halve(f) for f in e] for e in p] for p in (t.low_pixels, t.high_pixels)])).permute(0, 1, 2, 5, 3, 4).to(DEV); act = torch.tensor(norm(t.raw_action_blocks[:, :3]), device=DEV)
    for f in sorted(glob.glob(f"{a.out}/full/*.pt")):
        name = os.path.basename(f)[:-3]
        if name.startswith("direct") or not os.path.exists(f[:-2] + "json"): continue
        net = Net().to(DEV); net.load_state_dict(torch.load(f, map_location=DEV, weights_only=True)); net.eval(); z = [torch.cat([net.encode(b) for b in w.split(64)]) for w in px]; q = [net.predict(w, act)[:, 2] for w in z]; N = lambda v: v.cpu().numpy()
        m, rows = contact_friction_prediction_metrics(pair_ids=t.pair_ids, predicted_low=N(q[0]), predicted_high=N(q[1]), target_low=N(z[0][:, 3]), target_high=N(z[1][:, 3])); r = m["latent_response"]
        hit[name] = np.array([(v["low_friction"]["correct_future"] + v["high_friction"]["correct_future"]) / 2 for v in rows])
        res[name] = {"score": round(100 * m["correct_future_rate"], 2), "history": round(100 * m["correct_history_rate"], 2), "NRE": round(r["normalized_response_error"], 3), "gain": round(r["response_gain"], 3)}; print(split, name, json.dumps(res[name], ensure_ascii=False), flush=True)
    pick = np.random.default_rng(0).integers(0, 256, (2000, 256))
    for s in "123":
        for x, y in (("ours", "lewm"), ("lewm skip 0-1", "lewm"), ("ours skip 0-1", "lewm"), ("ours", "lewm skip 0-1"), ("ours skip 0-1", "ours")):
            if f"{x}-{s}" in hit and f"{y}-{s}" in hit: d = 100 * (hit[f"{x}-{s}"] - hit[f"{y}-{s}"]); print(f"{x} minus {y}, seed {s}: {d.mean():.2f}", np.percentile(d[pick].mean(1), [2.5, 97.5]).round(1).tolist())
    return res


# ---------- run ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["full", "test", "check"], default="full"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--data", default="cw_data"); ap.add_argument("--out", default="friction_runs"); ap.add_argument("--code", default="cw"); a = ap.parse_args()
    if a.stage != "full": test(a, "test" if a.stage == "test" else "development"); print("===== END ====="); raise SystemExit
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (turn on the T4 in Colab)", flush=True)
    if DEV == "cpu" and not a.quick: raise SystemExit("Without a GPU this takes many hours. Runtime -> Change runtime type -> T4 GPU.")
    t0 = time.time()
    if not a.quick or not os.path.isdir(a.data): fetch(a.data, ["training", "development"])
    print(f"data on disk, {time.time()-t0:.0f} s", flush=True); T, V = load(a.data, "training", 256 if a.quick else None), load(a.data, "development", 16 if a.quick else None)
    print(f"training on {len(T[0])} pairs, Development {len(V[0])} pairs, {time.time()-t0:.0f} s", flush=True); steps = 6 if a.quick else 4000
    out = f"{a.out}/{'quick' if a.quick else 'full'}"; os.makedirs(out, exist_ok=True); res = {}
    for conf, seed in [("direct", 1)] + [(c, s) for s in ((1,) if a.quick else (1, 2, 3)) for c in CONF]:
        name = f"{conf}-{seed}"; f = f"{out}/{name}.json"
        if os.path.exists(f) and not a.quick: res[name] = json.load(open(f)); print(name, "already done", flush=True)
        else:
            t1 = time.time()
            try: net = train(conf, seed, T, V, steps, max(1, steps // 4)); torch.save(net.state_dict(), f[:-4] + "pt"); res[name] = {**evaluate(net, conf, V, T), "min": round((time.time() - t1) / 60, 1)}; json.dump(res[name], open(f, "w"), ensure_ascii=False)
            except (RuntimeError, AssertionError) as e: res[name] = {"failure": str(e)[:300]}
            print("==", name, json.dumps(res[name], ensure_ascii=False), flush=True)
        if a.quick: continue
        if conf == "direct" and res[name].get("score", 0) < 80: print("STOP as planned: even the network trained on positions can't see friction in these frames."); break
    print(f"\n===== RESULTS ===== total {(time.time()-t0)/60:.0f} min"); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in res.items()]
