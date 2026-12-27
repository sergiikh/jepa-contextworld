"""Does a frame-difference loss help a small JEPA on the ContextWorld motion damping task (pusht-motion-damping)?

Frames 0-2 show a sliding block; frame 3 is the question. In one world it slows down faster; frame 2 and the actions are the same in both.
This script only uses Training and Development. It doesn't even download Test: that is scored once, separately, with the authors' scorer (score_test.py).

python damping.py --stage control --diff ours     control: the same extra loss describes the next frame, not the difference
python damping.py --quick            checks that everything runs to the end (little data, a few steps)
python damping.py --stage probe      probe: 6 runs, one seed each, Development
python damping.py --stage full --jepa lewm --diff ours     full run: 3 seeds of each of the four variants; skips finished models
"""
import argparse, io, json, math, os, time
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")        # otherwise thousands of lines of output
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TASK, REV = "pusht-motion-damping", "7333a70f44bbe96ed84ac8dfb565e65766cd2194"
PX, D = 112, 192
ARM = torch.tensor([[0, 1, 6, 2], [3, 4, 6, 5]])        # frame 2 is shared by the pair, so 7 frames per pair are stored, not 8
# weight of SIGReg on frames, of SIGReg on differences, of the difference loss
CONF = {"lewm": (0.09, 0, 0), "stronger": (0.25, 0, 0),              # plain JEPA: LeWM's weight and MotionJEPA's weight
        "lewm skip 0-1": (0.09, 0, 0),                          # step 0-1 can't be predicted from a single frame
        "ours": (0.09, 0.09, 1.0), "motionjepa": (0.25, 2.0, 0.5)}     # with the extra loss: my weights and the MotionJEPA paper's weights
CONF |= {f"{k} skip 0-1": CONF[k] for k in ("ours", "motionjepa")}         # the extra loss together with the skipped step
CONF |= {"ours, frame": CONF["ours"], "motionjepa, frame": CONF["motionjepa"]}      # control: the same extra loss describes the next frame, not the difference


# ---------- data ----------
def fetch(root):
    from huggingface_hub import snapshot_download
    snapshot_download("ag6666/ContextWorld", repo_type="dataset", revision=REV, local_dir=root,
                      allow_patterns=[f"components/{TASK}/{s}/*" for s in ("training", "development")])


def halve(a):
    """224 -> 112: integer mean of each 2x2 square. The Test scoring does the same (score_test.py)."""
    a = np.asarray(a, np.uint16); return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8)


def shrink(b):
    from PIL import Image
    return halve(Image.open(io.BytesIO(b)).convert("RGB"))


def load(root, split, limit=None):
    """Frames [pairs, 7, 3, 112, 112] uint8 on the GPU and block positions [pairs, 2, 4, 2] in pixels of the 224 frame (only for `direct` and the reader)."""
    import lance
    d = lance.dataset(f"{root}/components/{TASK}/{split}"); n, rest = divmod(d.count_rows(), 40); assert rest == 0 and n == {"training": 32768, "development": 256}[split], "the data did not download completely"; n = min(n, limit or n)
    X = torch.empty((n, 7, 3, PX, PX), dtype=torch.uint8, device=DEV); Y = np.empty((n, 2, 4, 2), np.float32)

    def part(r):
        a, b = r; m = b - a; rows = np.arange(a * 40, b * 40)
        t = d.take(rows.tolist(), columns=["pair_id", "hidden_mode", "step_idx", "action", "state", "hidden_motion_damping"]).to_pydict()
        ids, md = np.array(t["pair_id"]).reshape(m, 40), np.array(t["hidden_mode"]).reshape(m, 2, 20)
        assert (ids == ids[:, :1]).all() and (np.array(t["step_idx"]).reshape(m, 2, 20) == np.arange(20)).all() and (md == md[:, :, :1]).all() and (md[:, 0] != md[:, 1]).all()
        assert not np.any(t["action"]), "all actions are zero in this task"
        assert (np.array(t["hidden_motion_damping"]).reshape(m, 2, 20).argmin(1) == 0).all(), "the world where the block slows down faster must come first"
        num = [int(v.split("-")[-2]) for v in ids[:, 0]]; assert num == list(range(a, b)), "order of the pairs"
        Y[a:b] = np.array(t["state"], np.float32).reshape(m, 2, 20, 7)[:, :, ::5, 2:4] * 224 / 512
        assert np.abs(Y[a:b, 0, 2] - Y[a:b, 1, 2]).max() < 1e-3, "the block position in frame 2 must be shared"
        px = [bytes(x) for x in d.take(rows[::5].tolist(), columns=["pixels"]).to_pydict()["pixels"]]
        im = np.stack([shrink(x) for x in px]).reshape(m, 8, PX, PX, 3)
        assert (im[:, 2] == im[:, 6]).all(), "frame 2 must be shared"
        X[a:b] = torch.from_numpy(im[:, [0, 1, 3, 4, 5, 7, 2]]).permute(0, 1, 4, 2, 3).to(DEV)
    with ThreadPoolExecutor(os.cpu_count() or 2) as p: list(p.map(part, [(i, min(i + 128, n)) for i in range(0, n, 128)]))
    return X, torch.tensor(Y, device=DEV)


# ---------- network ----------
class Net(nn.Module):
    """Works on 112x112 frames: each 2x2 square is first folded into channels, so nothing is lost. No action input: actions are always zero here."""
    def __init__(s):
        super().__init__(); c = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, 3, k, 1), nn.GroupNorm(8, o), nn.GELU())
        enc = lambda: nn.Sequential(nn.PixelUnshuffle(2), c(12, 32, 2), c(32, 64, 2), c(64, 128, 2), c(128, 64, 1), nn.Flatten(), nn.Linear(64 * 49, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, D))
        s.enc, s.diff = enc(), enc(); s.inp, s.pos = nn.Linear(D, 256), nn.Parameter(torch.zeros(3, 256))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 768, 0.0, "gelu", batch_first=True, norm_first=True), 4, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, D)); s.head = nn.Linear(D, 2)
        s.pair = nn.Sequential(nn.Linear(2 * D, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, D))

    def encode(s, x): return s.enc(x.flatten(0, -4).float().div(127.5).sub(1)).reshape(*x.shape[:-3], D)
    def predict(s, z):
        """Features of frames 1, 2, 3 from frames 0, 0-1, 0-2, as in LeWM; the mask stops it from looking ahead."""
        m = torch.triu(torch.full((3, 3), float("-inf"), device=z.device), 1); return z[:, :3] + s.out(s.tr(s.inp(z[:, :3]) + s.pos, mask=m))


def sigreg(z, m=1024):
    """Formula from the stable-worldmodel code (loss.py), z [time, examples, features]."""
    A = torch.randn(z.shape[-1], m, device=z.device); A = A / A.norm(dim=0); t = torch.linspace(0, 3, 17, device=z.device); dt = 3 / 16
    w = torch.full((17,), 2 * dt, device=z.device); w[[0, -1]] = dt; phi = torch.exp(-t ** 2 / 2); h = (z @ A).unsqueeze(-1) * t
    return ((((h.cos().mean(-3) - phi) ** 2 + h.sin().mean(-3) ** 2) @ (w * phi)) * z.shape[-2]).mean()


def train(conf, seed, data, dev, steps, log, bs=256, lr=1e-3, cap=2400):
    X, Y = data; torch.manual_seed(seed); net = Net().to(DEV); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps)))); arm = ARM.to(DEV); t0 = time.time(); cut = 0
    for i in range(steps):
        k = torch.randint(len(X), (bs,), generator=g).to(DEV); j = torch.randint(2, (bs,), generator=g).to(DEV)
        x = X[k[:, None], arm[j]]; z = net.encode(x); q = net.predict(z); L = {}
        if conf == "direct": y = (Y[k, j] - 112) / 50; L["position"] = (net.head(z) - y).square().mean(); L["step"] = (25 * (net.head(q[:, 2]) - net.head(z[:, 2]) - y[:, 3] + y[:, 2])).square().mean()   # the step in units of 2 px
        else:
            a, b, c = CONF[conf]; u = int("skip" in conf); L["prediction"] = (q - z[:, 1:])[:, u:].square().mean((0, 2)).sum() / 3; L["sigreg"] = a * sigreg(z.transpose(0, 1))
            if c:
                f = x.float(); f = f[:, 1:].div(127.5).sub(1) if conf.endswith("frame") else (f[:, 1:] - f[:, :-1]).div(127.5); d = net.diff(f.flatten(0, 1)).reshape(-1, 3, D)
                L["difference"] = c * (net.pair(torch.cat([z[:, :-1], z[:, 1:]], -1)) - d).square().mean(); L["sigreg of differences"] = b * sigreg(d.transpose(0, 1))
        loss = sum(L.values()); opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); cut = cut + (gn > 1)
        if not torch.isfinite(gn): raise RuntimeError(f"gradient is not finite at step {i}")
        if i == 199:
            if DEV == "cuda": torch.cuda.synchronize()
            full = (time.time() - t0) / 200 * steps; print(f"  {conf} {seed}: at the pace of the first 200 steps the whole model takes ≈ {full/60:.0f} min", flush=True)
            if full > cap: raise RuntimeError(f"too slow: {full/60:.0f} min per model, limit {cap/60:.0f}")
        if (i + 1) % log == 0:
            r = evaluate(net, conf, dev); print(f"  {conf} {seed} step {i+1}: " + ", ".join(f"{n} {v.item():.4f}" for n, v in L.items()), {n: r[n] for n in ("score", "history", "NRE")}, f"{time.time()-t0:.0f} s", flush=True); net.train()
    print(f"  {conf} {seed}: gradient clipped on {100 * float(cut) / steps:.0f}% of steps" + (f", peak memory {torch.cuda.max_memory_reserved()/2**30:.1f} GiB" if DEV == "cuda" else ""), flush=True)
    return net.eval()


# ---------- scoring ----------
@torch.no_grad()
def feats(net, X):
    """Features of the real frames [n, 2, 4, D] and predicted features of frame 3 [n, 2, D]."""
    z = torch.cat([net.encode(x) for x in X.split(64)])[:, ARM.to(DEV)]; return z, net.predict(z.flatten(0, 1))[:, 2].reshape(-1, 2, z.shape[-1])


def metrics(p, t):
    """The authors' scores: strictly closer to its own future; the same seen from the future; NRE and gain (paired_latent_response.py)."""
    p, t = p.double(), t.double(); e = lambda a, b: (a - b).square().mean(-1); hit = (e(p, t) < e(p, t.flip(1))).double().mean(1); hist = (e(p, t) < e(p.flip(1), t)).double().mean(1)
    dp, dt = p[:, 1] - p[:, 0], t[:, 1] - t[:, 0]; assert torch.isfinite(p).all() and torch.isfinite(t).all() and (dt != 0).any(1).all(), "broken features, or the two answers are identical"
    scene = hit.cpu().numpy().reshape(-1, 2).mean(1)     # two neighbouring pairs: on damping the same scene, moving there and back
    pick = np.random.default_rng(0).integers(0, len(scene), (2000, len(scene))); lo, hi = np.percentile(scene[pick].mean(1), [2.5, 97.5]).tolist()
    return {"score": round(100 * hit.mean().item(), 2), "interval": [round(100 * lo, 1), round(100 * hi, 1)], "history": round(100 * hist.mean().item(), 2),
            "NRE": round(((dp - dt).square().sum() / dt.square().sum()).item(), 3), "gain": round(((dp * dt).sum() / dt.square().sum()).item(), 3)}


@torch.no_grad()
def history(net, X):
    """Diagnostic: score when only one of the early frames is given instead of the history 0-1-2. Frame 2 alone must give at most 50."""
    z, _ = feats(net, X); f = z.flatten(0, 1); return {f"score with history {h}": metrics(net.predict(f[:, h])[:, 2].reshape(-1, 2, D), z[:, :, 3])["score"] for h in ([2, 2, 2], [0, 0, 2], [1, 1, 2])}


@torch.no_grad()
def reader(net, train_set, dev):
    """Diagnostic only, not part of the score: a linear map from features to the block position. Is the block visible in real frames, and which step was predicted?"""
    X, Y = train_set; m = min(len(X), 4096); z, _ = feats(net, X[:m]); train_z = z; A = z.double().reshape(-1, D); mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd
    B = Y[:m].double().reshape(-1, 2); c = B.mean(0); W = torch.linalg.solve(A.T @ A + 1e-4 * len(A) * torch.eye(D, device=DEV, dtype=torch.double), A.T @ (B - c)); read = lambda v: (v.double() - mu) / sd @ W + c
    z, q = feats(net, dev[0]); Yd = dev[1].double(); p2 = read(z[:, :, 2]); true = Yd[:, :, 3] - Yd[:, :, 2]; got = read(q) - p2; real = read(z[:, :, 3]) - p2; med = lambda v: [round(x, 2) for x in v.norm(dim=-1).median(0).values.tolist()]
    def world(k):                   # can the world be told from a SINGLE frame k: linear classifier on features, trained on Training, checked on Development
        F1 = (train_z[:, :, k].double().reshape(-1, D) - mu) / sd; g = torch.tensor([-1.0, 1.0], device=DEV, dtype=torch.double).repeat(len(F1) // 2)
        w = torch.linalg.solve(F1.T @ F1 + 1e-4 * len(F1) * torch.eye(D, device=DEV, dtype=torch.double), F1.T @ g); f1 = ((z[:, :, k].double() - mu) / sd) @ w; return round(50 * ((f1[:, 0] < 0).double().mean() + (f1[:, 1] >= 0).double().mean()).item(), 1)
    along = lambda v: [round(x, 2) for x in ((v * true).sum(-1) / true.norm(dim=-1)).median(0).values.tolist()]         # along the true motion: moving backwards gives a minus
    return {"position error on real frames, px": round((read(z) - Yd).norm(dim=-1).median().item(), 2), "step [slows faster, slower], px: truth": med(true), "from the real frame 3": along(real), "predicted": along(got),
            "step vector error: from the real frame": med(real - true), "from the prediction": med(got - true), "world from a single frame 0, 1, 2": [world(k) for k in range(3)], "feature spread": round(sd.mean().item(), 3)}


@torch.no_grad()
def evaluate(net, conf, dev, train_set=None):
    net.eval(); X, Y = dev; z, q = feats(net, X)
    if conf == "direct":            # scored by the step: position in frame 2 + predicted step, so a constant reading error does no harm
        return {**metrics(Y[:, :, 2] + (net.head(q) - net.head(z[:, :, 2])) * 50, Y[:, :, 3]), "score by absolute position": metrics(net.head(q) * 50 + 112, Y[:, :, 3])["score"]}
    return {**metrics(q, z[:, :, 3]), **({**history(net, X), **reader(net, train_set, dev)} if train_set else {})}


# ---------- run ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["probe", "full", "control"], default="probe"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", default="cw_data"); ap.add_argument("--out", default="damping_runs"); ap.add_argument("--jepa", choices=["lewm", "stronger"]); ap.add_argument("--diff", choices=["ours", "motionjepa"]); a = ap.parse_args()
    if a.stage == "full" and not a.quick and not (a.jepa and a.diff): raise SystemExit("The full run needs --jepa and --diff.")
    if a.stage == "control" and not a.quick and not a.diff: raise SystemExit("The control needs --diff.")
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (turn on the T4 in Colab)", flush=True)
    if DEV == "cpu" and not a.quick: raise SystemExit("Without a GPU this takes many hours. Runtime -> Change runtime type -> T4 GPU.")
    t0 = time.time()
    if not a.quick or not os.path.isdir(a.data): fetch(a.data)          # skips what is already downloaded, resumes what was cut off
    print(f"data on disk, {time.time()-t0:.0f} s", flush=True); T, V = load(a.data, "training", 256 if a.quick else None), load(a.data, "development", 16 if a.quick else None)
    print(f"training on {len(T[0])} pairs, Development {len(V[0])} pairs, {time.time()-t0:.0f} s", flush=True)
    steps = 6 if a.quick else 4000
    plan = [(c, 100) for c in ("direct", "lewm", "ours", "motionjepa", "stronger", "lewm skip 0-1")] + [("ours, frame", 100), ("ours skip 0-1", 100)] * a.quick if a.stage == "probe" or a.quick else [(a.diff + ", frame", s) for s in (1, 2, 3)] if a.stage == "control" else [(c, s) for s in (1, 2, 3) for c in (a.diff, a.jepa, "lewm skip 0-1", a.diff + " skip 0-1")]
    out = f"{a.out}/{'quick' if a.quick else a.stage}"; os.makedirs(out, exist_ok=True); res = {}
    for conf, seed in plan:
        name = f"{conf}-{seed}"; f = f"{out}/{name}.json"
        if os.path.exists(f) and os.path.exists(f[:-4] + "pt") and not a.quick:
            res[name] = json.load(open(f))
            if conf != "direct" and "world from a single frame 0, 1, 2" not in res[name]:      # model trained by an earlier version of the script: add the missing measurements
                net = Net().to(DEV); net.load_state_dict(torch.load(f[:-4] + "pt", map_location=DEV, weights_only=True)); res[name] |= evaluate(net, conf, V, T); json.dump(res[name], open(f, "w"), ensure_ascii=False)
            print(name, "already done", flush=True); continue
        t1 = time.time()
        try: net = train(conf, seed, T, V, steps, max(1, steps // 4)); torch.save(net.state_dict(), f"{out}/{name}.pt"); res[name] = {**evaluate(net, conf, V, T), "min": round((time.time() - t1) / 60, 1)}; json.dump(res[name], open(f, "w"), ensure_ascii=False)
        except (RuntimeError, AssertionError) as e: res[name] = {"failure": str(e)[:300]}
        print("==", name, res[name], flush=True)
    print(f"\n===== RESULTS ===== {a.stage}, total {(time.time()-t0)/60:.0f} min"); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in res.items()]; print("===== END =====")
