"""Final score of the trained damping models with the full ContextWorld scorer. Run ONCE, after --stage full.
python score_test.py --code CONTEXTWORLD_CODE_FOLDER --data cw_data --runs damping_runs/full                Test
python score_test.py ... --split development      checks this script: the score must match damping.py"""
import argparse, glob, hashlib, json, os, sys
from pathlib import Path
import numpy as np, torch
import damping as G

ap = argparse.ArgumentParser(); ap.add_argument("--code", required=True); ap.add_argument("--data", default="cw_data"); ap.add_argument("--runs", default="damping_runs/full"); ap.add_argument("--split", choices=["test", "development"], default="test"); a = ap.parse_args()
sys.path.insert(0, a.code)
from contextworld.benchmarks.adapters import AdapterProtocol, LatentWorldModelAdapter
from contextworld.benchmarks.motion_damping_bundle_score import evaluate_motion_damping_bundle_model as on_test
from contextworld.benchmarks.bundle_development import evaluate_bundle_development_model as on_dev


class Ours(LatentWorldModelAdapter):
    def __init__(s, path):
        s.net = G.Net().to(G.DEV); s.net.load_state_dict(torch.load(path, map_location=G.DEV, weights_only=True)); s.net.eval(); s.path, s.sha = str(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()
    protocol = property(lambda s: AdapterProtocol(3, 5, 2, 1))
    metadata = property(lambda s: {"checkpoint_path": s.path, "checkpoint_sha256": s.sha, "family": "small-jepa"})
    def frozen_state_hash(s):
        h = hashlib.sha256(); [h.update(v.detach().cpu().numpy().tobytes()) for v in s.net.state_dict().values()]; return h.hexdigest()
    @torch.no_grad()
    def enc(s, px, n):
        x = np.stack([G.halve(p) for p in px.reshape(-1, *px.shape[-3:])]); return torch.cat([s.net.encode(torch.tensor(b).permute(0, 3, 1, 2).to(G.DEV)) for b in np.array_split(x, max(1, len(x) // n))])
    def encode_pixels(s, pixels, *, batch_size): return s.enc(pixels, batch_size).cpu().numpy()
    @torch.no_grad()
    def rollout_latents(s, input_pixels, raw_action_blocks, *, batch_size):
        z = s.enc(input_pixels, batch_size).reshape(len(input_pixels), 3, -1); return s.net.predict(z)[:, 2:].cpu().numpy()


if a.split == "test":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1"); from huggingface_hub import snapshot_download
    snapshot_download("ag6666/ContextWorld", repo_type="dataset", revision=G.REV, local_dir=a.data, allow_patterns=[f"components/{G.TASK}/test/*"])
root = Path(a.data).resolve(); res, hit = {}, {}
for f in sorted(glob.glob(f"{a.runs}/*.pt")):
    name = os.path.basename(f)[:-3]
    if name.startswith("direct"): continue                       # `direct` answers with a position, not features: the scorer can't take it
    if not os.path.exists(f[:-2] + "json"): print(name, "UNFINISHED, skipped"); continue
    kw = dict(adapter=Ours(f), model_name=name, training_recipe="small-jepa", training_seed=int(name.rsplit("-", 1)[1]))
    full = (on_test(**kw, repo_root=root, test_bundle_root=root) if a.split == "test" else on_dev(**kw, task="motion_damping", benchmark_root=root, include_records=True)); m = full["metrics"]; r = m["latent_response"]
    rows = sorted(full["records"], key=lambda q: int(q["pair_id"].split("-")[-2])); assert [int(q["pair_id"].split("-")[-2]) for q in rows] == list(range(256))
    hit[name] = np.array([(q["faster_decay"]["correct_future"] + q["no_extra_decay"]["correct_future"]) / 2 for q in rows]).reshape(128, 2).mean(1)       # mean score of a there-and-back scene
    assert abs(hit[name].mean() - m["correct_future_rate"]) < 1e-9
    res[name] = {"score": round(100 * m["correct_future_rate"], 2), "history": round(100 * m["correct_history_rate"], 2), "NRE": round(r["normalized_response_error"], 3), "gain": round(r["response_gain"], 3)}; print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
pick = np.random.default_rng(0).integers(0, 128, (2000, 128))
for n in hit:           # score difference of two variants with the same seed; interval over scenes
    if n.startswith(("ours", "motionjepa")):
        for b in hit:
            if b != n and b.rsplit("-", 1)[1] == n.rsplit("-", 1)[1]: d = 100 * (hit[n] - hit[b]); print(f"{n} minus {b}: {d.mean():.2f}", [round(v, 1) for v in np.percentile(d[pick].mean(1), [2.5, 97.5])])
print("===== END =====")
