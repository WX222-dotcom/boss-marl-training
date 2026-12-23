"""Extract a slim, self-describing common-prey file from a BenchMARL checkpoint.

    python make_prey_file.py --ckpt <run>/checkpoints/checkpoint_N.pt --out common_prey/prey_X.pt \
        --source "FuPS seed 0 freeze@3M" [--unsquashed]

Keeps only loss_agents' actor_params.* (what FixedPrey reads) plus a prey_meta record.
--unsquashed: assert the source was trained with simple_tag_prey_unsquashed=True (DiCo model,
process_shared=False on the prey); required for a DiCo-keyed (shared_mlp.*) source.
"""
import argparse, hashlib
from pathlib import Path
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--unsquashed", action="store_true")
a = ap.parse_args()
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
actor = {k: v for k, v in c["loss_agents"].items() if k.startswith("actor_params.")}
dico = any(".shared_mlp." in k for k in actor)
if dico and not a.unsquashed:
    raise SystemExit("DiCo-keyed prey: pass --unsquashed only if the run used simple_tag_prey_unsquashed=True")
h = hashlib.sha256()
for k in sorted(actor):
    if not k.split(".")[-1].startswith("__") and ".agent_mlps." not in k and not k.endswith("_snd"):
        h.update(k.replace(".shared_mlp.", ".mlp.").replace("actor_params.", "").encode())
        h.update(v.contiguous().numpy().tobytes() if (v := actor[k]) is not None else b"")
a.out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"loss_agents": actor,
            "prey_meta": {"source": a.source, "ckpt": str(a.ckpt.resolve()), "unsquashed": bool(a.unsquashed),
                          "dico_keys": dico, "hash": h.hexdigest()[:16]}}, a.out)
print(f"saved {a.out}  keys={len(actor)}  dico_keys={dico}  hash={h.hexdigest()[:16]}")
