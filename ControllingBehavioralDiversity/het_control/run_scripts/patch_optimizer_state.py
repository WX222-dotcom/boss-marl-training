"""Patch a checkpoint's optimizer state to add zero-initialized entries for buffer-backed
"parameters" that TensorDictParams sweeps into the actor's param tree but that never
receive a gradient (DiCo's `desired_snd` / `estimated_snd` buffers), so they never appear
in Experiment._optimizers_state_dict()'s saved entry (skipped there via
`if not state: continue  # never stepped yet`) but ARE present in the freshly-constructed
optimizer's param_groups on restore, which makes Experiment._load_optimizers_state_dict
treat them as a missing/mismatched layout and raise.

The added state is inert: Adam skips any param whose .grad is None at step() time, and
these buffers never accumulate a gradient, so a zero step/exp_avg/exp_avg_sq is exactly
what a from-scratch run would have for them too. This does not change training in any way,
it just satisfies the strict-restore check.
"""
import argparse
import shutil

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to the checkpoint .pt file to patch")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the checkpoint (a .bak copy is kept alongside it). Default writes "
        "<checkpoint>.patched.pt instead.",
    )
    args = parser.parse_args()

    # No map_location: keep every tensor on whatever device it was saved from. Loading with
    # map_location="cpu" would silently move the WHOLE checkpoint (replay buffer contents
    # included) onto CPU, corrupting device placement for everything, not just the entries
    # being patched here.
    ckpt = torch.load(args.checkpoint, weights_only=False)
    loss_agents = ckpt["loss_agents"]
    opt = ckpt["optimizers"]

    patched = []
    for opt_key, entry in opt.items():
        prefix = "actor_network_params." if "actor" in opt_key else "value_network_params."
        candidates = [
            k
            for k in loss_agents.keys()
            if k.startswith(prefix) and k not in entry and (k.endswith(".desired_snd") or k.endswith(".estimated_snd"))
        ]
        for name in candidates:
            ref = loss_agents[name]
            entry[name] = {
                "step": torch.tensor(0.0, device=ref.device),
                "exp_avg": torch.zeros_like(ref),
                "exp_avg_sq": torch.zeros_like(ref),
            }
            patched.append(f"{opt_key} :: {name}")

    if not patched:
        print("Nothing to patch -- no missing desired_snd/estimated_snd optimizer entries found.")
        return

    print(f"Patched {len(patched)} entries:")
    for p in patched:
        print(" ", p)

    if args.in_place:
        backup = args.checkpoint + ".bak"
        shutil.copy2(args.checkpoint, backup)
        out_path = args.checkpoint
        print(f"Backed up original to {backup}")
    else:
        out_path = args.checkpoint + ".patched.pt"

    torch.save(ckpt, out_path)
    print(f"Wrote patched checkpoint to {out_path}")


if __name__ == "__main__":
    main()
