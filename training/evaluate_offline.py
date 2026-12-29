#!/usr/bin/env python3
"""Offline (open-loop) check of a trained LeRobot policy against recorded episodes. No robot needed.

For every frame of the chosen episodes, the policy sees the recorded observation (state and camera images)
and predicts an action, exactly as `lerobot-rollout` would on the robot (same pre/post-processors,
`select_action`, `reset()` per episode). The prediction is compared with the action the teleoperator
recorded at that frame. Reports MAE/RMSE per joint, and optionally plots predicted vs recorded trajectories.

This measures imitation accuracy, not task success: errors do not compound because the policy never acts.
On episodes the policy was trained on (training used --dataset.eval_split=0 by default) it only shows that
the checkpoint loads and fits; for a real signal use episodes recorded after training, or compare checkpoints.

    pip install "lerobot[dataset]==0.6.1" matplotlib   # same LeRobot as the training image
    aws s3 sync s3://<bucket>/lerobot-vla/checkpoints/<job>/<job>/checkpoints/020000/pretrained_model ./act_020000
    python evaluate_offline.py --policy-path ./act_020000 --episodes 0 1 2 --plot plot.png
    python evaluate_offline.py --policy-path ./act_010000 --policy-path ./act_020000 --episodes 0 1 2   # compare
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", action="append", required=True,
                   help="Local pretrained_model/ directory (or unpacked model.tar.gz). Repeat to compare checkpoints")
    p.add_argument("--dataset", default=None, help="Dataset repo id (default: the one in train_config.json)")
    p.add_argument("--dataset-root", default=None, help="Local dataset directory instead of the Hub cache")
    p.add_argument("--episodes", type=int, nargs="+", default=None, help="Episode indices to evaluate (default: 0)")
    p.add_argument("--sample-episodes", type=int, default=0,
                   help="Instead of --episodes, evaluate N episodes spread evenly across the dataset")
    p.add_argument("--max-frames", type=int, default=0, help="Cap frames per episode (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=4, help="Video-decoding workers")
    p.add_argument("--plot", default=None, help="Write predicted-vs-recorded joint plots of the first episode here")
    return p.parse_args()


def load_policy(path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device  # checkpoints from SageMaker say "cuda"
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


@torch.inference_mode()
def run_episodes(policies, dataset, max_frames: int, num_workers: int, device: str):
    """Decode each frame once and feed it to every policy; yield one result per episode.

    Yields (episode_index, [predicted [T, A] per policy], recorded [T, A], [s in select_action per policy]).
    One dataset holding all selected episodes: LeRobot then downloads all their files at once (a dataset
    object per episode would find a partial local cache and fail to load later episodes).
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    ep, n_ep = None, 0

    def new_episode():
        for policy, _, _ in policies:
            policy.reset()  # clears ACT's action queue / temporal ensembler between episodes
        return [[] for _ in policies], [], [0.0] * len(policies)

    preds, gts, secs = new_episode()
    for frame in loader:
        e = int(frame["episode_index"])
        if e != ep:
            if gts:
                yield ep, [torch.stack(p) for p in preds], torch.stack(gts), secs
            ep, n_ep = e, 0
            preds, gts, secs = new_episode()
        if max_frames and n_ep >= max_frames:
            continue
        n_ep += 1
        obs = {k: v for k, v in frame.items() if k.startswith("observation.")}
        obs["task"] = frame["task"]
        for k, (policy, pre, post) in enumerate(policies):
            batch = pre(dict(obs))
            sync(); t0 = time.perf_counter()
            action = policy.select_action(batch)
            sync(); secs[k] += time.perf_counter() - t0
            preds[k].append(post(action).reshape(-1).float().cpu())
        gts.append(frame["action"].reshape(-1).float())
    if gts:
        yield ep, [torch.stack(p) for p in preds], torch.stack(gts), secs


def main() -> None:
    args = parse_args()
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    repo_id = args.dataset or json.loads(
        (Path(args.policy_path[0]) / "train_config.json").read_text())["dataset"]["repo_id"]
    meta = LeRobotDatasetMetadata(repo_id, root=args.dataset_root)
    names = meta.features["action"].get("names") or [f"a{i}" for i in range(meta.features["action"]["shape"][0])]
    if args.sample_episodes:
        n_ep = min(args.sample_episodes, meta.total_episodes)
        args.episodes = sorted({round(i * (meta.total_episodes - 1) / max(n_ep - 1, 1)) for i in range(n_ep)})
    args.episodes = args.episodes or [0]
    bad = [e for e in args.episodes if not 0 <= e < meta.total_episodes]
    if bad:
        raise SystemExit(f"{repo_id} has {meta.total_episodes} episodes; invalid: {bad}")
    print(f"dataset {repo_id}: {meta.total_episodes} episodes @ {meta.fps} fps, cameras {meta.camera_keys}")
    print(f"episodes {args.episodes}, device {args.device}"
          + (f" ({torch.cuda.get_device_name(0)})" if args.device.startswith("cuda") else ""))

    labels = [Path(p).name for p in args.policy_path]
    policies = [load_policy(p, args.device) for p in args.policy_path]
    A = len(names)
    err_abs = [torch.zeros(A) for _ in policies]
    err_sq = [torch.zeros(A) for _ in policies]
    secs, n = [0.0] * len(policies), 0
    first_episode_traces = {}
    print(f"\n{'episode':>8s} {'frames':>7s}  " + "  ".join(f"{l:>12s}" for l in labels) + "   (MAE)")
    ds = LeRobotDataset(repo_id, root=args.dataset_root, episodes=args.episodes)
    for e, preds, gt, ep_secs in run_episodes(policies, ds, args.max_frames, args.num_workers, args.device):
        maes = []
        for k, pred in enumerate(preds):
            d = pred - gt
            err_abs[k] += d.abs().sum(0); err_sq[k] += (d ** 2).sum(0); secs[k] += ep_secs[k]
            maes.append(d.abs().mean().item())
        n += len(gt)
        print(f"{e:8d} {len(gt):7d}  " + "  ".join(f"{m:12.3f}" for m in maes))
        if not first_episode_traces:
            first_episode_traces = {labels[k]: (preds[k], gt) for k in range(len(preds))}

    print(f"\nMAE per joint over {n} frames, {len(args.episodes)} episodes (units of the dataset's action)")
    print(f"{'joint':<20s} " + " ".join(f"{l:>12s}" for l in labels))
    for j, name in enumerate(names):
        print(f"{name:<20s} " + " ".join(f"{(err_abs[k][j] / n):12.3f}" for k in range(len(policies))))
    print(f"{'ALL (MAE)':<20s} " + " ".join(f"{(err_abs[k] / n).mean():12.3f}" for k in range(len(policies))))
    print(f"{'ALL (RMSE)':<20s} " + " ".join(f"{math.sqrt(float((err_sq[k] / n).mean())):12.3f}" for k in range(len(policies))))
    print(f"{'select_action ms/f':<20s} " + " ".join(f"{1000 * secs[k] / n:12.2f}" for k in range(len(policies))))
    best = min(range(len(policies)), key=lambda k: float((err_abs[k] / n).mean()))
    print(f"\nlowest MAE: {labels[best]}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 3
        rows = math.ceil(len(names) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows), squeeze=False)
        gt = next(iter(first_episode_traces.values()))[1]
        for j, name in enumerate(names):
            ax = axes[j // cols][j % cols]
            ax.plot(gt[:, j], color="black", lw=1.5, label="recorded")
            for label, (pred, _) in first_episode_traces.items():
                ax.plot(pred[:, j], lw=1, label=label)
            ax.set_title(name)
            ax.set_xlabel("frame")
        for k in range(len(names), rows * cols):
            axes[k // cols][k % cols].axis("off")
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"{repo_id} episode {min(args.episodes)}: predicted vs recorded action")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"\nplot -> {args.plot}")


if __name__ == "__main__":
    main()
