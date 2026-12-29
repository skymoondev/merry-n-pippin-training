#!/usr/bin/env python3
"""Serve a trained LeRobot policy (ACT, pi0.5, ...) behind the GR00T policy-server protocol.

The Sim-to-Real SO-101 workshop runs GR00T as a ZeroMQ server (`run_gr00t_server.py`, port 5555) and drives it
from two clients: `lerobot_eval.py` (Isaac Lab, success rate + recorded episodes) and `so101_eval.py` (real arm).
This script speaks the same protocol, so both clients run a LeRobot checkpoint from these SageMaker jobs unchanged:

    REQ {"endpoint": "get_action", "data": {"observation": obs, "options": ...}}   msgpack, ndarrays as .npy bytes
        obs["video"][camera]        uint8 (1, 1, H, W, 3)
        obs["state"]["single_arm"]  (1, 1, 5)   joint positions in the teleop dataset units
        obs["state"]["gripper"]     (1, 1, 1)
        obs["language"]["annotation.human.task_description"]  [[str]]
    REP [action, info]   action["single_arm"] (1, T, 5), action["gripper"] (1, T, 1): the policy's whole action
        chunk (T = chunk_size x action_repeat, 200 for ACT with --action-repeat 2). info has "policy",
        "inference_ms", "n_action_steps", "chunk_size" and "action_repeat": the client executes
        n_action_steps x action_repeat steps (or its --action_horizon), then asks again.
    plus "reset" (clears the policy's action queue), "ping", "kill", "get_modality_config".

Camera names: the model's (from config.json) unless --rename-map maps client names to them. Images of another size
are resized to the training resolution (a warning says so: matching the camera to the training data is better).

    pip install "lerobot==0.6.1" pyzmq msgpack          # same LeRobot as the training image
    python serve_policy.py --policy-path ./act_020000                                  # Isaac Lab eval client
    python serve_policy.py --policy-path ./act_020000 \\
        --rename-map '{"wrist": "ego", "front": "external_D455"}'                       # so101_eval.py (real arm)
"""
from __future__ import annotations

import argparse
import io
import json
import time

import msgpack
import numpy as np
import torch
import torch.nn.functional as F
import zmq

TASK_KEY = "annotation.human.task_description"


# --- wire format: identical to gr00t.policy.server_client.MsgSerializer -------------------------------------------
def _encode(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj


def _decode(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


def to_bytes(data) -> bytes:
    return msgpack.packb(data, default=_encode)


def from_bytes(data: bytes):
    return msgpack.unpackb(data, object_hook=_decode)


# --- policy ------------------------------------------------------------------------------------------------------
class LeRobotChunkPolicy:
    """Wraps a LeRobot policy: GR00T-style observation dict in, unnormalized action chunk out."""

    def __init__(self, path: str, device: str, rename_map: dict[str, str] | None, action_repeat: int = 1):
        self.action_repeat = action_repeat
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device  # checkpoints from SageMaker say "cuda"
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        feats = self.policy.config.input_features
        # model camera name -> (C, H, W)
        self.cameras = {k.removeprefix("observation.images."): tuple(v.shape)
                        for k, v in feats.items() if k.startswith("observation.images.")}
        self.state_dim = feats["observation.state"].shape[0]
        self.action_dim = self.policy.config.output_features["action"].shape[0]
        if (self.state_dim, self.action_dim) != (6, 6):
            raise SystemExit(f"expected a 6-DoF SO-101 policy (5 arm + gripper), got state {self.state_dim}, "
                             f"action {self.action_dim}")
        self.client_name = {model: client for client, model in (rename_map or {}).items()}  # model -> client
        self.type = cfg.type
        # The policy plays n_action_steps of each chunk (ACT 100, pi0.5 50, GR00T 40); the eval clients execute
        # n_action_steps x action_repeat env steps per query, so they need both.
        self.n_action_steps = getattr(self.policy.config, "n_action_steps", None)
        self.chunk_size = getattr(self.policy.config, "chunk_size", None)
        self._warned: set[str] = set()

    def _image(self, video: dict, cam: str, chw: tuple[int, int, int]) -> torch.Tensor:
        name = self.client_name.get(cam, cam)
        if name not in video:
            raise KeyError(f"camera '{name}' (model camera '{cam}') not in observation; got {list(video)}. "
                           f"Use --rename-map '{{\"<client camera>\": \"{cam}\"}}'")
        img = np.asarray(video[name])
        img = img.reshape(img.shape[-3:])[..., :3]  # drop (B, T) and any alpha channel
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # HWC -> CHW
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        else:
            t = t.float()
            if t.max() > 1.5:  # float image in 0..255
                t = t / 255.0
        if tuple(t.shape[-2:]) != chw[-2:]:
            if name not in self._warned:
                print(f"[WARN] camera '{name}' is {tuple(t.shape[-2:])}, model '{cam}' was trained on {chw[-2:]}: "
                      "resizing. Configure the camera at the training resolution if you can.", flush=True)
                self._warned.add(name)
            t = F.interpolate(t[None], size=chw[-2:], mode="bilinear", align_corners=False, antialias=True)[0]
        return t

    @torch.inference_mode()
    def get_action(self, observation: dict, options: dict | None = None):
        t0 = time.perf_counter()
        st = observation["state"]
        state = np.concatenate([np.asarray(st["single_arm"]).reshape(-1), np.asarray(st["gripper"]).reshape(-1)])
        frame = {"observation.state": torch.from_numpy(state.astype(np.float32))}
        for cam, chw in self.cameras.items():
            frame[f"observation.images.{cam}"] = self._image(observation["video"], cam, chw)
        task = observation.get("language", {}).get(TASK_KEY, "")
        while isinstance(task, (list, tuple)) and task:
            task = task[0]
        frame["task"] = task if isinstance(task, str) else ""

        batch = self.pre(frame)
        chunk = self.policy.predict_action_chunk(batch)  # (1, T, 6), normalized
        chunk = self.post(chunk).float().cpu().numpy().reshape(1, -1, self.action_dim)
        if self.action_repeat > 1:
            # Dataset frames are action_repeat client steps apart (e.g. 30 fps data, 60 Hz Isaac Lab env): resample
            # the chunk to the client's rate, linearly between consecutive joint targets, so the arm moves at the
            # demonstrated speed instead of action_repeat times faster.
            T = chunk.shape[1]
            t_new = np.arange(T * self.action_repeat) / self.action_repeat
            chunk = np.stack([np.interp(t_new, np.arange(T), chunk[0, :, j]) for j in range(self.action_dim)],
                             axis=-1)[None]
        action = {"single_arm": chunk[..., :5].astype(np.float32), "gripper": chunk[..., 5:6].astype(np.float32)}
        return action, {"inference_ms": 1000 * (time.perf_counter() - t0), "policy": self.type,
                        "n_action_steps": self.n_action_steps, "chunk_size": self.chunk_size,
                        "action_repeat": self.action_repeat}

    def warmup(self) -> float:
        """One dummy inference so the client's first request does not pay for CUDA/cuDNN initialisation."""
        obs = {"video": {self.client_name.get(c, c): np.zeros((1, 1, s[1], s[2], 3), np.uint8)
                         for c, s in self.cameras.items()},
               "state": {"single_arm": np.zeros((1, 1, 5), np.float32), "gripper": np.zeros((1, 1, 1), np.float32)}}
        for _ in range(2):
            _, info = self.get_action(obs)
        self.reset()
        return info["inference_ms"]

    def reset(self, options: dict | None = None):
        self.policy.reset()
        return {}

    def get_modality_config(self):
        return {}


# --- server ------------------------------------------------------------------------------------------------------
def serve(policy: LeRobotChunkPolicy, host: str, port: int, api_token: str | None) -> None:
    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://{host}:{port}")
    endpoints = {
        "ping": (lambda: {"status": "ok", "message": "Server is running"}, False),
        "get_action": (policy.get_action, True),
        "reset": (policy.reset, True),
        "get_modality_config": (policy.get_modality_config, False),
    }
    print(f"Server is ready and listening on tcp://{host}:{port}", flush=True)
    n, total_ms = 0, 0.0
    while True:
        try:
            request = from_bytes(sock.recv())
            if api_token is not None and request.get("api_token") != api_token:
                sock.send(to_bytes({"error": "Unauthorized: Invalid API token"}))
                continue
            name = request.get("endpoint", "get_action")
            if name == "kill":
                sock.send(to_bytes({}))
                break
            if name not in endpoints:
                raise ValueError(f"Unknown endpoint: {name}")
            handler, needs_input = endpoints[name]
            result = handler(**(request.get("data") or {})) if needs_input else handler()
            sock.send(to_bytes(result))
            if name == "get_action":
                n += 1; total_ms += result[1]["inference_ms"]
                if n == 1 or n % 100 == 0:
                    print(f"get_action #{n}: {result[1]['inference_ms']:.1f} ms (mean {total_ms / n:.1f} ms)",
                          flush=True)
        except Exception as e:  # keep serving; the client raises on {"error": ...}
            import traceback
            traceback.print_exc()
            sock.send(to_bytes({"error": str(e)}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", required=True, help="Local pretrained_model/ directory (or unpacked model.tar.gz)")
    p.add_argument("--host", default="*", help="Bind address (default: all interfaces, like run_gr00t_server.py)")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rename-map", default=None,
                   help='JSON {"<client camera>": "<model camera>"}, e.g. \'{"wrist": "ego", "front": "external_D455"}\'')
    p.add_argument("--api-token", default=None, help="Require this token in every request")
    p.add_argument("--action-repeat", type=int, default=1,
                   help="Client steps per dataset frame. The client executes one action per step: Isaac Lab "
                        "lerobot_eval steps at 60 Hz, so a policy trained on 30 fps data (ik_pick_place_agent "
                        "records every 2nd env step) needs 2; the real arm at the dataset fps needs 1")
    args = p.parse_args()

    policy = LeRobotChunkPolicy(args.policy_path, args.device, json.loads(args.rename_map) if args.rename_map else None,
                                args.action_repeat)
    cams = ", ".join(f"{policy.client_name.get(c, c)}->{c} {s[2]}x{s[1]}" for c, s in policy.cameras.items())
    print(f"{policy.type} from {args.policy_path} on {args.device}; cameras {cams}; "
          f"chunk {policy.chunk_size} actions, n_action_steps {policy.n_action_steps}"
          + (f", resampled x{args.action_repeat}" if args.action_repeat > 1 else ""), flush=True)
    print(f"warm-up done: {policy.warmup():.1f} ms per inference", flush=True)
    serve(policy, args.host, args.port, args.api_token)


if __name__ == "__main__":
    main()
