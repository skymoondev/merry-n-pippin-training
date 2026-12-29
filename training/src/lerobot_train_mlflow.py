#!/usr/bin/env python3
"""`lerobot-train` with live logging to SageMaker managed MLflow (LeRobot 0.6.1).

LeRobot 0.6.1 has one experiment-tracking hook: `lerobot_train.train()` builds a `WandBLogger(cfg)` on the
main process (only if `--wandb.enable=true --wandb.project=<x>`) and calls
    log_dict(metrics, step, mode)   every --log_freq steps (rank-reduced averages: loss, grad_norm, lr, ...)
    log_policy(checkpoint_dir)      after every checkpoint save
    log_video(path, step, mode)     after env evaluation
This entry point swaps that class for `MLflowLogger` below and then runs the unmodified `lerobot-train`.
Metrics therefore carry the exact optimizer step, come from rank 0 only, and need no log parsing.

train.sh runs this instead of `lerobot-train` when MLFLOW_TRACKING_URI is set. Environment:
    MLFLOW_TRACKING_URI      ARN of a SageMaker MLflow App or tracking server (resolved by sagemaker-mlflow)
    MLFLOW_EXPERIMENT_NAME   experiment (default: lerobot-vla); also passed as --wandb.project
    MLFLOW_RUN_NAME          run name (default: --job_name)
    MLFLOW_LOG_CHECKPOINTS   "1" to upload each checkpoint's pretrained_model/ as run artifacts (default off:
                             checkpoints already sync to S3; a 3B policy is ~6 GB per checkpoint)
    MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING  "true" for MLflow's CPU/GPU/memory sampler (read by MLflow itself)

Resume: the MLflow run id is stored in cfg.wandb.run_id, which LeRobot saves in every checkpoint's
train_config.json. A job resumed from /opt/ml/checkpoints (spot interruption, same --job-name) reopens the
same run, so the metric curves continue. A run that was not ended cleanly (SIGTERM) stays RUNNING until then.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

DEFAULT_EXPERIMENT = "lerobot-vla"
_MAX_PARAM_LEN = 6000  # MLflow server limit for param values
_BATCH = 100  # MLflow log_batch limit for params


def _flatten(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = str(v)[:_MAX_PARAM_LEN]
    return out


def _sagemaker_tags() -> dict[str, str]:
    tags = {
        "sagemaker.training_job_name": os.environ.get("TRAINING_JOB_NAME", ""),
        "sagemaker.training_job_arn": os.environ.get("TRAINING_JOB_ARN", ""),
        "sagemaker.checkpoint_s3_uri": os.environ.get("CHECKPOINT_S3_URI", ""),
        "lerobot.preset": os.environ.get("LEROBOT_PRESET", ""),
        "lerobot.world_size": os.environ.get("WORLD_SIZE", "1"),
        "lerobot.peft": os.environ.get("PEFT", "0"),
        "dataset.repo_id": os.environ.get("DATASET_REPO_ID", ""),
        "dataset.revision": os.environ.get("DATASET_REVISION", ""),
        "dataset.eval_split": os.environ.get("EVAL_SPLIT", ""),
        "code_version": os.environ.get("CODE_VERSION", ""),
    }
    rc = Path("/opt/ml/input/config/resourceconfig.json")
    if rc.is_file():
        try:
            conf = json.loads(rc.read_text())
            tags["sagemaker.instance_type"] = conf.get("current_instance_type", "")
            tags["sagemaker.instance_count"] = str(len(conf.get("hosts", [])))
        except (OSError, ValueError):
            pass
    return {k: v for k, v in tags.items() if v}


class MLflowLogger:
    """Drop-in replacement for lerobot.common.wandb_utils.WandBLogger (same constructor and methods)."""

    def __init__(self, cfg):
        import mlflow
        from mlflow.entities import Param

        self._mlflow = mlflow
        self._warned = 0
        self.env_fps = cfg.env.fps if cfg.env else None
        self.log_checkpoints = os.environ.get("MLFLOW_LOG_CHECKPOINTS", "0") == "1"

        tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
        mlflow.set_tracking_uri(tracking_uri)
        experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME") or cfg.wandb.project or DEFAULT_EXPERIMENT
        mlflow.set_experiment(experiment)

        # Reopen the run recorded in the checkpoint when resuming; anything unusable starts a new run.
        run = None
        resume_id = cfg.wandb.run_id if cfg.resume else None
        if resume_id:
            try:
                run = mlflow.start_run(run_id=resume_id)
                mlflow.set_tag("lerobot.resumed_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                logging.info(f"MLflow: resuming run {resume_id}")
            except Exception as e:  # e.g. a W&B run id from an earlier W&B-tracked run
                logging.warning(f"MLflow: cannot resume run {resume_id!r} ({e}); starting a new run")
        if run is None:
            run = mlflow.start_run(run_name=os.environ.get("MLFLOW_RUN_NAME") or cfg.job_name,
                                   tags=_sagemaker_tags())
            # Params are immutable in MLflow, so log the full config only once, for a new run.
            params = [Param(k, v) for k, v in _flatten(cfg.to_dict()).items()]
            client = mlflow.MlflowClient()
            for i in range(0, len(params), _BATCH):
                client.log_batch(run.info.run_id, params=params[i:i + _BATCH])

        # LeRobot writes cfg into train_config.json of every checkpoint: this is how a resume finds the run.
        cfg.wandb.run_id = run.info.run_id
        self.run_id = run.info.run_id
        logging.info(f"MLflow: experiment={experiment!r} run_id={self.run_id} tracking={tracking_uri}")

    def _warn(self, what: str, e: Exception) -> None:
        # A tracking hiccup must never stop a long training run; warn a few times, then stay quiet.
        if self._warned < 5:
            logging.warning(f"MLflow {what} failed: {e}")
            self._warned += 1

    def log_dict(self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)
        if custom_step_key is not None:
            step = int(d[custom_step_key])
        metrics = {f"{mode}/{k}": float(v) for k, v in d.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool) and k != custom_step_key}
        if not metrics:
            return
        try:
            # Async: batched in a background thread, flushed by end_run(); no network wait in the step loop.
            self._mlflow.log_metrics(metrics, step=step, synchronous=False)
        except Exception as e:
            self._warn("log_metrics", e)

    def log_policy(self, checkpoint_dir: Path):
        checkpoint_dir = Path(checkpoint_dir)
        try:
            self._mlflow.set_tag("lerobot.last_checkpoint_step", checkpoint_dir.name)
            if self.log_checkpoints:
                self._mlflow.log_artifacts(str(checkpoint_dir / "pretrained_model"),
                                           artifact_path=f"checkpoints/{checkpoint_dir.name}")
        except Exception as e:
            self._warn("log_policy", e)

    def log_video(self, video_path: str, step: int, mode: str = "train"):
        try:
            self._mlflow.log_artifact(video_path, artifact_path=f"{mode}/videos/step_{step}")
        except Exception as e:
            self._warn("log_video", e)


def main() -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    lerobot_train.WandBLogger = MLflowLogger
    status = "FAILED"
    try:
        lerobot_train.main()
        status = "FINISHED"
    except KeyboardInterrupt:
        status = "KILLED"
        raise
    finally:
        # Only the main process ever started a run; end_run() also flushes queued async metrics.
        mlflow = sys.modules.get("mlflow")
        if mlflow is not None and mlflow.active_run() is not None:
            try:
                mlflow.end_run(status=status)
            except Exception as e:
                logging.warning(f"MLflow end_run failed: {e}")


if __name__ == "__main__":
    main()
