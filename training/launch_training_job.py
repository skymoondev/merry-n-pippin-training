#!/usr/bin/env python3
"""Launch a LeRobot policy training job on Amazon SageMaker Training Jobs (SDK v3).

Adapted from the aws-samples generative-ai-on-amazon-sagemaker LeRobot example (MIT-0). Resources come from the
CDK stacks in ../infra: the bucket, the job role, the image repo and the MLflow App are read from the SSM
parameters /hor/* of the current region, so no account id or ARN is ever typed or committed.

Example: the ACT workflow test, 10k steps, a checkpoint and a validation loss every 2k
    python launch_training_job.py --model act --instance-type ml.g6.2xlarge \
        --image-tag <tag> --dataset-revision <hf commit> --eval-split 0.090909 \
        --steps 10000 --save-freq 2000 --eval-steps 2000 --job-name act-wf-test-01

Requires: pip install "sagemaker>=3.22" boto3
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import time

import boto3
from sagemaker.core.helper.session_helper import Session
from sagemaker.train import ModelTrainer
from sagemaker.core.shapes import InstancePreference, MetricDefinition
from sagemaker.core.training.configs import (
    CheckpointConfig,
    Compute,
    InputData,
    Networking,
    OutputDataConfig,
    SourceCode,
    StoppingCondition,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SSM_PREFIX = "/hor"


def hor_params(region: str) -> dict[str, str]:
    """The /hor/* SSM parameters written by the HorTraining stack: bucket, training-role-arn, ecr-repo-uri,
    mlflow-app-arn."""
    ssm = boto3.client("ssm", region_name=region)
    out: dict[str, str] = {}
    for page in ssm.get_paginator("get_parameters_by_path").paginate(Path=SSM_PREFIX):
        for prm in page["Parameters"]:
            out[prm["Name"][len(SSM_PREFIX) + 1:]] = prm["Value"]
    return out


def code_version() -> str:
    """git describe of this repo, ending in -dirty for uncommitted changes; 'uncommitted' before the first commit."""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=HERE, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


# LeRobot logs one line every --log_freq steps, e.g.
#   step:8K smpl:130K ep:534 epch:7.13 loss:0.024 grdn:0.611 lr:1.8e-05 updt_s:1.898 data_s:0.004
# SageMaker applies these regexes to the CloudWatch log stream and publishes the captures as metrics
# (namespace /aws/sagemaker/TrainingJobs, dimension TrainingJobName), charted on the job's console page.
METRIC_DEFINITIONS = [
    MetricDefinition(name="loss", regex=r"loss:([0-9.eE+-]+)"),
    MetricDefinition(name="eval_loss", regex=r"eval_loss=([0-9.eE+-]+)"),
    MetricDefinition(name="grad_norm", regex=r"grdn:([0-9.eE+-]+)"),
    MetricDefinition(name="lr", regex=r"lr:([0-9.eE+-]+)"),
    MetricDefinition(name="update_s", regex=r"updt_s:([0-9.eE+-]+)"),
    MetricDefinition(name="dataloading_s", regex=r"data_s:([0-9.eE+-]+)"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    presets = sorted(f.stem for f in pathlib.Path(HERE, "src", "presets").glob("*.env"))
    p.add_argument("--model", choices=presets, default="act",
                   help="Policy preset from src/presets/<model>.env")
    p.add_argument("--image-uri", default=os.environ.get("TRAINING_IMAGE_URI"),
                   help="ECR URI of the image built from docker/Dockerfile (or set TRAINING_IMAGE_URI)")
    p.add_argument("--role", default=os.environ.get("SAGEMAKER_ROLE_ARN"),
                   help="SageMaker execution role ARN (or set SAGEMAKER_ROLE_ARN)")
    p.add_argument("--bucket", default=None, help="S3 bucket for outputs/checkpoints (default: SDK default bucket)")
    p.add_argument("--instance-type", default="ml.g7e.8xlarge",
                   help="One type, or a comma-separated list in priority order (instance preferences). "
                        "GPUs per instance are detected in the container")
    p.add_argument("--instance-count", type=int, default=1)
    p.add_argument("--volume-size", type=int, default=300, help="EBS volume in GB (dataset cache + checkpoints)")
    p.add_argument("--max-runtime", type=int, default=12 * 3600, help="Hard stop in seconds")
    p.add_argument("--spot", action="store_true",
                   help="Managed Spot training; interrupted jobs resume from the last checkpoint in S3")
    p.add_argument("--max-wait", type=int, default=None,
                   help="With --spot: max seconds including waiting for Spot capacity (default: 2 x --max-runtime)")
    p.add_argument("--max-pending", type=int, default=None,
                   help="How long to wait for capacity before failing (seconds, 1800..28 days). Default: SageMaker default")
    p.add_argument("--keep-alive", type=int, default=0,
                   help="Warm pool seconds (e.g. 1800) to make repeated launches start in seconds")
    p.add_argument("--image-tag", default=None, help="Tag in the hor-train repo (alternative to --image-uri)")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    p.add_argument("--dataset-repo-id", default="filesmuggler/so101_vials_act_v1")
    p.add_argument("--dataset-revision", default=None, help="Hub commit of the dataset (pin it for every real run)")
    p.add_argument("--eval-split", default=None,
                   help="Held-out fraction per task for the validation loss (the dataset card prints it)")
    p.add_argument("--eval-steps", type=int, default=0, help="Validation loss every N steps (0 = off)")
    p.add_argument("--max-eval-samples", type=int, default=0, help="Cap on validation frames (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-s3-uri", default=None,
                   help="Optional S3 prefix holding a LeRobot v3 dataset; mounted as channel 'dataset'. "
                        "If omitted the job streams the dataset from the Hugging Face Hub.")
    p.add_argument("--input-mode", choices=["File", "FastFile"], default="File",
                   help="S3 channel input mode. FastFile streams objects on first access (good for large video datasets)")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=None, help="Per-GPU micro batch (preset default if omitted)")
    p.add_argument("--peft", action="store_true",
                   help="LoRA fine-tune (pi05) instead of full fine-tune; for 24-48 GB GPUs")
    p.add_argument("--distributed", choices=["ddp", "fsdp"], default="ddp",
                   help="Multi-GPU mode via accelerate (LeRobot 0.6.1). fsdp needs FSDP_WRAP_CLS in the preset")
    p.add_argument("--save-freq", type=int, default=2500)
    p.add_argument("--num-workers", type=int, default=None, help="Dataloader workers per process (default: vCPUs per GPU, max 8)")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                   help="Hugging Face token (or set HF_TOKEN). Needed for GR00T (Cosmos-Reason2-2B gate) and pi0.5 "
                        "(PaliGemma gate). Passed to the job as the HF_TOKEN environment variable.")
    p.add_argument("--wandb", action="store_true", help="Enable W&B logging (needs WANDB_API_KEY in the environment)")
    p.add_argument("--mlflow-tracking-arn", default=os.environ.get("MLFLOW_TRACKING_ARN"),
                   help="ARN of a SageMaker MLflow App or tracking server (or set MLFLOW_TRACKING_ARN). Enables live "
                        "logging of metrics, config and checkpoint events from the job. The execution role needs "
                        "sagemaker:CallMlflowAppApi (MLflow App) or sagemaker-mlflow:* (tracking server)")
    p.add_argument("--mlflow-experiment", default=None, help="MLflow experiment name (default: so101-vials-<model>)")
    p.add_argument("--mlflow-run-name", default=None, help="MLflow run name (default: the job name)")
    p.add_argument("--mlflow-log-checkpoints", action="store_true",
                   help="Also upload every checkpoint's pretrained_model/ to the MLflow run (large for 3B policies)")
    p.add_argument("--no-mlflow-system-metrics", action="store_true",
                   help="Disable MLflow's CPU/GPU/memory sampler (rank 0 host only)")
    p.add_argument("--subnets", default=None,
                   help="Comma-separated subnet IDs. Required for EFA on multi-node p5/g7e.48xlarge jobs; "
                        "all subnets should be in AZs that offer the instance type")
    p.add_argument("--security-group-ids", default=None,
                   help="Comma-separated SG IDs; the SG must allow all inbound/outbound traffic to itself (EFA)")
    p.add_argument("--job-name", default=None, help="Checkpoint prefix; reuse the same name to resume a run")
    p.add_argument("--extra-args", default="", help="Extra lerobot-train flags appended verbatim. Use the = form because the value starts with '--': "
                        "--extra-args='--policy.tune_diffusion_model=false --dataset.revision=main'")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="Extra environment variable(s) for the container, e.g. --env OMP_NUM_THREADS=2")
    p.add_argument("--no-wait", action="store_true", help="Return right after submission")
    p.add_argument("--dry-run", action="store_true", help="Print the configuration and exit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # The SDK's client-side role check (iam:SimulatePrincipalPolicy) wrongly fails the HorTraining role: it wants
    # ec2 VPC actions the job doesn't use (no VPC) and cloudwatch:PutMetricData without the role's namespace
    # condition, and raises RoleValidationError. The role is defined and checked in ../infra, so skip it.
    # SAGEMAKER_VALIDATE_ROLE=true in the environment turns the check back on.
    os.environ.setdefault("SAGEMAKER_VALIDATE_ROLE", "false")
    hor = hor_params(args.region)
    args.role = args.role or hor.get("training-role-arn")
    args.bucket = args.bucket or hor.get("bucket")
    if not args.image_uri and args.image_tag and hor.get("ecr-repo-uri"):
        args.image_uri = f"{hor['ecr-repo-uri']}:{args.image_tag}"
    if args.mlflow_tracking_arn is None:
        args.mlflow_tracking_arn = hor.get("mlflow-app-arn")
    if not args.image_uri or not args.role or not args.bucket:
        raise SystemExit("no image, role or bucket: deploy the HorStorage and HorTraining stacks (../infra) in "
                         f"{args.region}, and give --image-tag (or --image-uri)")
    args.mlflow_experiment = args.mlflow_experiment or f"so101-vials-{args.model}"
    if args.eval_steps and not args.eval_split:
        raise SystemExit("--eval-steps needs --eval-split")

    # The bucket from the stack, also for the SDK's source-code uploads (never the SDK's own default bucket).
    session = Session(boto_session=boto3.Session(region_name=args.region), default_bucket=args.bucket,
                      default_bucket_prefix="jobs")
    bucket = args.bucket
    instance_types = [t.strip() for t in args.instance_type.split(",") if t.strip()]
    if len(instance_types) > 1 and args.spot:
        raise SystemExit("--spot cannot be combined with an instance type list")
    if args.spot and args.max_wait is not None and args.max_wait <= args.max_runtime:
        raise SystemExit("--max-wait must be larger than --max-runtime")
    if args.mlflow_tracking_arn and args.wandb:
        raise SystemExit("--mlflow-tracking-arn and --wandb are mutually exclusive (LeRobot has one logger hook)")
    if args.mlflow_tracking_arn and not args.mlflow_tracking_arn.startswith("arn:aws"):
        raise SystemExit("--mlflow-tracking-arn must be an ARN (…:mlflow-app/… or …:mlflow-tracking-server/…)")
    job_name = args.job_name or f"lerobot-{args.model}{'-lora' if args.peft else ''}-{instance_types[0].replace('ml.', '').replace('.', '-')}-x{args.instance_count}"
    run_id = f"{job_name}-{time.strftime('%Y%m%d-%H%M%S')}"

    # Everything under src/ (train.sh + presets/) is synced into /opt/ml/code at job start.
    source_code = SourceCode(
        source_dir=os.path.join(HERE, "src"),
        command=f"bash train.sh --model {args.model} {args.extra_args}".strip(),
    )

    # g5/g6/g6e/g7e sizes with fixed local NVMe cap VolumeSizeInGB (xlarge = 250 GB); clamp to avoid a
    # ValidationException. Other sizes have >= 450 GB.
    volume = min(args.volume_size, 250) if any(t.endswith(".xlarge") for t in instance_types) else args.volume_size
    compute = Compute(
        instance_type=instance_types[0] if len(instance_types) == 1 else None,
        instance_preferences=[InstancePreference(instance_type=t) for t in instance_types] if len(instance_types) > 1 else None,
        instance_count=args.instance_count,
        volume_size_in_gb=volume,
        keep_alive_period_in_seconds=args.keep_alive or None,
        enable_managed_spot_training=args.spot or None,
    )

    environment = {
        "JOB_NAME": job_name,
        "DATASET_REPO_ID": args.dataset_repo_id,
        "SEED": str(args.seed),
        "EVAL_STEPS": str(args.eval_steps),
        "MAX_EVAL_SAMPLES": str(args.max_eval_samples),
        "CODE_VERSION": code_version(),
        "STEPS": str(args.steps),
        "SAVE_FREQ": str(args.save_freq),
        "WANDB_ENABLE": "true" if args.wandb else "false",
    }
    if args.dataset_revision:
        environment["DATASET_REVISION"] = args.dataset_revision
    if args.eval_split:
        environment["EVAL_SPLIT"] = str(args.eval_split)
    if args.batch_size is not None:
        environment["BATCH_SIZE"] = str(args.batch_size)
    if args.peft:
        environment["PEFT"] = "1"
    environment["DISTRIBUTED"] = args.distributed
    if args.num_workers:
        environment["NUM_WORKERS"] = str(args.num_workers)
    if args.hf_token:
        environment["HF_TOKEN"] = args.hf_token
    elif hor.get("hf-token-secret-arn"):
        # The job reads the token from Secrets Manager (train.sh), so it never appears in the job's description.
        environment["HF_TOKEN_SECRET_ARN"] = hor["hf-token-secret-arn"]

    # Checkpoints are synced to S3 continuously; relaunch with the same --job-name to resume.
    checkpoint_config = CheckpointConfig(
        s3_uri=f"s3://{bucket}/checkpoints/{job_name}",
        local_path="/opt/ml/checkpoints",
    )

    # MLflow: train.sh switches to src/lerobot_train_mlflow.py when MLFLOW_TRACKING_URI is set. The ARN is the
    # tracking URI; sagemaker-mlflow in the image signs requests with the job's execution role (no secrets).
    if args.mlflow_tracking_arn:
        environment.update({
            "MLFLOW_TRACKING_URI": args.mlflow_tracking_arn,
            "MLFLOW_EXPERIMENT_NAME": args.mlflow_experiment,
            "MLFLOW_RUN_NAME": args.mlflow_run_name or job_name,
            "MLFLOW_LOG_CHECKPOINTS": "1" if args.mlflow_log_checkpoints else "0",
            "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING": "false" if args.no_mlflow_system_metrics else "true",
            "CHECKPOINT_S3_URI": checkpoint_config.s3_uri,
        })

    for kv in args.env:  # last, so --env can override anything above
        k, _, v = kv.partition("=")
        environment[k] = v
    output_config = OutputDataConfig(s3_output_path=f"s3://{bucket}/jobs/output")
    stopping = StoppingCondition(max_runtime_in_seconds=args.max_runtime,
                                 max_wait_time_in_seconds=(args.max_wait or 2 * args.max_runtime) if args.spot else None,
                                 max_pending_time_in_seconds=args.max_pending)

    networking = None
    if args.subnets or args.security_group_ids:
        if not (args.subnets and args.security_group_ids):
            raise SystemExit("--subnets and --security-group-ids must be given together")
        networking = Networking(
            subnets=args.subnets.split(","),
            security_group_ids=args.security_group_ids.split(","),
        )
    elif args.instance_count > 1:
        print("WARNING: multi-node without --subnets/--security-group-ids: NCCL will use TCP, not EFA.")

    input_data = None
    if args.dataset_s3_uri:
        input_data = [InputData(channel_name="dataset", data_source=args.dataset_s3_uri)]

    if args.dry_run:
        print(f"job:          {run_id}")
        print(f"image:        {args.image_uri}")
        print(f"compute:      {args.instance_count} x {args.instance_type}, {args.volume_size} GB{', Spot' if args.spot else ''}")
        print(f"command:      {source_code.command}")
        print(f"checkpoints:  {checkpoint_config.s3_uri}")
        print(f"output:       {output_config.s3_output_path}")
        print(f"input:        {args.dataset_s3_uri or 'Hugging Face Hub (' + args.dataset_repo_id + ')'}")
        print(f"mlflow:       {args.mlflow_tracking_arn + ' / ' + args.mlflow_experiment if args.mlflow_tracking_arn else 'off'}")
        print(f"networking:   {networking.model_dump(exclude_none=True) if networking else 'SageMaker-managed (no EFA)'}")
        print(f"environment:  { {k: ('***' if k == 'HF_TOKEN' else v) for k, v in environment.items()} }")
        return

    trainer = ModelTrainer(
        training_image=args.image_uri,
        source_code=source_code,
        compute=compute,
        networking=networking,
        environment=environment,
        checkpoint_config=checkpoint_config,
        output_data_config=output_config,
        stopping_condition=stopping,
        role=args.role,
        base_job_name=job_name,
        training_input_mode=args.input_mode,
        sagemaker_session=session,
    ).with_metric_definitions(METRIC_DEFINITIONS)

    print(f"Submitting {run_id} on {args.instance_count} x {args.instance_type} ...")
    trainer.train(input_data_config=input_data, wait=not args.no_wait)

    if args.mlflow_tracking_arn:
        print(f"MLflow: experiment '{args.mlflow_experiment}', run '{environment['MLFLOW_RUN_NAME']}' in {args.mlflow_tracking_arn}")
        print("  open the UI: SageMaker Studio > MLflow, or aws sagemaker create-presigned-mlflow-app-url --arn <arn>")

    if args.no_wait:
        print("Monitor with:")
        print(f"  aws sagemaker describe-training-job --training-job-name <name starting with {job_name}> "
              "--query '{Status: TrainingJobStatus, Secondary: SecondaryStatus}'")
        print("Logs: CloudWatch log group /aws/sagemaker/TrainingJobs")


if __name__ == "__main__":
    main()
