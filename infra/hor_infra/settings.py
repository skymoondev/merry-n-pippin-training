"""Deployment settings, read from the environment and from the gitignored infra/.env.

Nothing account-specific is tracked in git: the account comes from the CLI credentials (CDK_DEFAULT_ACCOUNT) and
the budget alert email from .env.
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

ENV_FILE = pathlib.Path(__file__).resolve().parent.parent / ".env"

PROJECT_TAG = "merry-n-pippin"
SSM_PREFIX = "/hor"

# S3 key prefixes in the one bucket
PREFIX_CHECKPOINTS = "checkpoints/"  # SageMaker checkpoint sync, one folder per run
PREFIX_JOBS = "jobs/"  # SDK source-code uploads and job output (model.tar.gz)
PREFIX_MLFLOW = "mlflow/"  # MLflow App artifact store
PREFIX_TMP = "tmp/"  # scratch, expires


def _load_env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            values[k.strip()] = v.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Settings:
    region: str
    account: str | None
    budget_usd: int
    budget_email: str | None

    @classmethod
    def load(cls) -> "Settings":
        env = {**_load_env_file(), **os.environ}
        return cls(
            region=env.get("HOR_REGION", "us-east-2"),
            account=env.get("CDK_DEFAULT_ACCOUNT"),
            budget_usd=int(env.get("HOR_BUDGET_USD", "100")),
            budget_email=env.get("HOR_BUDGET_EMAIL") or None,
        )
