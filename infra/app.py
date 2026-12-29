#!/usr/bin/env python3
"""CDK app: HorStorage (bucket, image repo, MLflow App; retained data) and HorTraining (job role, SSM, budget).

    uv run cdk synth --strict && uv run cdk diff && uv run cdk deploy --all
"""

import aws_cdk as cdk
from cdk_nag import AwsSolutionsChecks

from hor_infra.settings import PROJECT_TAG, Settings
from hor_infra.storage_stack import StorageStack
from hor_infra.training_stack import TrainingStack

s = Settings.load()
app = cdk.App()
env = cdk.Environment(account=s.account, region=s.region)

storage = StorageStack(app, "HorStorage", env=env,
                       description="merry-n-pippin: bucket, training image repo, MLflow App")
TrainingStack(app, "HorTraining", env=env, storage=storage, budget_usd=s.budget_usd, budget_email=s.budget_email,
              description="merry-n-pippin: training job role, SSM parameters, monthly budget")

cdk.Tags.of(app).add("Project", PROJECT_TAG)
cdk.Validations.of(app).add_plugins(AwsSolutionsChecks(app))
app.synth()
