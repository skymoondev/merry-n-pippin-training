"""HorTraining: what a training job needs, and nothing that holds data. Safe to destroy and redeploy.

- the SageMaker execution role for training jobs;
- SSM parameters /hor/* that the launcher reads (bucket, role, image repo, MLflow App), so no ARN or account id
  is ever written to a tracked file;
- a Secrets Manager secret for a read-only Hugging Face token, which jobs read at start (train.sh). It's created
  with a random placeholder, which train.sh ignores (anonymous downloads). Put the token in once, without it
  landing in the shell history:
      read -rs HF && aws secretsmanager put-secret-value --region <region> --secret-string "$HF" \
          --secret-id "$(aws ssm get-parameter --region <region> --name /hor/hf-token-secret-arn \
                         --query Parameter.Value --output text)"; unset HF
  Destroying the stack deletes the secret (after the 7-day recovery window); put the token in again after a redeploy;
- a monthly cost budget with email alerts.
"""

from __future__ import annotations

from aws_cdk import Acknowledgment, RemovalPolicy, Stack, Validations
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_secretsmanager as sm
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from hor_infra import settings as cfg
from hor_infra.storage_stack import StorageStack


class TrainingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, storage: StorageStack, budget_usd: int,
                 budget_email: str | None, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        bucket, repo, app = storage.bucket, storage.repo, storage.mlflow_app

        role = iam.Role(
            self, "TrainingJobRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="SageMaker training jobs: checkpoints, job code and output, MLflow logging",
        )
        # S3: code and output under jobs/, checkpoint sync under checkpoints/, MLflow artifacts under mlflow/
        bucket.grant_read_write(role, f"{cfg.PREFIX_JOBS}*")
        bucket.grant_read_write(role, f"{cfg.PREFIX_CHECKPOINTS}*")
        bucket.grant_read_write(role, f"{cfg.PREFIX_MLFLOW}*")
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:ListBucket", "s3:GetBucketLocation"], resources=[bucket.bucket_arn]))
        # the training image
        repo.grant_pull(role)
        # logs and metrics of training jobs
        role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
            resources=[f"arn:{self.partition}:logs:{self.region}:{self.account}"
                       ":log-group:/aws/sagemaker/TrainingJobs*"],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["cloudwatch:PutMetricData"], resources=["*"],
            conditions={"StringLike": {"cloudwatch:namespace": "/aws/sagemaker/*"}},
        ))
        # MLflow: this one app only. MLflow Apps authorize the REST API with sagemaker:CallMlflowAppApi;
        # sagemaker-mlflow:* is the older tracking servers' action and gives a 403 on an app.
        role.add_to_policy(iam.PolicyStatement(
            actions=["sagemaker:CallMlflowAppApi", "sagemaker:DescribeMlflowApp"], resources=[app.attr_arn]))

        # Hugging Face: a read-only token, so dataset and model downloads are authenticated (anonymous downloads
        # are rate-limited per IP) and gated models (GR00T, pi0.5) can be fetched. The job role may only read it.
        hf_token = sm.Secret(
            self, "HfToken",
            description="Read-only Hugging Face token for training jobs (put the value in by hand; never in code)",
            removal_policy=RemovalPolicy.DESTROY,
        )
        hf_token.grant_read(role)

        params = {
            "bucket": bucket.bucket_name,
            "training-role-arn": role.role_arn,
            "ecr-repo-uri": repo.repository_uri,
            "mlflow-app-arn": app.attr_arn,
            "hf-token-secret-arn": hf_token.secret_arn,
        }
        for name, value in params.items():
            ssm.StringParameter(self, f"Param-{name}", parameter_name=f"{cfg.SSM_PREFIX}/{name}", string_value=value)

        if budget_email:
            subscribers = [budgets.CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=budget_email)]
            budgets.CfnBudget(
                self, "MonthlyBudget",
                budget=budgets.CfnBudget.BudgetDataProperty(
                    budget_name="hor-monthly",
                    budget_type="COST",
                    time_unit="MONTHLY",
                    budget_limit=budgets.CfnBudget.SpendProperty(amount=budget_usd, unit="USD"),
                ),
                notifications_with_subscribers=[
                    budgets.CfnBudget.NotificationWithSubscribersProperty(
                        notification=budgets.CfnBudget.NotificationProperty(
                            notification_type=kind, comparison_operator="GREATER_THAN",
                            threshold=pct, threshold_type="PERCENTAGE"),
                        subscribers=subscribers)
                    for kind, pct in (("ACTUAL", 50), ("ACTUAL", 80), ("FORECASTED", 100))
                ],
            )

        Validations.of(role).acknowledge(Acknowledgment(
            id="AwsSolutions-IAM5",
            reason="Object wildcards are scoped to the jobs/, checkpoints/ and mlflow/ prefixes of one bucket; the "
                   "s3 action wildcards come from grant_read_write; log groups are scoped to SageMaker training "
                   "jobs; PutMetricData has no resource-level permissions and is limited by namespace; "
                   "the MLflow actions are limited to one app."))
        Validations.of(hf_token).acknowledge(Acknowledgment(
            id="AwsSolutions-SMG4",
            reason="A Hugging Face token is issued by huggingface.co, not by AWS; a rotation Lambda can't create one. "
                   "It is read-only and replaced by hand."))
