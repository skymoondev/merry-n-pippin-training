"""HorStorage: everything that holds data. Termination protection on; the bucket and the MLflow App are retained
when the stack is destroyed, so checkpoints and tracked runs survive a teardown."""

from __future__ import annotations

from aws_cdk import Acknowledgment, Duration, RemovalPolicy, Stack, Validations
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_sagemaker as sagemaker
from constructs import Construct

from hor_infra import settings as cfg

MLFLOW_APP_NAME = "hor-mlflow"
ECR_REPO_NAME = "hor-train"


class StorageStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, termination_protection=True, **kwargs)

        self.bucket = s3.Bucket(
            self, "Bucket",
            bucket_name=f"hor-mlops-{self.account}-{self.region}",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            versioned=False,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="checkpoints-to-glacier-ir",
                    prefix=cfg.PREFIX_CHECKPOINTS,
                    transitions=[s3.Transition(storage_class=s3.StorageClass.GLACIER_INSTANT_RETRIEVAL,
                                               transition_after=Duration.days(30))],
                ),
                s3.LifecycleRule(id="tmp-expires", prefix=cfg.PREFIX_TMP, expiration=Duration.days(7)),
                s3.LifecycleRule(id="abort-incomplete-uploads",
                                 abort_incomplete_multipart_upload_after=Duration.days(7)),
            ],
        )

        # The training image. Rebuildable, so it goes with the stack.
        self.repo = ecr.Repository(
            self, "TrainImageRepo",
            repository_name=ECR_REPO_NAME,
            image_scan_on_push=True,
            image_tag_mutability=ecr.TagMutability.IMMUTABLE,
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
            lifecycle_rules=[
                ecr.LifecycleRule(rule_priority=1, description="untagged images expire after 1 day",
                                  tag_status=ecr.TagStatus.UNTAGGED, max_image_age=Duration.days(1)),
                ecr.LifecycleRule(rule_priority=2, description="keep the newest 3 tagged images",
                                  tag_status=ecr.TagStatus.TAGGED, tag_pattern_list=["*"], max_image_count=3),
            ],
        )

        # MLflow App (serverless): the app's own role reads and writes only the mlflow/ prefix.
        mlflow_role = iam.Role(
            self, "MlflowAppRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="SageMaker MLflow App: artifact store access",
        )
        mlflow_role.apply_removal_policy(RemovalPolicy.RETAIN)  # the retained app keeps working
        self.bucket.grant_read_write(mlflow_role, f"{cfg.PREFIX_MLFLOW}*")
        mlflow_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:ListBucket", "s3:GetBucketLocation"],
            resources=[self.bucket.bucket_arn],
        ))

        self.mlflow_app = sagemaker.CfnMlflowApp(
            self, "MlflowApp",
            name=MLFLOW_APP_NAME,
            artifact_store_uri=self.bucket.s3_url_for_object(cfg.PREFIX_MLFLOW.rstrip("/")),
            role_arn=mlflow_role.role_arn,
            model_registration_mode="AutoModelRegistrationDisabled",
        )
        self.mlflow_app.apply_removal_policy(RemovalPolicy.RETAIN)  # deleting the app deletes every run
        self.mlflow_app.node.add_dependency(mlflow_role)

        Validations.of(self.bucket).acknowledge(Acknowledgment(
            id="AwsSolutions-S1", reason="Single-user training bucket; CloudTrail covers access. Server access "
                                         "logs would need a second bucket and add cost."))
        Validations.of(mlflow_role).acknowledge(Acknowledgment(
            id="AwsSolutions-IAM5", reason="Object wildcard scoped to the mlflow/ prefix of one bucket; the s3 "
                                           "action wildcards come from grant_read_write."))
