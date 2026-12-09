"""Create (once) the IAM role SageMaker assumes for training and hosting."""
import json

import boto3

ROLE_NAME = "SageMakerReadmissionRole"
TRUST = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
                   "Action": "sts:AssumeRole"}],
}

iam = boto3.client("iam")
try:
    arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    print("role exists:", arn)
except iam.exceptions.NoSuchEntityException:
    arn = iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(TRUST),
                          Description="Execution role for the readmission-risk SageMaker demo")["Role"]["Arn"]
    # Grants access to S3 buckets whose name contains "sagemaker" (the session default bucket).
    iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
    print("created:", arn)
