"""Train on SageMaker and deploy a pay-per-request serverless endpoint.

    python aws/setup_role.py          # once: creates the SageMaker execution role
    python aws/deploy.py              # ~10 min: upload data -> training job -> serverless endpoint -> test call
    python aws/teardown.py            # delete the endpoint when you are done

Cost: one ml.m5.large training job for a few minutes (~$0.02) plus serverless
inference billed per request (no idle cost). S3 storage for a 20 MB file is cents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3
import pandas as pd
import sagemaker
from sagemaker.deserializers import JSONDeserializer
from sagemaker.serializers import JSONSerializer
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn import SKLearn

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "readmission-risk-serverless"
ROLE_NAME = "SageMakerReadmissionRole"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parents[1] / "data" / "uci" / "diabetic_data.csv"))
    ap.add_argument("--instance-type", default="ml.m5.large")
    ap.add_argument("--memory-mb", type=int, default=3072)
    args = ap.parse_args()

    sess = sagemaker.Session()
    role = boto3.client("iam").get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    bucket = sess.default_bucket()
    print(f"region={sess.boto_region_name} bucket={bucket}")

    data_uri = sess.upload_data(args.data, bucket=bucket, key_prefix="readmission/data")
    print("data:", data_uri)

    est = SKLearn(
        entry_point="train.py",
        source_dir=str(ROOT / "src"),          # includes features.py + requirements.txt
        framework_version="1.2-1",
        py_version="py3",
        role=role,
        instance_type=args.instance_type,
        instance_count=1,
        hyperparameters={"n-jobs": 2},
        base_job_name="readmission-xgb",
        output_path=f"s3://{bucket}/readmission/output",
        sagemaker_session=sess,
    )
    est.fit({"train": data_uri}, wait=True, logs="Training")
    print("model artifact:", est.model_data)

    predictor = est.deploy(
        serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=args.memory_mb, max_concurrency=2),
        entry_point="inference.py",
        source_dir=str(ROOT / "src"),
        endpoint_name=ENDPOINT,
        serializer=JSONSerializer(),
        deserializer=JSONDeserializer(),
    )

    sample = pd.read_csv(args.data, nrows=500).sample(3, random_state=7)
    sample = sample.drop(columns=["readmitted"]).astype(object).where(sample.notna(), None)
    resp = predictor.predict({"instances": sample.to_dict(orient="records")})
    print("test prediction:", json.dumps(resp, indent=2))
    Path(ROOT / "reports" / "aws_deployment.json").write_text(json.dumps({
        "region": sess.boto_region_name, "endpoint": ENDPOINT, "training_job": est.latest_training_job.name,
        "model_data": est.model_data, "sample_response": resp}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
