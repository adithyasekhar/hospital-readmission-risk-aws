"""Train on SageMaker and deploy a pay-per-request serverless endpoint.

    python aws/setup_role.py          # once: creates the SageMaker execution role
    python aws/deploy.py              # upload data -> SageMaker job trains model -> serverless endpoint -> test call
    python aws/teardown.py            # delete the endpoint when you are done

Training runs as a SageMaker *Processing* job on ml.t3.medium by default, because brand-new AWS
accounts start with a quota of 0 for every *training-job* instance type, while ml.t3.medium
processing has a default quota of 4. If your account has training quota, pass --training-job
to use a classic SageMaker Training job (ml.m5.large) instead. Both run the same src/train.py
inside the same scikit-learn container, so the model is built with the exact library versions
the endpoint serves it with.

Cost: a few minutes of ml.t3.medium (~$0.01) plus serverless inference billed per request
(no idle cost). S3 storage for a 20 MB file is cents.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import boto3
import pandas as pd
import sagemaker
from sagemaker.deserializers import JSONDeserializer
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.serializers import JSONSerializer
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn import SKLearn, SKLearnModel

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "readmission-risk-serverless"
ROLE_NAME = "SageMakerReadmissionRole"
FRAMEWORK = "1.2-1"


def train_with_processing(sess, role, bucket, data_uri, instance_type) -> str:
    """Run src/train.py in a SageMaker Processing job; return the S3 URI of model.tar.gz."""
    proc = FrameworkProcessor(
        estimator_cls=SKLearn, framework_version=FRAMEWORK, py_version="py3", role=role,
        instance_type=instance_type, instance_count=1, base_job_name="readmission-train",
        sagemaker_session=sess,
    )
    out = f"s3://{bucket}/readmission/processing"
    proc.run(
        code="train.py", source_dir=str(ROOT / "src"),  # requirements.txt there is pip-installed first
        inputs=[ProcessingInput(source=data_uri, destination="/opt/ml/processing/input")],
        outputs=[ProcessingOutput(source="/opt/ml/processing/model", destination=f"{out}/model"),
                 ProcessingOutput(source="/opt/ml/processing/reports", destination=f"{out}/reports")],
        arguments=["--data-dir", "/opt/ml/processing/input", "--model-dir", "/opt/ml/processing/model",
                   "--output-dir", "/opt/ml/processing/reports", "--n-jobs", "2"],
        wait=True, logs=False,
    )
    job = proc.latest_job.describe()
    print("processing job:", job["ProcessingJobName"], job["ProcessingJobStatus"])

    # Package model.joblib as model.tar.gz, the format SageMaker hosting expects.
    s3 = boto3.client("s3")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "model.joblib"
        s3.download_file(bucket, "readmission/processing/model/model.joblib", str(local))
        metrics = Path(tmp) / "metrics.json"
        s3.download_file(bucket, "readmission/processing/reports/metrics.json", str(metrics))
        (ROOT / "reports" / "sagemaker_metrics.json").write_text(metrics.read_text())
        tar = Path(tmp) / "model.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            t.add(local, arcname="model.joblib")
        s3.upload_file(str(tar), bucket, "readmission/model/model.tar.gz")
    return f"s3://{bucket}/readmission/model/model.tar.gz", job["ProcessingJobName"]


def train_with_training_job(sess, role, bucket, data_uri, instance_type):
    est = SKLearn(entry_point="train.py", source_dir=str(ROOT / "src"), framework_version=FRAMEWORK,
                  py_version="py3", role=role, instance_type=instance_type, instance_count=1,
                  hyperparameters={"n-jobs": 2}, base_job_name="readmission-xgb",
                  output_path=f"s3://{bucket}/readmission/output", sagemaker_session=sess)
    est.fit({"train": data_uri}, wait=True, logs="Training")
    return est.model_data, est.latest_training_job.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parents[1] / "data" / "uci" / "diabetic_data.csv"))
    ap.add_argument("--training-job", action="store_true", help="use a Training job (needs training quota)")
    ap.add_argument("--instance-type", default=None)
    ap.add_argument("--memory-mb", type=int, default=3072)
    args = ap.parse_args()

    sess = sagemaker.Session()
    role = boto3.client("iam").get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    bucket = sess.default_bucket()
    print(f"region={sess.boto_region_name} bucket={bucket}")
    data_uri = sess.upload_data(args.data, bucket=bucket, key_prefix="readmission/data")
    print("data:", data_uri)

    if args.training_job:
        model_data, job_name = train_with_training_job(sess, role, bucket, data_uri, args.instance_type or "ml.m5.large")
    else:
        model_data, job_name = train_with_processing(sess, role, bucket, data_uri, args.instance_type or "ml.t3.medium")
    print("model artifact:", model_data)

    model = SKLearnModel(model_data=model_data, role=role, entry_point="inference.py",
                         source_dir=str(ROOT / "src"), framework_version=FRAMEWORK, py_version="py3",
                         sagemaker_session=sess)
    predictor = model.deploy(
        serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=args.memory_mb, max_concurrency=2),
        endpoint_name=ENDPOINT, serializer=JSONSerializer(), deserializer=JSONDeserializer(),
    )

    sample = pd.read_csv(args.data, nrows=500).sample(3, random_state=7)
    sample = sample.drop(columns=["readmitted"]).astype(object).where(sample.notna(), None)
    resp = predictor.predict({"instances": sample.to_dict(orient="records")})
    print("test prediction:", json.dumps(resp, indent=2))
    (ROOT / "reports" / "aws_deployment.json").write_text(json.dumps({
        "region": sess.boto_region_name, "endpoint": ENDPOINT, "job": job_name,
        "model_data": model_data.replace(bucket, "<bucket>"), "sample_response": resp}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
