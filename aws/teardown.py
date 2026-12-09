"""Delete the serverless endpoint, its config and model so nothing keeps billing."""
import boto3

ENDPOINT = "readmission-risk-serverless"
sm = boto3.client("sagemaker")
try:
    cfg = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointConfigName"]
    models = [v["ModelName"] for v in sm.describe_endpoint_config(EndpointConfigName=cfg)["ProductionVariants"]]
    sm.delete_endpoint(EndpointName=ENDPOINT)
    sm.delete_endpoint_config(EndpointConfigName=cfg)
    for m in models:
        sm.delete_model(ModelName=m)
    print(f"deleted endpoint {ENDPOINT}, config {cfg}, models {models}")
except sm.exceptions.ClientError as e:
    print("nothing to delete:", e)
