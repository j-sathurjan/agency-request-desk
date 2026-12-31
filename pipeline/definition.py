"""The SageMaker pipeline as code: train, evaluate, check the release criteria, then register or stop.

The thresholds come from config/release_criteria.json and are written into the definition.
They are not run-time parameters, so nobody can start a run with an easier gate.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/release_criteria.json").read_text(encoding="utf-8"))
METRICS = "multiclass_classification_metrics"


def _job(name, script, arguments, inputs, output, image, role, instance_type):
    """Run one script in the training image, as a processing job without network access.

    Training is a processing job too. New AWS accounts may not start training jobs on a CPU until
    AWS raises a limit, and this gives the same model from the same container.
    """
    output_name, output_uri = output
    return {
        "Name": name, "Type": "Processing",
        "Arguments": {
            "RoleArn": role,
            "AppSpecification": {"ImageUri": image, "ContainerEntrypoint": ["python", f"/opt/program/{script}"],
                                 "ContainerArguments": arguments},
            "ProcessingInputs": [{"InputName": key, "S3Input": {
                "S3Uri": uri, "LocalPath": f"/opt/ml/processing/{key}",
                "S3DataType": "S3Prefix", "S3InputMode": "File"}} for key, uri in inputs.items()],
            "ProcessingOutputConfig": {"Outputs": [{"OutputName": output_name, "S3Output": {
                "S3Uri": output_uri, "LocalPath": f"/opt/ml/processing/{output_name}", "S3UploadMode": "EndOfJob"}}]},
            "ProcessingResources": {"ClusterConfig": {
                "InstanceCount": 1, "InstanceType": instance_type, "VolumeSizeInGB": 5}},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
            "NetworkConfig": {"EnableNetworkIsolation": True},
        },
    }


def build(bucket, data_uri, training_image, serving_image, job_role, package_group,
          instance_type="ml.t3.medium", commit="local"):
    run_id = {"Get": "Execution.PipelineExecutionId"}
    release = {"Get": "Parameters.Release"}
    trained = {"Get": "Steps.TrainModel.ProcessingOutputConfig.Outputs['model'].S3Output.S3Uri"}

    def path(*parts):
        return {"Std:Join": {"On": "/", "Values": list(parts)}}

    train = _job(
        "TrainModel", "train.py",
        ["--data", "/opt/ml/processing/data/requests.csv", "--model-dir", "/opt/ml/processing/model",
         "--release", release, "--max-sentences", {"Get": "Parameters.MaxSentences"}],
        {"data": data_uri}, ("model", path(f"s3://{bucket}/models", run_id)),
        training_image, job_role, instance_type)
    evaluate = _job(
        "EvaluateModel", "evaluate.py",
        ["--model", "/opt/ml/processing/model/model.tar.gz", "--data", "/opt/ml/processing/data/requests.csv",
         "--report", "/opt/ml/processing/report/evaluation.json",
         "--review-below", str(CONFIG["manual_review_below_confidence"])],
        {"model": trained, "data": data_uri}, ("report", path(f"s3://{bucket}/evaluations", run_id)),
        training_image, job_role, instance_type)
    evaluate["PropertyFiles"] = [
        {"PropertyFileName": "Evaluation", "OutputName": "report", "FilePath": "evaluation.json"}]
    register = {
        "Name": "RegisterModel", "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": package_group,
            "ModelPackageDescription": {"Std:Join": {"On": " ", "Values": ["Request routing, release", release]}},
            "ModelApprovalStatus": "PendingManualApproval",
            "CustomerMetadataProperties": {"Release": release, "GitCommit": commit, "PipelineRun": run_id},
            "InferenceSpecification": {
                "Containers": [{"Image": serving_image, "ModelDataUrl": path(trained, "model.tar.gz")}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
            },
            "ModelMetrics": {"ModelQuality": {"Statistics": {
                "ContentType": "application/json",
                "S3Uri": path(f"s3://{bucket}/evaluations", run_id, "evaluation.json")}}},
        },
    }
    reject = {
        "Name": "RejectModel", "Type": "Fail",
        "Arguments": {"ErrorMessage": "The model did not meet config/release_criteria.json, so it was not registered."},
    }
    gate = {
        "Name": "CheckReleaseCriteria", "Type": "Condition",
        "Arguments": {
            "Conditions": [{
                "Type": "GreaterThanOrEqualTo",
                "LeftValue": {"Std:JsonGet": {
                    "PropertyFile": {"Get": "Steps.EvaluateModel.PropertyFiles.Evaluation"},
                    "Path": f"{METRICS}.{metric}.value"}},
                "RightValue": rule["minimum"],
            } for metric, rule in CONFIG["criteria"].items()],
            "IfSteps": [register],
            "ElseSteps": [reject],
        },
    }
    return {
        "Version": "2020-12-01",
        "Metadata": {},
        "Parameters": [
            {"Name": "Release", "Type": "String"},
            {"Name": "MaxSentences", "Type": "String", "DefaultValue": "0"},
        ],
        "Steps": [train, evaluate, gate],
    }
