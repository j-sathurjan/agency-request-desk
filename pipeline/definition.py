"""The SageMaker pipeline as code: train, evaluate, check the release criteria, then register or stop.

The thresholds come from config/release_criteria.json and are written into the definition.
They are not run-time parameters, so nobody can start a run with an easier gate.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/release_criteria.json").read_text(encoding="utf-8"))
METRICS = "multiclass_classification_metrics"


def _input(name, uri):
    return {"InputName": name, "S3Input": {
        "S3Uri": uri, "LocalPath": f"/opt/ml/processing/{name}",
        "S3DataType": "S3Prefix", "S3InputMode": "File"}}


def build(bucket, data_uri, training_image, serving_image, job_role, package_group,
          instance_type="ml.m5.large", commit="local"):
    model = {"Get": "Steps.TrainModel.ModelArtifacts.S3ModelArtifacts"}
    run_id = {"Get": "Execution.PipelineExecutionId"}
    report_folder = {"Std:Join": {"On": "/", "Values": [f"s3://{bucket}/evaluations", run_id]}}
    report_file = {"Std:Join": {"On": "/", "Values": [f"s3://{bucket}/evaluations", run_id, "evaluation.json"]}}
    release = {"Get": "Parameters.Release"}

    train = {
        "Name": "TrainModel", "Type": "Training",
        "Arguments": {
            "RoleArn": job_role,
            "AlgorithmSpecification": {"TrainingImage": training_image, "TrainingInputMode": "File"},
            "HyperParameters": {"release": release, "max_sentences": {"Get": "Parameters.MaxSentences"}},
            "InputDataConfig": [{"ChannelName": "train", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": data_uri, "S3DataDistributionType": "FullyReplicated"}}}],
            "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/models"},
            "ResourceConfig": {"InstanceType": instance_type, "InstanceCount": 1, "VolumeSizeInGB": 5},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
            "EnableNetworkIsolation": True,
        },
    }
    evaluate = {
        "Name": "EvaluateModel", "Type": "Processing",
        "PropertyFiles": [{"PropertyFileName": "Evaluation", "OutputName": "report", "FilePath": "evaluation.json"}],
        "Arguments": {
            "RoleArn": job_role,
            "AppSpecification": {
                "ImageUri": training_image,
                "ContainerEntrypoint": ["python", "/opt/program/evaluate.py"],
                "ContainerArguments": [
                    "--model", "/opt/ml/processing/model/model.tar.gz",
                    "--data", "/opt/ml/processing/data/requests.csv",
                    "--report", "/opt/ml/processing/report/evaluation.json",
                    "--review-below", str(CONFIG["manual_review_below_confidence"]),
                ],
            },
            "ProcessingInputs": [_input("model", model), _input("data", data_uri)],
            "ProcessingOutputConfig": {"Outputs": [{"OutputName": "report", "S3Output": {
                "S3Uri": report_folder, "LocalPath": "/opt/ml/processing/report", "S3UploadMode": "EndOfJob"}}]},
            "ProcessingResources": {"ClusterConfig": {
                "InstanceCount": 1, "InstanceType": instance_type, "VolumeSizeInGB": 5}},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
            "NetworkConfig": {"EnableNetworkIsolation": True},
        },
    }
    register = {
        "Name": "RegisterModel", "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": package_group,
            "ModelPackageDescription": {"Std:Join": {"On": " ", "Values": ["Request routing, release", release]}},
            "ModelApprovalStatus": "PendingManualApproval",
            "CustomerMetadataProperties": {"Release": release, "GitCommit": commit, "PipelineRun": run_id},
            "InferenceSpecification": {
                "Containers": [{"Image": serving_image, "ModelDataUrl": model}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
            },
            "ModelMetrics": {"ModelQuality": {"Statistics": {
                "ContentType": "application/json", "S3Uri": report_file}}},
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
