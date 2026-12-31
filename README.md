# Agency Request Desk

Clients of a digital marketing agency send requests by email and chat all day. A coordinator reads each one, chooses the team that should handle it and writes a handover. This project does the first pass:

- **A routing model**, trained for this project, chooses one of five teams: billing, content and SEO, design, paid ads or web support.
- **A foundation model**, Amazon Nova Lite on Amazon Bedrock, writes a short handover note and a draft reply.
- **A person takes over** whenever a model is unsure, unavailable or writes something unsafe.

Every client message is synthetic and every personal detail in it is made up.

![A model is trained, evaluated, gated, registered, approved and then deployed by a separate workflow. A request is masked, checked, routed, given a note, validated and checked again.](docs/architecture.png)

- [Technical decision note](docs/decisions.md) (one page, also as [PDF](docs/decisions.pdf))
- [Evidence from the running system](docs/evidence/README.md)

## Where things are

| Folder | Contents |
|---|---|
| `ml/` | Training, evaluation and serving code, and the Dockerfile for both images |
| `data/` | Synthetic requests, the sentences they are built from, and made-up personal details for tests |
| `config/` | [Release criteria](config/release_criteria.json), with the reason for each one |
| `pipeline/` | The SageMaker pipeline as code, and the same release gate as a local command |
| `app/` | The request desk: masking, guardrail checks, foundation model call, validation, failure handling |
| `infra/` | CloudFormation: shared foundation, live model, request desk, optional Studio view |
| `scripts/` | Setup, build, approve, deploy, call and clean up |
| `.github/workflows/` | `ci.yml` checks every change, `model-build.yml` registers a model, `model-deploy.yml` releases one |
| `demo/` | A small web page for trying the desk from your own computer |
| `tests/` | Tests for all of the above. None of them needs AWS |

## Try it without AWS

Needs Python 3.13. The last command also needs Docker.

```bash
python -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash. On macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

pytest

# A well-trained model passes the release gate
python ml/train.py --release good --model-dir build/good
python ml/evaluate.py --model build/good/model.tar.gz --report build/good/evaluation.json
python pipeline/gate.py build/good/evaluation.json

# A model that saw only 8 sentences per team is rejected (exit code 1)
python ml/train.py --release weak --max-sentences 8 --model-dir build/weak
python ml/evaluate.py --model build/weak/model.tar.gz --report build/weak/evaluation.json
python pipeline/gate.py build/weak/evaluation.json

# Run both containers the way SageMaker does
python scripts/check_containers.py
```

`pipeline/gate.py` reads its rules from the real pipeline definition, so a local pass or fail means the same as in SageMaker.

## Run it on AWS

You also need Docker, the [GitHub CLI](https://cli.github.com), the AWS CLI and an AWS account. Use a Region that offers `amazon.nova-lite-v1:0`, such as `us-east-1`. The code calls Bedrock in that Region only, because free-plan accounts cannot use cross-Region inference. A new account needs no limit increase: AWS does not let new accounts start training jobs on a CPU, so the training step runs as a processing job.

**1. Connect AWS and GitHub, once.** This creates the storage, registry and roles. GitHub signs in with short-lived tokens, so no AWS key is stored anywhere.

```bash
aws login --profile request-desk
export AWS_PROFILE=request-desk
python scripts/setup_foundation.py --repo OWNER/agency-request-desk
```

**2. Build a model.** A change to the model, data, criteria or pipeline on `main` also starts this.

```bash
gh workflow run model-build.yml -f release=v1
```

**3. Approve it.** Only a person can do this. Neither workflow has the permission.

```bash
python scripts/approve_model.py                                        # list the versions
python scripts/approve_model.py 1 --reason "Meets every criterion"
```

**4. Deploy it.** The workflow refuses any version that is not approved, then checks the live endpoint.

```bash
gh workflow run model-deploy.yml -f version=1
python scripts/call_endpoint.py                                        # signed call works, unsigned call gets 403
```

**5. Start the request desk.**

```bash
python scripts/deploy_app.py
python scripts/call_desk.py "My name is Nimal Perera, call me on 077 123 4567. Our checkout is broken."
python demo/server.py                                                  # then open http://127.0.0.1:8090
```

**See the runs in SageMaker Studio** (optional): `python scripts/open_studio.py` prints a link to a view-only workspace with the pipeline graph and the model registry.

**Roll back** by deploying an earlier approved version: `gh workflow run model-deploy.yml -f version=1`. The current version keeps answering until the earlier one is ready ([test](docs/evidence/rollback.txt)).

**Clean up** with `python scripts/cleanup.py --delete`. Nothing here runs by the hour, so the cost is a few cents for each pipeline run and a fraction of a cent for each request.

## Settings

| What | Where |
|---|---|
| Release criteria, and the confidence below which a person decides | `config/release_criteria.json` |
| Foundation model, guardrail rules, request limits | `infra/app.yaml` |
| Memory and concurrency of the live model | `infra/serving.yaml` |
| Name used for every AWS resource | `PROJECT` environment variable, default `agency-request-desk` |
| Safety drills for demonstrations, off by default | `python scripts/deploy_app.py --drills on` |

## How good the routing model is

Scores come from 480 requests built from 120 sentences that the model never saw in training. The criteria were fixed before the first model was scored.

| Criterion | Needs | Full model | Weak model |
|---|---|---|---|
| Average F1 over the teams | 0.80 | **0.887** | 0.560 |
| Paid ads requests found | 0.85 | **0.875** | 0.656 |
| Requests found for the weakest team | 0.65 | **0.823** | 0.448 |
| Accuracy above always guessing one team | 0.40 | **0.688** | 0.360 |
| Test requests | 200 | 480 | 480 |

The model must be at least 55% sure before it routes a request. At that level it routes 79% of the test requests and is right for 92% of them. A person handles the rest. `python ml/review_threshold.py` shows the trade-off behind the 55%.

**Limits.** The sentences are synthetic and in English only, so real client messages will be harder. The four variants of each sentence are similar, which makes the test closer to 120 independent examples than to 480. The model has no "none of these" answer, so about 3 in 10 vague messages still get routed. Before real use it would need real, consented messages and a new evaluation.

## Reused work and new work

**From the module workshop** by Ravindu Fernando ([SageMaker repository](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop) and [Bedrock repository](https://github.com/rav94/ai-signal-insight-action-workshop), MIT, [licence](docs/workshop-license.txt)): the overall approach. That means the order of the pipeline steps, custom training and serving containers, registering a model as pending approval, separate build and deploy workflows with OIDC sign-in, and checking text with `ApplyGuardrail` around a Converse call. `pipeline/definition.py` and `infra/foundation.yaml` follow the structure of the workshop's files, and lines that name AWS properties and permissions are often the same. `infra/studio.yaml` is adapted from the workshop's file of the same name.

**New for this assignment:** the use case, the dataset and its generator, the text model and its evaluation on unseen sentences, the release criteria, the local gate that reads the real pipeline definition, the containers' code, the serverless endpoint, the check of the live model with automatic return to the previous version, the request desk with its two privacy layers, note validation, three outcomes and safety drills, the demo page and the tests.

**Libraries:** scikit-learn, NumPy, SciPy, joblib, boto3, pytest, Ruff and cfn-lint, with exact versions in `requirements.txt` and `ml/requirements.txt`.
