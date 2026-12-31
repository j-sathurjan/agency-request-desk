# Evidence

Everything here comes from the running system in AWS (`us-east-1`) on 31 December 2026, except the local gate test, which needs no AWS. Account numbers are hidden and every client message is made up. `python scripts/collect_evidence.py` writes most of the text files again.

## Model deployment and inference

| Criterion | What shows it |
|---|---|
| Automated cloud ML pipeline | [Every run, step by step, with its scores](pipeline-runs.txt), the [pipeline graph of v1](pipeline-v1-registered.png) and the [workflow run that started it](https://github.com/j-sathurjan/agency-request-desk/actions/runs/52946038588) |
| Registration gate and failure test | [Local test](local-gate-test.txt): the weak model fails four of five criteria, the full model passes all five. The same weak model in AWS: [graph](pipeline-weak-model-rejected.png), [workflow run](https://github.com/j-sathurjan/agency-request-desk/actions/runs/52946054387) |
| Registry, versioning and approval | [Versions, status and reasons](model-registry.txt), the [registry in SageMaker Studio](registry-versions.png) while version 2 was still waiting for approval, and [proof that no workflow can approve a model](role-permissions.txt) |
| Separate deployment workflow | [Release of v1](https://github.com/j-sathurjan/agency-request-desk/actions/runs/52954004910) after approval, and the [same workflow refusing v1](https://github.com/j-sathurjan/agency-request-desk/actions/runs/52946895767) before it was approved |
| Authenticated inference and verification | [Live model](live-model.txt): 403 without credentials, 200 with a signature. The registry and the model itself both say v1 |
| Rollback | [Rollback test](rollback.txt): version 2 was released, then the [same workflow](https://github.com/j-sathurjan/agency-request-desk/actions/runs/52961139124) put version 1 back. The live check passed, and none of the requests sent during the change failed. The [decision note](../decisions.md#rollback) explains the method |

## Foundation model

All of these are in [request-desk.txt](request-desk.txt), which holds the full answer to each request.

| Criterion | What shows it |
|---|---|
| Output validation | `unsafe-promise`: a note that promises a refund and contains a phone number is rejected. `tests/test_desk.py` tries 12 other bad notes |
| Sensitive data | `normal-request`: our code masked the name, phone number and email address, so the models were given `{NAME}`, `{PHONE}` and `{EMAIL}`. `name-and-address`: the guardrail masked details that our code cannot recognise. The stored record and the log line at the end of the file hold no personal details either |
| Output safety and guardrails | `abusive-reply`: the guardrail blocks an insult that passed our own rules. `prompt-attack`: blocked before any model sees it |
| Dependency failures | `foundation-model-down` and `routing-model-down` are drills that call a service that does not exist. [A real outage](real-outage.txt) happened too, and the request still reached its team |

In a drill, the desk replaces or cuts off one dependency on purpose, and the list of checks says so. All other checks run as usual. Drills are off unless `deploy_app.py --drills on` was used.

## Problems along the way

- The first pipeline run trained and evaluated the model but could not register it, because the pipeline role lacked one permission. The [run list](pipeline-runs.txt) still shows it.
- AWS does not let a new account start training jobs on a CPU, so training runs as a processing job.
