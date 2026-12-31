# Technical decision note: Agency Request Desk

**Purpose.** Coordinators at a digital marketing agency route client requests by hand. A trained model chooses the team, and a foundation model writes the handover note and a draft reply. Nothing is sent to a client automatically.

## Architecture

| Decision | Reason |
|---|---|
| Our own classifier routes; the foundation model only writes | Routing can be measured, gated and rolled back, and it does not follow instructions hidden in a message |
| TF-IDF with logistic regression | Trains in seconds on a CPU, passes every criterion and suits a set of 480 sentences |
| Training runs as a processing job | New accounts may not start CPU training jobs. The container and model are the same |
| SageMaker serverless endpoint | Costs nothing while idle. The price is a slow first call, which the desk allows for |
| Two workflows with two AWS roles | Building cannot deploy, deploying cannot train, and neither can approve a model |
| IAM-signed API in front of Lambda | Only known callers get in, and they never touch the model endpoint directly |

## Registration and release criteria

A model is registered only if it meets all five criteria on unseen sentences: 200 test requests, average F1 of 0.80, paid ads recall of 0.85, recall of 0.65 for the weakest team, and accuracy 0.40 above the baseline. Paid ads has the strictest limit because a missed request keeps spending the client's money. The limits are written into the pipeline definition, so nobody can relax them for one run. A person then approves or rejects the version and records why. Deployment accepts approved versions only, with the serving image fixed by digest.

## Foundation model safety

1. **Personal details** are masked twice: by our own patterns, then by a Bedrock guardrail that also catches names and addresses. If the guardrail is unavailable, the foundation model is not called.
2. **Attacks and abuse** in a message are blocked by the guardrail and go to a person.
3. **Validation** accepts only the exact JSON fields, team and lengths, and rejects links, personal details and promises of money, results or deadlines. The model gets one chance to correct its answer.
4. **The finished note** passes the guardrail again. A note that fails any check is withheld and never stored.

## When something fails

| Failure | What happens |
|---|---|
| Foundation model down, slow or unsafe | The team still gets the request, without a note |
| Routing model down or less than 55% sure | A person chooses the team |
| Queue cannot be written | The caller sees an error and tries again, never a false success |

## Rollback

**Automatic.** After each release the workflow asks the live endpoint ten known questions. It must report the new version and get at least nine right. Otherwise the previous version is deployed again and checked the same way.

**By hand.** Run *Deploy model* with the number of an earlier approved version. The same questions check it, and `scripts/call_endpoint.py` shows the live registry version and the version the model itself reports. Both must be the earlier one. Tested on 31 December 2026: version 2 went back to version 1 in three minutes, and every request sent meanwhile was answered.
