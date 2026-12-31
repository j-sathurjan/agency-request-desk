"""Second privacy layer and content safety: Amazon Bedrock Guardrails, called on its own.

The same call checks the client's message before the foundation model sees it and the
finished note before anyone else sees it. Anything unexpected counts as blocked.
"""

from dataclasses import dataclass, field


@dataclass
class Verdict:
    allowed: bool
    text: str = ""
    findings: list = field(default_factory=list)


def _findings(assessments):
    """Flatten the assessment into (what was found, what the guardrail did about it)."""
    for assessment in assessments:
        for policy, lists in assessment.items():
            if not policy.endswith("Policy"):
                continue
            for items in lists.values():
                for item in items if isinstance(items, list) else []:
                    if item.get("action") and item["action"] != "NONE":
                        yield item.get("type") or item.get("name") or policy, item["action"]


def check(client, guardrail_id, version, text, source):
    reply = client.apply_guardrail(
        guardrailIdentifier=guardrail_id, guardrailVersion=version,
        source=source, content=[{"text": {"text": text}}])
    if reply["action"] == "NONE":
        return Verdict(True, text)

    found = list(_findings(reply.get("assessments", [])))
    names = sorted({name for name, _ in found})
    outputs = reply.get("outputs") or []
    only_masked = bool(found) and all(action == "ANONYMIZED" for _, action in found)
    if only_masked and outputs and outputs[0].get("text"):
        return Verdict(True, outputs[0]["text"], names)
    return Verdict(False, "", names or ["UNKNOWN"])
