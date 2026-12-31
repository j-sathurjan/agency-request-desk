"""Run the pipeline's own release gate on a laptop, without AWS.

This reads the condition step from the real pipeline definition instead of repeating the
rules, so a local pass or fail means the same thing it would mean in SageMaker.

    python pipeline/gate.py build/weak/evaluation.json     # exit code 1 when the model is rejected
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import definition  # noqa: E402


def _lookup(report, path):
    for key in path.split("."):
        report = report.get(key) if isinstance(report, dict) else None
    return report


def decide(report, pipeline=None):
    """Return (steps that would run next, one result per criterion). Missing or odd values fail."""
    pipeline = pipeline or definition.build("bucket", "data", "train-image", "serve-image", "role", "group")
    gate = next(step for step in pipeline["Steps"] if step["Type"] == "Condition")["Arguments"]
    results = []
    for condition in gate["Conditions"]:
        if condition["Type"] != "GreaterThanOrEqualTo":
            raise ValueError(f"Unknown condition type {condition['Type']}")
        path = condition["LeftValue"]["Std:JsonGet"]["Path"]
        value, minimum = _lookup(report, path), condition["RightValue"]
        usable = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        results.append({"metric": path.split(".")[-2], "value": value, "minimum": minimum,
                        "passed": usable and value >= minimum})
    steps = gate["IfSteps"] if all(result["passed"] for result in results) else gate["ElseSteps"]
    return [step["Name"] for step in steps], results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", type=Path)
    report = json.loads(parser.parse_args().report.read_text(encoding="utf-8"))

    steps, results = decide(report)
    print(f"Release {report['release']['release']}, trained on {report['release']['training_sentences']} sentences\n")
    print(f"  {'criterion':<20}{'result':>9}{'needs':>9}")
    for r in results:
        value = f"{r['value']:.3f}" if isinstance(r["value"], float) else str(r["value"])
        print(f"  {r['metric']:<20}{value:>9}{r['minimum']:>9}   {'pass' if r['passed'] else 'FAIL'}")
    print(f"\nNext pipeline step: {', '.join(steps)}")
    return 0 if steps == ["RegisterModel"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
