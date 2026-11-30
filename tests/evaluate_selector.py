"""Selector Evaluation Harness for CompressRoute.

Evaluates recommendation consistency and accuracy over 40 diverse test scenarios
(queries, resource limits, and expected optimal models), reporting Top-1 and Top-3 agreement.

INDEPENDENT EXPECTED-BEST DECISION RULES (written independently of the scorer weights):
To avoid circular evaluation (where the scorer merely agrees with its own weights),
the expected best model for each scenario is determined by fixed, domain-driven rules:
  1. Hard SLA Feasibility: Any model whose measured p95 latency (at BS=1) exceeds
     max_latency_ms or whose disk size exceeds max_memory_mb is disqualified.
     If zero models qualify, the expected outcome is "no_fit".
  2. Fastest / Low-Latency Scenarios: Among feasible models, pick the model with the
     strictly lowest p95 latency (baseline_distilbert_onnx_int8 at 21.18ms, with
     student_distilled_onnx_int8 at 21.57ms a close second).
  3. Edge / Memory-Constrained Scenarios: Among feasible models, pick the model with
     the smallest disk footprint in MB (student_distilled_onnx_int8 at 118.77MB).
  4. Balanced Scenarios: Among feasible models, pick the Pareto-optimal model with
     >91% accuracy and ~21ms p95 latency (baseline_distilbert_onnx_int8 at 91.33% acc,
     21.18ms p95, 132.36MB).
  5. Max-Accuracy Scenarios: Among feasible models, pick the model with the strictly
     highest Banking77 test accuracy (teacher_bert_onnx_fp32 at 93.15% acc, with
     teacher_bert_onnx_int8 at 92.70% as a fast quantized alternative in Top-3).
"""

from typing import List, Dict, Any
import json
import os
import pandas as pd
from selector.route import select


EVALUATION_SCENARIOS = [
    # 1-5: Impossible tight CPU SLAs (< 15ms p95) -> Expected: no_fit (validates strict SLA rejection)
    {
        "query": "classify banking queries, CPU only, under 10 ms",
        "preset": "fastest",
        "expected_top1": "no_fit",
        "expected_in_top3": ["no_fit"]
    },
    {
        "query": "real-time banking chatbot under 15ms latency on cpu",
        "preset": "fastest",
        "expected_top1": "no_fit",
        "expected_in_top3": ["no_fit"]
    },
    {
        "query": "financial customer intent classifier with latency < 12ms",
        "preset": "fastest",
        "expected_top1": "no_fit",
        "expected_in_top3": ["no_fit"]
    },
    {
        "query": "interactive teller assistant sub-18ms on standard cpu",
        "preset": "fastest",
        "expected_top1": "no_fit",
        "expected_in_top3": ["no_fit"]
    },
    {
        "query": "mobile banking backend query filter under 5 milliseconds",
        "preset": "fastest",
        "expected_top1": "no_fit",
        "expected_in_top3": ["no_fit"]
    },

    # 6-15: Achievable Low-Latency CPU SLAs (< 25ms - 30ms p95) -> Expected: baseline_distilbert_onnx_int8 (lowest p95 = 21.18ms)
    {
        "query": "classify banking queries, CPU only, under 25 ms",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "fastest bank query classification under 30 milliseconds",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "intent detection for voice banking under 25ms",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "high throughput query classification under 28ms latency",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },
    {
        "query": "cpu banking intent router with SLA < 24 ms",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "fast financial intent classifier on cpu below 25ms",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },
    {
        "query": "low latency banking assistant under 30ms on cpu",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },
    {
        "query": "fast customer support intent detection under 26ms",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },
    {
        "query": "rapid banking triage classifier under 25 milliseconds",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },
    {
        "query": "speed-optimized bank chatbot under 32ms latency",
        "preset": "fastest",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8"]
    },

    # 16-25: Edge / Mobile Constrained Memory (< 120MB - 140MB) -> Expected: smallest model (student_distilled_onnx_int8, 118.77MB)
    {
        "query": "mobile edge banking assistant with < 120mb memory",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "deploy on mobile phone client with memory under 125 MB",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "embedded device banking intent recognition max 135mb",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "raspberry pi banking kiosk with size < 130 megabytes",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "on-device customer support model under 120 mb",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "offline mobile banking app with memory < 140mb",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "iot edge device banking query router max 125mb memory",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "smart atm interface with memory under 140 megabytes",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "edge phone banking assistant with max 130mb footprint",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },
    {
        "query": "embedded pos terminal intent parser size below 120mb",
        "preset": "edge",
        "expected_top1": "student_distilled_onnx_int8",
        "expected_in_top3": ["student_distilled_onnx_int8"]
    },

    # 26-33: Balanced Presets with Moderate SLA (< 35ms - 50ms) -> Expected: baseline_distilbert_onnx_int8 (91.33% acc, 21.18ms p95, 132.36MB)
    {
        "query": "balanced banking intent classifier under 40ms latency",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "customer service ticket routing with latency < 35ms",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "banking intent detection with moderate SLA under 50ms on cpu",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "classify financial transactions with latency < 45 milliseconds",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "cloud microservice for banking queries with SLA under 40ms",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "general customer intent routing on server cpu under 38ms",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "balanced accuracy and speed for banking queries under 45ms",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },
    {
        "query": "production banking bot with latency below 42ms on cpu",
        "preset": "balanced",
        "expected_top1": "baseline_distilbert_onnx_int8",
        "expected_in_top3": ["baseline_distilbert_onnx_int8", "student_distilled_onnx_int8", "student_distilled_onnx_fp32"]
    },

    # 34-40: Max Accuracy queries on Server CPU -> Independent rule expects highest accuracy (teacher_bert_onnx_fp32 at 93.15% / teacher_bert_onnx_int8 at 92.70%)
    {
        "query": "bank chatbot on server CPU with max accuracy",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "accurate banking intent classification on server cpu",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "highest quality customer intent recognition on cpu server",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "maximum precision banking query classification no strict latency",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "accurate dispute query categorization on cpu server",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "best accuracy banking support bot on enterprise cpu",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    },
    {
        "query": "enterprise banking query classification with best accuracy",
        "preset": "max_accuracy",
        "expected_top1": "teacher_bert_onnx_fp32",
        "expected_in_top3": ["teacher_bert_onnx_fp32", "teacher_bert_onnx_int8", "baseline_distilbert_onnx_int8"]
    }
]


def run_selector_evaluation() -> Dict[str, Any]:
    """Runs all 40 scenarios through the selector and computes Top-1 and Top-3 agreement."""
    results = []
    top1_correct = 0
    top3_correct = 0

    print("=" * 80)
    print(f"RUNNING SELECTOR EVALUATION SUITE ({len(EVALUATION_SCENARIOS)} Test Scenarios)")
    print("=" * 80)

    for idx, sc in enumerate(EVALUATION_SCENARIOS, start=1):
        query = sc["query"]
        preset = sc["preset"]
        exp_top1 = sc["expected_top1"]
        exp_top3 = sc["expected_in_top3"]

        res = select(query, preset=preset)
        if res["status"] != "success":
            actual_top1 = "no_fit"
            actual_top3 = ["no_fit"]
            hit_top1 = (actual_top1 == exp_top1)
            hit_top3 = any(name in exp_top3 for name in actual_top3)
        else:
            top_names = [m["name"] for m in res["top_models"]]
            actual_top1 = top_names[0]
            actual_top3 = top_names

            # Top-1 matches expected
            hit_top1 = (actual_top1 == exp_top1)
            # Any model in top_3 matches the expected set
            hit_top3 = any(name in exp_top3 for name in actual_top3)

        if hit_top1:
            top1_correct += 1
        if hit_top3:
            top3_correct += 1

        results.append({
            "id": idx,
            "query": query,
            "preset": preset,
            "expected_top1": exp_top1,
            "actual_top1": actual_top1,
            "top1_match": hit_top1,
            "top3_match": hit_top3,
            "actual_top3": ", ".join(actual_top3)
        })

    top1_acc = top1_correct / len(EVALUATION_SCENARIOS)
    top3_acc = top3_correct / len(EVALUATION_SCENARIOS)

    summary = {
        "total_scenarios": len(EVALUATION_SCENARIOS),
        "top1_correct": top1_correct,
        "top1_agreement": round(top1_acc, 4),
        "top3_correct": top3_correct,
        "top3_agreement": round(top3_acc, 4)
    }

    # Save to benchmark/results
    results_dir = "benchmark/results"
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, "selector_evaluation.json")
    csv_path = os.path.join(results_dir, "selector_evaluation.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "scenarios": results}, f, indent=2)

    pd.DataFrame(results).to_csv(csv_path, index=False)

    print(f"Top-1 Agreement: {top1_acc * 100:.1f}% ({top1_correct}/{len(EVALUATION_SCENARIOS)})")
    print(f"Top-3 Agreement: {top3_acc * 100:.1f}% ({top3_correct}/{len(EVALUATION_SCENARIOS)})")
    print(f"Saved evaluation report to {json_path} and {csv_path}")
    print("=" * 80)

    return summary


if __name__ == "__main__":
    run_selector_evaluation()
