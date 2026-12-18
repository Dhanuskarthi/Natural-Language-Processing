"""Human-readable explanation generation for model recommendations in CompressRoute.

Produces concrete, data-driven rationales comparing selected models against
the PyTorch Teacher baseline using exact registry metrics.
"""

from typing import Dict, Any, List, Optional
import math


def find_teacher_baseline(all_models: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Finds the PyTorch FP32 Teacher model in registry."""
    for m in all_models:
        if m["name"] == "teacher_bert_pytorch_fp32":
            return m
    return all_models[0] if all_models else None


def find_onnx_teacher_baseline(all_models: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Finds the ONNX 32-bit (FP32) Teacher model in registry."""
    for m in all_models:
        if m["name"] == "teacher_bert_onnx_fp32":
            return m
    return None


def generate_recommendation_reason(
    model: Dict[str, Any],
    teacher: Optional[Dict[str, Any]],
    rank: int = 1,
    onnx_teacher: Optional[Dict[str, Any]] = None
) -> str:
    """Generates a short, plain-words explanation using exact registry numbers."""
    m_p50 = model["latency_ms"]["bs1"]["p50"]
    m_size = model["size_mb"]
    m_acc = model["accuracy"] * 100.0

    # Prefer ONNX 32-bit BERT as the speed/size comparison baseline when available
    base = onnx_teacher if onnx_teacher is not None else teacher
    base_label = "ONNX 32-bit BERT" if onnx_teacher is not None else "PyTorch 32-bit BERT"

    if base is None or model["name"] == base["name"]:
        return (
            f"{m_acc:.1f}% accurate, {m_p50:.0f} ms per question, {m_size:.0f} MB. "
            f"This is the full {base_label} baseline."
        )

    b_p50 = base["latency_ms"]["bs1"]["p50"]
    b_size = base["size_mb"]
    b_acc = base["accuracy"] * 100.0

    speedup = b_p50 / max(m_p50, 0.01)
    size_saving = (1.0 - (m_size / max(b_size, 0.01))) * 100.0
    acc_diff = m_acc - b_acc

    if abs(acc_diff) < 0.05:
        acc_phrase = "matches its accuracy"
    elif acc_diff > 0:
        acc_phrase = f"gains {acc_diff:.1f} points of accuracy"
    else:
        acc_phrase = f"loses {abs(acc_diff):.1f} points of accuracy"

    if size_saving >= 1.0:
        size_phrase = f"{size_saving:.0f}% smaller than {base_label}"
    else:
        size_phrase = f"about the same size as {base_label}"

    return (
        f"{m_acc:.1f}% accurate, {m_p50:.0f} ms per question, {m_size:.0f} MB. "
        f"It is {size_phrase} and about {speedup:.1f}x faster, and {acc_phrase}."
    )


def generate_no_fit_explanation(
    constraints: Dict[str, Any],
    rejections: List[Dict[str, str]],
    all_models: List[Dict[str, Any]]
) -> str:
    """Generates clear, actionable explanation when no model fits the constraints."""
    lines = ["No model fits the specified constraints:"]

    if constraints.get("max_latency_ms") is not None:
        lines.append(f"  * Requested Latency Limit: <= {constraints['max_latency_ms']} ms")
    if constraints.get("max_memory_mb") is not None:
        lines.append(f"  * Requested Memory Limit: <= {constraints['max_memory_mb']} MB")
    if constraints.get("hardware") is not None:
        lines.append(f"  * Target Hardware: {constraints['hardware']}")

    # Identify fastest and smallest models available in registry
    if all_models:
        fastest = min(all_models, key=lambda x: x["latency_ms"]["bs1"]["p95"])
        smallest = min(all_models, key=lambda x: x["size_mb"])

        f_lat = fastest["latency_ms"]["bs1"]["p95"]
        s_size = smallest["size_mb"]

        lines.append(f"\nRegistry limits on current machine:")
        lines.append(f"  * Fastest model available: {fastest['display_name']} ({f_lat:.2f} ms p95)")
        lines.append(f"  * Smallest model available: {smallest['display_name']} ({s_size:.1f} MB)")

        recommendation = []
        if constraints.get("max_latency_ms") and constraints["max_latency_ms"] < f_lat:
            recommendation.append(f"increase latency SLA to at least {math.ceil(f_lat)} ms")
        if constraints.get("max_memory_mb") and constraints["max_memory_mb"] < s_size:
            recommendation.append(f"increase memory allowance to at least {math.ceil(s_size)} MB")

        if recommendation:
            lines.append(f"\nRecommendation: To find viable models, please {' and '.join(recommendation)}.")

    return "\n".join(lines)
