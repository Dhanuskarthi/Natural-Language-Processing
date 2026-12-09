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
    """Generates an intuitive, number-backed explanation for a recommended model."""
    m_lat = model["latency_ms"]["bs1"]["p95"]
    m_p50 = model["latency_ms"]["bs1"]["p50"]
    m_thr = model["throughput"]["bs1"]
    m_size = model["size_mb"]
    m_acc = model["accuracy"] * 100
    is_pareto = model.get("is_pareto", False)

    if teacher is None or model["name"] == teacher["name"]:
        return (
            f"Rank #{rank}: PyTorch 32-bit (FP32) Teacher offering peak accuracy "
            f"({m_acc:.2f}%) with {m_p50:.1f}ms p50 / {m_lat:.1f}ms p95 latency and {m_size:.1f}MB size."
        )

    t_lat = teacher["latency_ms"]["bs1"]["p95"]
    t_p50 = teacher["latency_ms"]["bs1"]["p50"]
    t_thr = teacher["throughput"]["bs1"]
    t_size = teacher["size_mb"]
    t_acc = teacher["accuracy"] * 100

    speedup_pt = t_p50 / max(m_p50, 0.01)
    size_saving = (1.0 - (m_size / max(t_size, 0.01))) * 100
    acc_diff = m_acc - t_acc

    acc_str = f"+{acc_diff:.2f}% higher" if acc_diff >= 0 else f"{abs(acc_diff):.2f}% lower"
    pareto_badge = "Pareto-optimal" if is_pareto else "Viable option"

    onnx_note = ""
    if onnx_teacher and model["name"] != onnx_teacher["name"]:
        o_p50 = onnx_teacher["latency_ms"]["bs1"]["p50"]
        speedup_onnx = o_p50 / max(m_p50, 0.01)
        onnx_note = f" ({speedup_onnx:.2f}x faster than ONNX 32-bit Teacher)"

    reason = (
        f"Rank #{rank} ({pareto_badge}): {speedup_pt:.2f}x faster median latency than PyTorch 32-bit Teacher"
        f"{onnx_note} ({m_p50:.1f}ms p50 / {m_lat:.1f}ms p95, {m_thr:.1f} smp/s), "
        f"{size_saving:.1f}% smaller ({m_size:.1f}MB vs {t_size:.1f}MB), "
        f"and {acc_str} accuracy ({m_acc:.2f}% vs {t_acc:.2f}%)."
    )

    return reason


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
