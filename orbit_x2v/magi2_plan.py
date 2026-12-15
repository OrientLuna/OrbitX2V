"""Dependency-free MAGI-2 memory planning for CLI and runtime."""


def compute_magi2_tier1_slots_per_layer(
    *,
    vram_budget_gb: float,
    num_moe_layers: int = 36,
    experts_per_layer: int = 3072,
    num_heads: int = 12,
    backbone_gb: float = 9.942,
    activation_reserve_gb: float | None = None,
    ring_layers: int = 2,
    bytes_per_expert: int = 552972,
) -> tuple[int, dict[str, float]]:
    """Solve for per-layer Tier-1 GPU resident expert count respecting ring + activation budget."""
    if activation_reserve_gb is None:
        activation_reserve_gb = 9.0 if vram_budget_gb >= 32.0 else 7.0
    gib = float(1024**3)
    budget_bytes = vram_budget_gb * gib
    base_non_expert = (backbone_gb + activation_reserve_gb) * gib
    full_layer_bytes = experts_per_layer * bytes_per_expert
    baseline_0_tier1 = base_non_expert + min(ring_layers, num_moe_layers) * full_layer_bytes
    avail_for_tier1 = max(0.0, budget_bytes - baseline_0_tier1)
    effective_layers = max(1, num_moe_layers - ring_layers)
    k_raw = int(avail_for_tier1 // (effective_layers * bytes_per_expert))
    k_clamped = max(0, min(experts_per_layer, k_raw))
    k_per_layer = (k_clamped // num_heads) * num_heads
    if k_per_layer == experts_per_layer:
        cold_per_layer = 0
        ring_gb = 0.0
    else:
        cold_per_layer = experts_per_layer - k_per_layer
        ring_gb = (ring_layers * cold_per_layer * bytes_per_expert) / gib
    tier1_gb = (num_moe_layers * k_per_layer * bytes_per_expert) / gib
    tier2_gb = (num_moe_layers * cold_per_layer * bytes_per_expert) / gib
    summary = {
        "vram_budget_gb": round(vram_budget_gb, 2),
        "backbone_gb": round(backbone_gb, 3),
        "activation_reserve_gb": round(activation_reserve_gb, 2),
        "tier1_experts_per_layer": k_per_layer,
        "cold_experts_per_layer": cold_per_layer,
        "tier1_gb": round(tier1_gb, 3),
        "ring_gb": round(ring_gb, 3),
        "tier2_pinned_gb": round(tier2_gb, 3),
        "projected_peak_vram_gb": round(backbone_gb + tier1_gb + ring_gb + activation_reserve_gb, 2),
    }
    return k_per_layer, summary
