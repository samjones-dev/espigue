//! Fitness weight tables for the graph and synthesis stages.
//!
//! Source: `consensus/src/consensus/diffusion/fitness.py:326-351` [VERIFIED]
//!
//! Each table is a `&[(&str, f32)]` constant — dimension name paired with its
//! weight. The tables must sum to exactly 1.0 (±0.001); this is enforced by
//! the inline tests below AND at `TtdMachine` construction via
//! `fitness::check_weight_sum`.
//!
//! ## Critical constraint
//!
//! Do NOT reuse one table across all stages (Pitfall 1). Each stage has its own
//! dimension set and weight distribution. The graph stage uses groundedness as
//! the highest-weighted dimension (0.30); the synthesis stage uses faithfulness
//! (0.25). No judge scores the text of the review, so it has no table.

// ── Graph stage ───────────────────────────────────────────────────────────────

/// Graph stage fitness weight table (fitness.py:326-333).
///
/// Validity gate: groundedness ≥ 4 (is_valid_graph).
pub const GRAPH_WEIGHTS: &[(&str, f32)] = &[
    ("groundedness",         0.30),
    ("coverage",             0.25),
    ("atomicity",            0.15),
    ("non_redundancy",       0.10),
    ("relation_coherence",   0.10),
    ("dissent_preservation", 0.10),
];

// ── Synthesis stage ───────────────────────────────────────────────────────────

/// Synthesis stage fitness weight table (fitness.py:335-342).
///
/// Validity gate: faithfulness ≥ 4 (is_valid_synthesis).
pub const SYNTHESIS_WEIGHTS: &[(&str, f32)] = &[
    ("faithfulness",       0.25),
    ("completeness",       0.20),
    ("traceability",       0.15),
    ("neutrality",         0.15),
    ("dissent_visibility", 0.15),
    ("structural_clarity", 0.10),
];

// ── v2 weight tables (NEW) ────────────────────────────────────────────────────

/// v2 graph stage fitness weight table.
///
/// Faithfulness 0.30 (highest, mirrors v1's groundedness as the grounding anchor).
/// Five dims: faithfulness, coverage, tension_visibility, lineage_clarity, recency_balance.
/// Both v2 tables are distinct from each other and from the two v1 tables.
pub const V2_GRAPH_WEIGHTS: &[(&str, f32)] = &[
    ("faithfulness",       0.30),
    ("coverage",           0.25),
    ("tension_visibility", 0.15),
    ("lineage_clarity",    0.15),
    ("recency_balance",    0.15),
];

/// v2 synthesis stage fitness weight table.
///
/// Faithfulness 0.30 (highest — grounding matters most at the synthesis stage).
/// tension_visibility 0.20 (synthesis is where contradictions must be resolved or surfaced).
pub const V2_SYNTHESIS_WEIGHTS: &[(&str, f32)] = &[
    ("faithfulness",       0.30),
    ("coverage",           0.20),
    ("tension_visibility", 0.20),
    ("lineage_clarity",    0.15),
    ("recency_balance",    0.15),
];

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(weights: &[(&str, f32)]) -> f32 {
        weights.iter().map(|(_, w)| w).sum()
    }

    /// ENGINE-03: each weight table sums to 1.0 ± 0.001.
    #[test]
    fn graph_weights_sum_to_one() {
        let s = sum(GRAPH_WEIGHTS);
        assert!(
            (s - 1.0).abs() < 0.001,
            "GRAPH_WEIGHTS sum {s} ≠ 1.0 (±0.001)"
        );
    }

    #[test]
    fn synthesis_weights_sum_to_one() {
        let s = sum(SYNTHESIS_WEIGHTS);
        assert!(
            (s - 1.0).abs() < 0.001,
            "SYNTHESIS_WEIGHTS sum {s} ≠ 1.0 (±0.001)"
        );
    }

    /// Verify no two stages share the same weight table (Pitfall 1 guard).
    #[test]
    fn weight_tables_are_distinct() {
        // Compare by pointer — they're static constants so same-pointer means same table
        assert_ne!(
            GRAPH_WEIGHTS.as_ptr(),
            SYNTHESIS_WEIGHTS.as_ptr(),
            "GRAPH_WEIGHTS must be a distinct constant from SYNTHESIS_WEIGHTS"
        );
    }

    /// Verify each table has exactly 6 dimensions (matches the 6-judge fitness eval).
    #[test]
    fn each_table_has_six_dimensions() {
        assert_eq!(GRAPH_WEIGHTS.len(), 6, "graph table must have 6 dims");
        assert_eq!(SYNTHESIS_WEIGHTS.len(), 6, "synthesis table must have 6 dims");
    }

    /// Verify graph table top dim is groundedness and synthesis is faithfulness.
    #[test]
    fn top_weighted_dim_per_stage() {
        assert_eq!(GRAPH_WEIGHTS[0].0, "groundedness");
        assert_eq!(SYNTHESIS_WEIGHTS[0].0, "faithfulness");
    }

    // ── v2 weight table tests ─────────────────────────────────────────────────

    #[test]
    fn v2_graph_weights_sum_to_one() {
        let s = sum(V2_GRAPH_WEIGHTS);
        assert!((s - 1.0).abs() < 0.001, "V2_GRAPH_WEIGHTS sum {s} ≠ 1.0 (±0.001)");
    }

    #[test]
    fn v2_synthesis_weights_sum_to_one() {
        let s = sum(V2_SYNTHESIS_WEIGHTS);
        assert!((s - 1.0).abs() < 0.001, "V2_SYNTHESIS_WEIGHTS sum {s} ≠ 1.0 (±0.001)");
    }

    #[test]
    fn v2_tables_have_five_dims() {
        assert_eq!(V2_GRAPH_WEIGHTS.len(), 5, "v2 graph must have 5 dims");
        assert_eq!(V2_SYNTHESIS_WEIGHTS.len(), 5, "v2 synthesis must have 5 dims");
    }

    #[test]
    fn v2_tables_all_contain_faithfulness() {
        let has = |t: &[(&str, f32)]| t.iter().any(|(k, _)| *k == "faithfulness");
        assert!(has(V2_GRAPH_WEIGHTS), "V2_GRAPH_WEIGHTS must contain faithfulness");
        assert!(has(V2_SYNTHESIS_WEIGHTS), "V2_SYNTHESIS_WEIGHTS must contain faithfulness");
    }

    #[test]
    fn v2_tables_are_distinct_from_each_other_and_v1() {
        // Pointer-distinct: same pointer → same table (reuse bug)
        assert_ne!(V2_GRAPH_WEIGHTS.as_ptr(), V2_SYNTHESIS_WEIGHTS.as_ptr());
        // Also distinct from v1 tables
        assert_ne!(V2_GRAPH_WEIGHTS.as_ptr(), GRAPH_WEIGHTS.as_ptr());
        assert_ne!(V2_SYNTHESIS_WEIGHTS.as_ptr(), SYNTHESIS_WEIGHTS.as_ptr());
    }
}
