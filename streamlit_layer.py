from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import streamlit as st

from target_context_inference import blend_target_context, score_ligand_against_klifs
from training_layer import (
    _nearest_neighbor_similarity,
    apply_probability_calibration,
    featurize_one_smiles,
    load_surrogate_bundle,
)
from uncertainty_layer import estimate_uncertainty

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw

    HAS_RDKIT = True
except Exception:
    Chem = None
    AllChem = None
    Draw = None
    HAS_RDKIT = False


BUNDLE_PATH = os.environ.get("KINASE_SURROGATE_BUNDLE", "artifacts/smiles_surrogate_bundle.joblib")


FOUR_STATE_LABELS = ["Inactive", "Likely Inactive", "Likely Active", "Active"]


def _soft_membership(value: float, center: float, width: float) -> float:
    return float(np.exp(-((value - center) ** 2) / max(2.0 * width * width, 1e-6)))


def _four_state_support(prob: float, pic50: float, uncertainty_overall: float) -> dict[str, float]:
    prob_templates = {
        "Inactive": 0.12,
        "Likely Inactive": 0.35,
        "Likely Active": 0.65,
        "Active": 0.88,
    }
    pic50_templates = {
        "Inactive": 4.2,
        "Likely Inactive": 4.9,
        "Likely Active": 5.7,
        "Active": 6.5,
    }
    width_prob = 0.16 + 0.10 * float(uncertainty_overall)
    width_pic50 = 0.55 + 0.45 * float(uncertainty_overall)
    raw = {}
    for label in FOUR_STATE_LABELS:
        prob_score = _soft_membership(prob, prob_templates[label], width_prob)
        pic50_score = _soft_membership(pic50, pic50_templates[label], width_pic50)
        raw[label] = max(1e-6, 0.58 * prob_score + 0.42 * pic50_score)
    total = sum(raw.values())
    return {label: float(score / total) for label, score in raw.items()}


def _classify_state(prob: float, pic50: float, uncertainty_overall: float) -> tuple[str, dict[str, float], str]:
    support = _four_state_support(prob, pic50, uncertainty_overall)
    ordered = sorted(support.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ordered[0]
    margin = top_score - ordered[1][1]
    if top_score >= 0.60 and margin >= 0.15:
        confidence = "high"
    elif top_score >= 0.45 and margin >= 0.08:
        confidence = "moderate"
    else:
        confidence = "low"
    return top_label, support, confidence


def _pic50_range(pic50: float, uncertainty_overall: float) -> tuple[float, float]:
    half_width = 0.35 + 1.15 * float(uncertainty_overall)
    return max(3.0, pic50 - half_width), min(12.0, pic50 + half_width)


def _probability_range(prob: float, uncertainty_overall: float) -> tuple[float, float]:
    half_width = 0.08 + 0.32 * float(uncertainty_overall)
    return max(0.0, prob - half_width), min(1.0, prob + half_width)


def _render_molecule(smiles: str):
    if not HAS_RDKIT:
        return None, None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    img = Draw.MolToImage(mol, size=(500, 320))
    mol3d = Chem.AddHs(mol)
    try:
        AllChem.EmbedMolecule(mol3d, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol3d)
        block = Chem.MolToMolBlock(mol3d)
    except Exception:
        block = Chem.MolToMolBlock(mol)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue(), block


def _confidence_badge(level: str) -> str:
    mapping = {
        "high": "Strong internal support",
        "moderate": "Moderate internal support",
        "low": "Weak internal support",
    }
    return mapping.get(level, level.title())


def _final_recommendation(result: dict[str, object]) -> dict[str, str]:
    uncertainty = float(result["uncertainty"]["overall"])
    neighbor_similarity = float(result["nearest_neighbor_similarity"])
    decision_conf = str(result["decision_confidence"])
    state = str(result["activity_class"])

    if result.get("target_aware_activity_class"):
        target_state = str(result["target_aware_activity_class"])
    else:
        target_state = state

    if neighbor_similarity < 0.35 or uncertainty >= 0.55:
        action = "Do not use for scientific decision-making"
        rationale = "The chemistry is too far from known training support or the uncertainty is too high."
    elif decision_conf == "low":
        action = "Use only as weak screening triage"
        rationale = "The class ranking is unstable even though one state is currently leading."
    elif state != target_state:
        action = "Treat as target-sensitive and validate experimentally"
        rationale = "Ligand-only and target-aware interpretations are not aligned."
    elif "Likely" in state:
        action = "Moderate screening lead, requires follow-up"
        rationale = "The model favors activity, but the evidence is not strong enough for a hard call."
    else:
        action = "Reasonable screening hypothesis"
        rationale = "The current evidence is directionally consistent, but still not a substitute for assay data."

    return {
        "recommended_action": action,
        "rationale": rationale,
    }


def _evidence_table(result: dict[str, object]) -> list[dict[str, str]]:
    rows = [
        {
            "Evidence Layer": "Ligand model",
            "Strength": _confidence_badge(str(result["decision_confidence"])),
            "What it means": f"The learned ligand-only model currently ranks this as {result['activity_class']}.",
        },
        {
            "Evidence Layer": "Applicability domain",
            "Strength": "Weak" if float(result["nearest_neighbor_similarity"]) < 0.35 else ("Moderate" if float(result["nearest_neighbor_similarity"]) < 0.55 else "Strong"),
            "What it means": "How close the molecule is to chemistry the model has seen before.",
        },
        {
            "Evidence Layer": "Calibration",
            "Strength": "Weak" if float(result["holdout_calibration_metrics"].get("ece", np.nan)) > 0.20 else "Moderate",
            "What it means": "Whether predicted probabilities behave like observed frequencies on holdout data.",
        },
    ]
    if "target_context" in result:
        rows.append(
            {
                "Evidence Layer": "Pocket-context heuristic",
                "Strength": "Directional only",
                "What it means": "A rule-based KLIFS compatibility re-ranking, not a retrained joint ligand-target predictor.",
            }
        )
    return rows


def _state_probability_table(label: str, prob_range: tuple[float, float], pic50_range: tuple[float, float], state_support: dict[str, float]) -> list[dict[str, str]]:
    ordered = sorted(state_support.items(), key=lambda item: item[1], reverse=True)
    return [
        {
            "Summary": "Top state",
            "Value": label,
            "Interpretation": "Highest-ranked activity state after combining pIC50, probability, and uncertainty.",
        },
        {
            "Summary": "State support gap",
            "Value": f"{ordered[0][1] - ordered[1][1]:.2f}",
            "Interpretation": "How far the leading state is ahead of the runner-up.",
        },
        {
            "Summary": "Estimated pIC50 interval",
            "Value": f"{pic50_range[0]:.2f} to {pic50_range[1]:.2f}",
            "Interpretation": "Approximate model interval, not a formal confidence interval.",
        },
        {
            "Summary": "Estimated probability interval",
            "Value": f"{prob_range[0]:.2f} to {prob_range[1]:.2f}",
            "Interpretation": "Approximate range for activity probability after uncertainty inflation.",
        },
    ]


def _format_model_quality(metrics: dict[str, float]) -> list[dict[str, str]]:
    brier = float(metrics.get("brier", np.nan))
    ece = float(metrics.get("ece", np.nan))
    rows = [
        {
            "Metric": "Calibration (ECE)",
            "Value": f"{ece:.3f}" if not np.isnan(ece) else "n/a",
            "Interpretation": "Lower is better; <0.10 is good, >0.20 is weak.",
        },
        {
            "Metric": "Brier Score",
            "Value": f"{brier:.3f}" if not np.isnan(brier) else "n/a",
            "Interpretation": "Lower is better; combines calibration and sharpness.",
        },
    ]
    return rows


def _applicability_summary(result: dict[str, object]) -> list[dict[str, str]]:
    similarity = float(result["nearest_neighbor_similarity"])
    ece = float(result["holdout_calibration_metrics"].get("ece", np.nan))
    return [
        {
            "Signal": "Chemistry Neighborhood",
            "Value": f"{similarity:.3f}",
            "Meaning": "How close the input ligand is to known training chemistry.",
            "Verdict": "Weak support" if similarity < 0.35 else ("Moderate support" if similarity < 0.55 else "Strong support"),
        },
        {
            "Signal": "Deployment Reliability",
            "Value": str(result["domain_warning"]),
            "Meaning": "Should this be used for decisions or only for triage?",
            "Verdict": "Do not trust for decisions" if str(result["domain_warning"]).startswith("not") else "Triage only",
        },
        {
            "Signal": "Probability Calibration",
            "Value": f"{ece:.3f}" if not np.isnan(ece) else "n/a",
            "Meaning": "How much predicted probabilities drift from actual frequencies.",
            "Verdict": "Weak calibration" if (not np.isnan(ece) and ece > 0.20) else "Usable with caution",
        },
    ]


def _pocket_summary_table(pocket_summary: dict[str, object]) -> list[dict[str, str]]:
    motifs = pocket_summary.get("motif_flags", {})
    residues = pocket_summary.get("residue_classes", {})
    dominant_residue = max(residues.items(), key=lambda item: item[1])[0] if residues else "unknown"
    motif_hits = [name.replace("_", " ") for name, val in motifs.items() if float(val) >= 1.0]
    motif_text = ", ".join(motif_hits[:3]) if motif_hits else "No strong motif hits"
    return [
        {
            "Pocket Aspect": "Pocket Completeness",
            "Value": f"{float(pocket_summary.get('pocket_completeness', 0.0)):.2f}",
            "Meaning": "Coverage of the KLIFS-aligned pocket sequence.",
        },
        {
            "Pocket Aspect": "Dominant Residue Character",
            "Value": dominant_residue.replace("_", " ").title(),
            "Meaning": "Most abundant residue chemistry in the pocket profile.",
        },
        {
            "Pocket Aspect": "Most Salient Motifs",
            "Value": motif_text,
            "Meaning": "Pocket motifs that most strongly shape heuristic compatibility.",
        },
    ]


def _predict(smiles: str) -> dict[str, object]:
    bundle = load_surrogate_bundle(BUNDLE_PATH)
    X, query_fp = featurize_one_smiles(smiles)

    reg_predictions = np.asarray([model.predict(X)[0] for model in bundle["reg_models"].values()], dtype=float)
    raw_probabilities = np.asarray([model.predict_proba(X)[0, 1] for model in bundle["clf_models"].values()], dtype=float)
    clf_probabilities = apply_probability_calibration(raw_probabilities, bundle.get("probability_calibration", {"method": "identity"}))

    nn_similarity, nn_idx = _nearest_neighbor_similarity(query_fp, bundle["reference_fps"])
    neighbor_uncertainty = float(bundle["reference_uncertainty"][nn_idx]) if nn_idx >= 0 else 0.5
    nearest_scaffold = bundle.get("reference_scaffolds", [None] * len(bundle["reference_smiles"]))[nn_idx] if nn_idx >= 0 else None

    mean_pic50 = float(np.mean(reg_predictions))
    mean_prob = float(np.mean(clf_probabilities))
    calibration_error = float(bundle.get("holdout_calibration_metrics", {}).get("ece", 0.15))
    uncertainty = estimate_uncertainty(
        reg_predictions=reg_predictions,
        clf_probabilities=clf_probabilities,
        neighbor_similarity=nn_similarity,
        neighbor_uncertainty=neighbor_uncertainty,
        calibration_error=calibration_error,
        mean_probability=mean_prob,
    )

    pic50_lo, pic50_hi = _pic50_range(mean_pic50, uncertainty.overall)
    prob_lo, prob_hi = _probability_range(mean_prob, uncertainty.overall)
    activity_label, activity_support, decision_confidence = _classify_state(mean_prob, mean_pic50, uncertainty.overall)
    domain_warning = (
        "not reliable for decision-making"
        if nn_similarity < 0.40 or float(uncertainty.overall) >= 0.45
        else "screening-only guidance"
    )

    return {
        "pIC50": mean_pic50,
        "pIC50_range": (pic50_lo, pic50_hi),
        "activity_probability": mean_prob,
        "activity_probability_range": (prob_lo, prob_hi),
        "activity_class": activity_label,
        "activity_support": activity_support,
        "decision_confidence": decision_confidence,
        "uncertainty": uncertainty.to_dict(),
        "nearest_training_smiles": bundle["reference_smiles"][nn_idx] if nn_idx >= 0 else None,
        "nearest_neighbor_similarity": nn_similarity,
        "nearest_scaffold": nearest_scaffold,
        "domain_warning": domain_warning,
        "chosen_model_family": bundle.get("chosen_model_family", "unknown"),
        "scientific_context": bundle.get("scientific_context", {}),
        "holdout_calibration_metrics": bundle.get("holdout_calibration_metrics", {}),
        "reg_prediction_spread": float(np.std(reg_predictions)),
        "clf_probability_spread": float(np.std(clf_probabilities)),
    }


def _predict_with_target_context(smiles: str, klifs_sequence: str, kinase_family: str) -> dict[str, object]:
    base = _predict(smiles)
    compatibility = score_ligand_against_klifs(smiles, klifs_sequence=klifs_sequence, kinase_family=kinase_family)
    blended = blend_target_context(
        ligand_only_pic50=float(base["pIC50"]),
        ligand_only_prob=float(base["activity_probability"]),
        compatibility=compatibility,
    )
    target_pic50 = blended["target_aware_pic50"]
    target_prob = blended["target_aware_probability"]
    target_class, target_support, target_confidence = _classify_state(target_prob, target_pic50, float(base["uncertainty"]["overall"]))
    target_pic50_range = _pic50_range(target_pic50, float(base["uncertainty"]["overall"]))
    target_prob_range = _probability_range(target_prob, float(base["uncertainty"]["overall"]))
    base["target_context"] = blended
    base["target_aware_pIC50"] = target_pic50
    base["target_aware_pIC50_range"] = target_pic50_range
    base["target_aware_activity_probability"] = target_prob
    base["target_aware_activity_probability_range"] = target_prob_range
    base["target_aware_activity_class"] = target_class
    base["target_aware_activity_support"] = target_support
    base["target_aware_decision_confidence"] = target_confidence
    return base


def main() -> None:
    st.set_page_config(page_title="Kinase SMILES Predictor", layout="wide")
    st.title("Kinase SMILES Predictor")
    st.caption("Target-aware screening interface. Outputs are approximate ranges, not exact biochemical truth.")

    st.warning(
        "This dashboard is for hypothesis generation and screening triage only. Cross-kinase scientific claims still belong to the benchmark pipeline, not this app."
    )

    smiles = st.text_area("Input SMILES", height=120, placeholder="CCO")
    klifs_sequence = st.text_area(
        "KLIFS Pocket Sequence (optional for target-aware mode)",
        height=120,
        placeholder="Enter the aligned KLIFS pocket sequence here",
    )
    kinase_family = st.text_input("Kinase Family (optional)", value="UNKNOWN")
    predict_clicked = st.button("Predict")

    with st.expander("How to read this dashboard", expanded=True):
        st.markdown(
            "\n".join(
                [
                    "- Do not interpret `0.78` vs `0.82` as a precise biochemical difference.",
                    "- The app now ranks across four states: Inactive, Likely Inactive, Likely Active, and Active.",
                    "- Low nearest-neighbor similarity means the ligand is out of the model's familiar chemistry region.",
                    "- KLIFS target-aware mode re-ranks the ligand-only prediction using pocket pattern compatibility, not a fully retrained joint model.",
                ]
            )
        )

    if predict_clicked:
        try:
            if str(klifs_sequence).strip():
                result = _predict_with_target_context(smiles, klifs_sequence=klifs_sequence, kinase_family=kinase_family)
            else:
                result = _predict(smiles)
        except Exception as exc:
            st.error(str(exc))
            return

        mol_png, mol_block = _render_molecule(smiles)
        if mol_png is not None:
            st.subheader("Molecule")
            left, right = st.columns([2, 3])
            left.image(mol_png, caption="2D structure from input SMILES", use_container_width=True)
            if mol_block:
                right.download_button(
                    "Download 3D Mol Block",
                    mol_block,
                    file_name="input_molecule_3d.mol",
                    mime="chemical/x-mdl-molfile",
                )
                right.caption("The downloadable Mol block is an on-the-fly 3D conformer guess from RDKit.")

        if result["domain_warning"] == "not reliable for decision-making":
            st.error("Applicability domain warning: this prediction is not reliable for decision-making.")
        else:
            st.info("Applicability domain check: this result may be useful for screening triage, but still requires kinase-aware follow-up.")

        recommendation = _final_recommendation(result)
        st.subheader("Scientific Summary")
        s1, s2 = st.columns([2, 3])
        s1.metric("Recommended Use", recommendation["recommended_action"])
        s2.info(recommendation["rationale"])
        st.dataframe(pd.DataFrame(_evidence_table(result)), use_container_width=True, hide_index=True)

        st.subheader("Ligand-Only Estimate")
        col1, col2, col3 = st.columns(3)
        col1.metric("pIC50", f"{result['pIC50']:.2f}", help=f"Approximate range: {result['pIC50_range'][0]:.2f} to {result['pIC50_range'][1]:.2f}")
        col2.metric("Active Probability", f"{result['activity_probability']:.2f}", help=f"Approximate range: {result['activity_probability_range'][0]:.2f} to {result['activity_probability_range'][1]:.2f}")
        col3.metric("Interpretation", str(result["activity_class"]))
        st.caption(
            f"Estimated pIC50 range: {result['pIC50_range'][0]:.2f} to {result['pIC50_range'][1]:.2f} | "
            f"Probability range: {result['activity_probability_range'][0]:.2f} to {result['activity_probability_range'][1]:.2f} | "
            f"Decision confidence: {result['decision_confidence']}"
        )
        l1, l2 = st.columns([2, 3])
        ligand_support_df = pd.DataFrame(
            {"State": list(result["activity_support"].keys()), "Support": list(result["activity_support"].values())}
        ).sort_values("Support", ascending=False)
        l1.dataframe(
            pd.DataFrame(
                _state_probability_table(
                    result["activity_class"],
                    result["activity_probability_range"],
                    result["pIC50_range"],
                    result["activity_support"],
                )
            ),
            use_container_width=True,
            hide_index=True,
        )
        l2.dataframe(ligand_support_df, use_container_width=True, hide_index=True)

        if "target_context" in result:
            st.subheader("Target-Aware Re-ranking")
            t1, t2, t3 = st.columns(3)
            t1.metric("Target-Aware pIC50", f"{result['target_aware_pIC50']:.2f}", help=f"Approximate range: {result['target_aware_pIC50_range'][0]:.2f} to {result['target_aware_pIC50_range'][1]:.2f}")
            t2.metric("Target-Aware Probability", f"{result['target_aware_activity_probability']:.2f}", help=f"Approximate range: {result['target_aware_activity_probability_range'][0]:.2f} to {result['target_aware_activity_probability_range'][1]:.2f}")
            t3.metric("Interpretation", str(result["target_aware_activity_class"]))
            st.caption(
                "The KLIFS-conditioned output is a re-ranked screening estimate based on ligand-pocket compatibility heuristics, not an exact kinase activity measurement. "
                f"Decision confidence: {result['target_aware_decision_confidence']}"
            )
            t4, t5 = st.columns([2, 3])
            target_support_df = pd.DataFrame(
                {"State": list(result["target_aware_activity_support"].keys()), "Support": list(result["target_aware_activity_support"].values())}
            ).sort_values("Support", ascending=False)
            t4.dataframe(
                pd.DataFrame(
                    _state_probability_table(
                        result["target_aware_activity_class"],
                        result["target_aware_activity_probability_range"],
                        result["target_aware_pIC50_range"],
                        result["target_aware_activity_support"],
                    )
                ),
                use_container_width=True,
                hide_index=True,
            )
            t5.dataframe(target_support_df, use_container_width=True, hide_index=True)

        st.subheader("Uncertainty Profile")
        unc = result["uncertainty"]
        unc_df = pd.DataFrame([
            {"Component": "Overall uncertainty", "Value": float(unc["overall"]), "Meaning": "Aggregate uncertainty used for interval inflation and caution flags."},
            {"Component": "Out-of-domain risk", "Value": float(unc["out_of_domain"]), "Meaning": "Distance from familiar chemistry support."},
            {"Component": "Boundary ambiguity", "Value": float(unc["boundary_ambiguity"]), "Meaning": "How close the prediction is to the class boundary."},
            {"Component": "Calibration penalty", "Value": float(unc["calibration_penalty"]), "Meaning": "Penalty from imperfect holdout calibration."},
            {"Component": "Data quality", "Value": float(unc["data_quality"]), "Meaning": "Reliability carried over from the nearest supported training example."},
        ])
        u1, u2 = st.columns([2, 3])
        u1.metric("Uncertainty Label", str(unc["confidence_label"]).title())
        u1.metric("Overall Uncertainty", f"{float(unc['overall']):.2f}")
        u2.dataframe(unc_df.sort_values("Value", ascending=False), use_container_width=True, hide_index=True)
        st.caption(
            f"Confidence label: {unc['confidence_label']} | Regression spread: {result['reg_prediction_spread']:.3f} | "
            f"Probability spread: {result['clf_probability_spread']:.3f}"
        )

        st.subheader("Applicability Domain")
        domain_df = pd.DataFrame(
            {
                "measure": ["nearest_neighbor_similarity", "1 - similarity", "holdout_ece"],
                "value": [
                    float(result["nearest_neighbor_similarity"]),
                    float(1.0 - result["nearest_neighbor_similarity"]),
                    float(result["holdout_calibration_metrics"].get("ece", np.nan)),
                ],
            }
        )
        d1, d2 = st.columns([3, 2])
        d1.line_chart(domain_df.set_index("measure"))
        d2.dataframe(pd.DataFrame(_applicability_summary(result)), use_container_width=True, hide_index=True)
        with st.expander("Nearest Chemistry Reference"):
            st.write(
                {
                    "nearest_training_smiles": result["nearest_training_smiles"],
                    "nearest_scaffold": result["nearest_scaffold"],
                }
            )

        st.subheader("Model Context")
        mc1, mc2 = st.columns([2, 3])
        mc1.metric("Serving Model", str(result["chosen_model_family"]).replace("_", " ").title())
        mc1.metric("Scientific Goal", "Cross-Kinase Generalization")
        mc1.metric("Serving Goal", "Ligand / Pocket Screening")
        mc2.dataframe(pd.DataFrame(_format_model_quality(result["holdout_calibration_metrics"])), use_container_width=True, hide_index=True)

        if "target_context" in result:
            st.subheader("Pocket Interaction Rationale")
            contributors = result["target_context"].get("ranked_contributors", [])
            rationale_df = pd.DataFrame(contributors[:6])
            r1, r2 = st.columns([3, 2])
            if not rationale_df.empty:
                r1.dataframe(rationale_df, use_container_width=True, hide_index=True)
                top = rationale_df.iloc[0]
                r2.metric("Top Contributor", str(top["feature"]).replace("_", " "))
                r2.metric("Contribution", f"{float(top['contribution']):.2f}")
                r2.caption(str(top["direction"]).capitalize())
            st.subheader("Pocket Summary")
            st.dataframe(
                pd.DataFrame(_pocket_summary_table(result["target_context"]["pocket_summary"])),
                use_container_width=True,
                hide_index=True,
            )
            risks = result["target_context"].get("dominant_risks", [])
            if risks:
                st.subheader("Key Risks")
                for risk in risks:
                    st.warning(risk)


if __name__ == "__main__":
    main()
