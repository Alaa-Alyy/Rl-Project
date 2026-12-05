"""Refresh the Word report and MDP specification PDF from current artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                               PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_results():
    val = json.loads((ROOT / "results/m1/validation_summary.json").read_text(encoding="utf-8"))
    tune = json.loads((ROOT / "results/m1/reward_tuning_summary.json").read_text(encoding="utf-8"))
    cal = json.loads((ROOT / "data/m1/calibration/calibration_summary.json").read_text(encoding="utf-8"))
    return val, tune, cal


def fmt(x, digits=3):
    return f"{x:.{digits}f}"


def update_docx(val, tune, cal):
    path = ROOT / "reports/Environment_Report_M1.docx"
    doc = Document(path)
    generated_prefixes = (
        "Prerequisite graph scope and IRT difficulty source",
        "StudentEnv intentionally uses a compressed five-topic chain",
        "For every topic in both curricula, IRT difficulty b is computed",
        "Regenerated environment validation used",
        "Regenerated C-05/C-06 diagnostic",
    )
    for paragraph in list(doc.paragraphs):
        if any(paragraph.text.startswith(prefix) for prefix in generated_prefixes):
            paragraph._element.getparent().remove(paragraph._element)
    changes = {
        "StudentEnv uses a tabular encoding of student knowledge across 4 programming topics (Variables, Loops, Functions, Recursion). Each topic has 3 discrete mastery levels (0=novice, 1=intermediate, 2=proficient), yielding 3^4 = 81 states encoded in base-3. State 80 is the terminal state (all topics at level 2).":
        "StudentEnv encodes five ASSISTments mathematics skills, each with three mastery levels (Low=0, Medium=1, High=2). Base-3 encoding gives 3^5 = 243 states; state 0 is the all-Low initial state and state 242 is terminal when all five skills are High. The prerequisite sequence is Addition Whole Numbers → Multiplication and Division Integers → Equation Solving Two or Fewer Steps → Finding Percents → Proportion. Proportion is the added fifth topic: it is an ASSISTments skill with fitted BKT parameters and extends percent reasoning to ratios, a progression represented in grade-level ratio/percent standards [7]. Its difficulty is derived from its calibrated prior, not chosen by topic-count alone. Its 15 actions pair each skill with Easy, Medium, or Hard practice.",
        "The weights were tuned by grid search over 243 configurations on a synthetic validation population (200 students, 5 seeds). The zpd_tutor policy scored 20.03 vs the best hacking policy (hard_rusher) at 10.50 — a margin of 0.41. Spearman rank alignment = 1.0.":
        "The 243-configuration grid was rerun on 200 seeded simulated students per probe policy using the calibrated population parameters. Selected weights: alpha=20, beta=2, lambda=0.60, delta=0.25, eta=1. The resulting alignment is 0.600 and hacking margin 0.0645; see the validation discussion for the weaker margin and random-valid baseline.",
        "pyBKT EM was run on the ASSISTments 2009 dataset (Feng et al., 2009; CC-BY). The fitted parameters replace the SYNTHETIC_FALLBACK values at runtime.":
        "pyBKT EM was run on the ASSISTments 2009–2010 skill-builder dataset [3, 6]. The implementation loads population medians and per-skill rows from calibration/results. MainLearningEnv's hidden simulator uses profile-adjusted population medians; its KnowledgeTracer uses per-topic guess/slip likelihoods and learn/forget updates, while the tracer's continuous initial-mastery prior is separate. StudentEnv uses per-topic learn/forget rates in its discrete transition model; guess/slip and continuous IRT difficulty do not enter its P/R kernel. All 20 unique curriculum topics have matched rows, and a missing prior fails curriculum construction.",
        "Evaluation on held-out test set (42,437 rows):":
        f"Calibration evaluation on the held-out student split ({cal['evaluation']['test_rows']:,} response rows):",
        "Both share env.student_model.StudentSimulator (hidden dynamics), env.student_model.KnowledgeTracer (observable state estimator), env.curriculum (prerequisite DAG), and env.reward (reward decomposition).":
        "MainLearningEnv uses env.student_model.StudentSimulator, KnowledgeTracer, curriculum, and decomposed reward. StudentEnv uses the shared DiscreteStudentEnv transition enumerator for its five-topic finite MDP and exact get_model() export.",
    }
    for p in doc.paragraphs:
        if p.text in changes:
            p.text = changes[p.text]
        elif p.text.startswith("The 243-configuration grid was rerun"):
            from experiments.probe_policies import HACKING_PROBES
            strongest = max(HACKING_PROBES, key=lambda name: tune["chosen_policy_returns"][name])
            p.text = (
                f"The 243-configuration grid was rerun on 200 seeded simulated students per probe policy. "
                f"Selected weights: alpha={tune['chosen_weights']['alpha']:g}, beta={tune['chosen_weights']['beta']:g}, "
                f"lambda={tune['chosen_weights']['lam']:g}, delta={tune['chosen_weights']['delta']:g}, eta={tune['chosen_weights']['eta']:g}. "
                f"Alignment={tune['chosen_alignment']:.3f}; hacking margin={tune['chosen_hacking_margin']:.3f}. "
                f"Discounted tutor return={tune['chosen_policy_returns']['zpd_tutor']:.3f}; "
                f"strongest designated probe ({strongest})={tune['chosen_policy_returns'][strongest]:.3f}; "
                f"random-valid={tune['chosen_policy_returns']['random_valid']:.3f}."
            )
        elif p.text.startswith("pyBKT EM was run on the ASSISTments"):
            p.text = (
                "pyBKT EM was run on the ASSISTments 2009–2010 skill-builder dataset. "
                "The MainLearningEnv hidden simulator uses profile-adjusted population medians; the KnowledgeTracer uses per-topic guess/slip likelihoods and learn/forget updates. "
                "StudentEnv uses per-topic learn/forget rates; guess/slip and continuous difficulty do not enter its P/R kernel. All 20 unique curriculum topics have matched rows. A missing prior "
                "fails curriculum construction. "
                ""
            )
        elif p.text.startswith("[6] Emmery"):
            p.text = ("[6] Badrinath, A., Wang, F., & Pardos, Z. A. (2021). "
                      "pyBKT: An Accessible Python Library of Bayesian Knowledge Tracing Models. EDM, 468–474.")
        elif p.text == "The package exposes two environments from the same core simulator:":
            p.text = "The package exposes two environments with distinct transition models:"
        elif p.text.startswith("StudentEnv encodes five ASSISTments"):
            p.text = changes[next(k for k in changes if k.startswith("StudentEnv uses a tabular"))]
        elif p.text.startswith("Both share env.student_model"):
            p.text = changes[next(k for k in changes if k.startswith("Both share env.student_model"))]

    # Environment dimensions and interface.
    t = next(table for table in doc.tables if table.cell(0, 0).text == "Environment")
    values = [
        ["Environment", "State and action dimensions", "Interface / use"],
        ["StudentEnv", "243 states; 15 actions", "Base-3; exact get_model(); tabular Q-learning, DP, MC"],
        ["MainLearningEnv", "Box(63,); 80 actions", "Gymnasium + action_masks(); Double DQN / MaskablePPO"],
    ]
    for ri, row in enumerate(values):
        for ci, text in enumerate(row):
            t.cell(ri, ci).text = text

    # Main reward table.
    wt = tune["chosen_weights"]
    reward_table = next(table for table in doc.tables if table.cell(0, 0).text == "Component")
    for row, val_text in zip(reward_table.rows[1:], [
        f"α = {wt['alpha']:g}", f"β = {wt['beta']:g} (once per topic)",
        f"λ = {wt['lam']:g}", f"δ = {wt['delta']:g}", f"η = {wt['eta']:g}",
    ]):
        row.cells[2].text = val_text
        if row.cells[0].text == "Time cost":
            row.cells[1].text = "−λ · minutes / 10"
        if row.cells[0].text == "Completion bonus":
            row.cells[1].text = "β per topic first reaching 0.85 on expected hidden score"
    profile_table = next(table for table in doc.tables if table.cell(0, 0).text == "Profile")
    profile_table.cell(0, 1).text = "Learn reference"
    profile_table.cell(0, 2).text = "Forget reference"

    # Exact held-out calibration values (already the values used by current artifacts).
    e = cal["evaluation"]
    eval_table = next(table for table in doc.tables if table.cell(0, 0).text == "Metric")
    for row in eval_table.rows[1:]:
        metric = row.cells[0].text
        if metric == "AUC-ROC":
            row.cells[1].text = fmt(e["bkt_auc"])
            row.cells[2].text = fmt(e["baseline_auc"])
        elif metric == "RMSE":
            row.cells[1].text = fmt(e["bkt_rmse"])
            row.cells[2].text = fmt(e["baseline_rmse"])

    # Concise current validation evidence, not historical claims.
    probes = val["E5_E6_probes"]
    ablation = pd.read_csv(ROOT / "results/m1/reward_policy_ablation_summary.csv")
    def ablation_value(prior, lam, policy, metric):
        row = ablation[(ablation.initial_prior == prior) & (ablation["lambda"] == lam) & (ablation.policy == policy)].iloc[0]
        return float(row[metric])
    old_tutor = ablation_value(0.0, 0.60, "zpd_tutor", "mean_return")
    old_random = ablation_value(0.0, 0.60, "random_valid", "mean_return")
    new_tutor = ablation_value(0.55, 0.15, "zpd_tutor", "mean_return")
    new_random = ablation_value(0.55, 0.15, "random_valid", "mean_return")
    from experiments.probe_policies import HACKING_PROBES
    strongest = max(HACKING_PROBES, key=lambda k: probes[k]["return"])
    vtab = val["E7_lln"]
    tracer = val["E9_tracer"]["results"]["zpd_tutor"]
    legacy_tracer = tracer["legacy_zero"]
    selected_tracer = tracer["validation_selected"]
    paired_comparison = probes.get("paired_random_valid_minus_tutor", {})
    paired_return = paired_comparison.get("return", {})
    row_values = [
        ("E1 Learning", f"{val['n_test_students']} seeded simulated students per profile", "Regenerated; see E1 CSV/figure"),
        ("E2 Difficulty", "3,000 repetitions per level/activity", "Regenerated; four MainLearningEnv activities"),
        ("E3 Forgetting", "50-step retention probes per profile", "Regenerated; see E3 CSV/figure"),
        ("E4 Action mask", "200 test students; episode action masks", f"Random-valid violation {fmt(val['E4_masking']['violation_rate']['random_valid'])}; random-unmasked {fmt(val['E4_masking']['violation_rate']['random_unmasked'])}"),
        ("E5–E6 Probe policies", "200 paired test seeds; undiscounted total return", f"Tutor={fmt(probes['zpd_tutor']['return'])}; random-valid={fmt(probes['random_valid']['return'])}; paired Δ={fmt(paired_return.get('mean_random_valid_minus_tutor', float('nan')))} +/- {fmt(paired_return.get('ci95_half_width', float('nan')))} (95% CI half-width)"),
        ("E7 LLN consistency", f"{vtab['n_samples']:,} sampled transitions", f"Maximum |z|={fmt(vtab['max_abs_z'])}; exact agreement within 5σ"),
        ("E8 Tabular policy", "Value iteration on the exported five-topic model", "Non-trivial difficulty mix for all three profiles"),
        ("E9 Tracer", "Original tutor protocol; 200 independent test students", f"Zero prior MAE/r={fmt(legacy_tracer['mae'])}/{fmt(legacy_tracer['corr'])}; selected prior {val['E9_tracer']['selected_initial_prior']:.2f} MAE/r={fmt(selected_tracer['mae'])}/{fmt(selected_tracer['corr'])}"),
    ]
    vt = next(table for table in doc.tables if table.cell(0, 0).text == "Test")
    for i, vals in enumerate(row_values, start=1):
        for j, text in enumerate(vals):
            vt.cell(i, j).text = text

    # Update validation/test summary and clearly state remaining diagnostic gap.
    for p in doc.paragraphs:
        if p.text.startswith("The fitted parameters replace"):
            p.text = changes[next(k for k in changes if k.startswith("pyBKT EM"))]
    # Add the five fitted topic-level rates beside the calibration discussion.
    if not any(p.text == "Per-skill calibration used by StudentEnv" for p in doc.paragraphs):
        anchor = next(p for p in doc.paragraphs if p.text.startswith("pyBKT EM was run"))
        heading = doc.add_paragraph("Per-skill calibration used by StudentEnv", style="Heading 3")
        skill_table = doc.add_table(rows=1, cols=4)
        for cell, text in zip(skill_table.rows[0].cells, ("ASSISTments skill", "Prior", "Learn", "Forget")):
            cell.text = text
        skill_rows = pd.read_csv(ROOT / "data/m1/calibration/per_skill_bkt_params.csv").set_index("skill_name")
        for topic in __import__("env").TABULAR_CURRICULUM.topics:
            row = skill_table.add_row().cells
            values = [topic.name, *(f"{float(skill_rows.loc[topic.name, col]):.4f}" for col in ("prior", "learns", "forgets"))]
            for cell, text in zip(row, values):
                cell.text = text
        anchor._p.addnext(heading._p)
        heading._p.addnext(skill_table._tbl)
    e9 = val["E9_tracer"]
    e9_arms = e9["results"]["zpd_tutor"]
    doc.add_paragraph(
        f"Regenerated environment validation used {val['n_test_students']} independent test seeds per profile. "
        f"For E9 under the original tutor protocol, the legacy zero initial prior had test MAE={e9_arms['legacy_zero']['mae']:.3f}, r={e9_arms['legacy_zero']['corr']:.3f}; "
        f"the validation-selected prior ({e9['selected_initial_prior']:.2f}) had test MAE={e9_arms['validation_selected']['mae']:.3f}, "
        f"r={e9_arms['validation_selected']['corr']:.3f}. The prior was selected on validation data only. "
        f"Reward tuning across {tune['configs_total']} configurations produced alignment={tune['chosen_alignment']:.3f} "
        f"and designated-exploit margin={tune['chosen_hacking_margin']:.3f}; random-valid is treated as a legitimate baseline. "
        f"On paired test seeds, random-valid minus tutor return was {paired_return.get('mean_random_valid_minus_tutor', float('nan')):.3f} "
        f"(95% CI half-width {paired_return.get('ci95_half_width', float('nan')):.3f}). "
        f"A validation-only 2x2 ablation changed discounted tutor/random-valid returns from {old_tutor:.3f}/{old_random:.3f} "
        f"(prior 0.00, lambda 0.60) to {new_tutor:.3f}/{new_random:.3f} (prior 0.55, lambda 0.15); see fig_reward_policy_ablation.png."
    )
    # Keep headings attached to their first content and prevent table rows from
    # splitting over page boundaries in Word.
    for paragraph in doc.paragraphs:
        if paragraph.style and paragraph.style.name.startswith("Heading"):
            paragraph.paragraph_format.keep_with_next = True
        if paragraph.text.strip() == "2.2 Action Space":
            paragraph.paragraph_format.page_break_before = True
    for table in doc.tables:
        for row in table.rows:
            tr_pr = row._tr.get_or_add_trPr()
            if tr_pr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}cantSplit") is None:
                tr_pr.append(OxmlElement("w:cantSplit"))
    doc.add_heading("Prerequisite graph scope and IRT difficulty source", level=2)
    doc.add_paragraph(
        "StudentEnv intentionally uses a compressed five-topic chain for finite tabular-algorithm checks; it is not a strict subgraph of MainLearningEnv. The toy chain folds omitted concepts into the nearest included prerequisite: integer arithmetic follows whole-number addition, equations follow integer multiplication/division, and finding percents follows equations. The full 20-topic graph separately represents integer operations, order of operations, percent conversion, and Percent Of. Both curricula retain Finding Percents → Proportion. This is a small-MDP modeling choice, not a claim that omitted skills are unnecessary in a full course. The broad sequence is consistent with Common Core standards that connect ratio/rate reasoning to whole-number multiplication/division and use proportional relationships for multistep ratio and percent problems [7]; exact edges remain a design choice, not an empirical result."
    )
    doc.add_paragraph(
        "For every topic in both curricula, IRT difficulty b is computed from the matched calibrated BKT prior using b=(0.5-prior)*3. MainLearningEnv passes b to its hidden simulator and Knowledge Tracer, scaled by difficulty_scale. Per-skill learning, guessing, slipping, and forgetting parameters remain separate. StudentEnv's discrete transition kernel uses action difficulty and calibrated learning/forgetting rates; continuous IRT b does not change its tabular P/R model. BKT tracks latent skill knowledge from response sequences [1, 2, 4]; these citations motivate the model family, while the project's fitted values come from the stated ASSISTments split [3, 6]."
    )
    for p in list(doc.paragraphs):
        if p.text.startswith("[7] Common Core State Standards"):
            p._element.getparent().remove(p._element)
    ref6 = next(p for p in doc.paragraphs if p.text.startswith("[6] "))
    new_ref = doc.add_paragraph("[7] Common Core State Standards Initiative. (2010). Common Core State Standards for Mathematics, Grades 6–7. https://corestandards.org/wp-content/uploads/2023/09/ADA-Compliant-Math-Standards.pdf")
    ref6._p.addnext(new_ref._p)
    # Reset this generated sentence instead of appending repeatedly on each refresh.
    for p in doc.paragraphs:
        if p.text.startswith("Transitions are governed by a hidden student simulator implementing:"):
            p.text = ("Transitions are governed by a hidden student simulator implementing: "
                      "The BKT and student-modeling rationale follows foundational and individualized knowledge-tracing work [1, 2, 4].")
    doc.save(path)


def build_pdf(val, tune, cal):
    """Build a compact, two-page MDP sheet with every required table and diagram."""
    from reportlab.graphics.shapes import Drawing, Rect, String, Line
    path = ROOT / "reports/MDP_Specification_M1.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="DocTitle", parent=styles["Title"], alignment=TA_CENTER,
                              textColor=colors.HexColor("#17365D"), fontName="Helvetica-Bold", fontSize=15, leading=17, spaceAfter=3))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.2, leading=8.6, spaceAfter=2))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], textColor=colors.HexColor("#17365D"),
                              fontName="Helvetica-Bold", fontSize=10, leading=11, spaceBefore=4, spaceAfter=3))
    styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontName="Helvetica", fontSize=6.8, leading=8, spaceAfter=0))
    styles.add(ParagraphStyle(name="CellHead", parent=styles["Cell"], textColor=colors.white, fontName="Helvetica-Bold"))
    def para(text, style="Small"):
        return Paragraph(str(text), styles[style])
    def table(rows, widths, fontsize=6.8):
        data = [[Paragraph(str(v), styles["CellHead"] if ri == 0 else styles["Cell"])
                 for v in row] for ri, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
            ("GRID", (0,0), (-1,-1), .35, colors.grey),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("FONTSIZE", (0,0), (-1,-1), fontsize),
            ("LEADING", (0,0), (-1,-1), fontsize+1.2),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#EAF0F7")]),
            ("LEFTPADDING", (0,0), (-1,-1), 3), ("RIGHTPADDING", (0,0), (-1,-1), 3),
            ("TOPPADDING", (0,0), (-1,-1), 2), ("BOTTOMPADDING", (0,0), (-1,-1), 2),
        ]))
        return t
    story = [para("Adaptive Learning Path Recommendation - MDP Specification", "DocTitle"),
             para("Phase One | Member 1 | Proposal is the specification source; Task Distribution sets team deliverables."),
             para("1. Environment contract", "Section"),
             table([
                ["Environment", "State / observation", "Actions", "Use"],
                ["StudentEnv", "5 skills x 3 levels; 243 states; base-3; terminal=242", "15 = 5 topics x 3 difficulties", "Tabular Q-learning; exact P/R for DP and MC"],
                ["MainLearningEnv", "63 observable features; hidden true mastery (POMDP)", "80 = 20 topics x 4 activities", "Double DQN / MaskablePPO"],
             ], [1.05*inch, 2.15*inch, 1.55*inch, 2.05*inch]),
             para("2. MainLearningEnv POMDP specification", "Section"),
             table([
                ["Element", "Definition"],
                ["State / observation", "Hidden true topic mastery; observation has 63 features = 20 mastery estimates + 20 recent accuracies + 20 retention values + last activity, session step, frustration."],
                ["Action", "80 topic-activity pairs; a=4*k+activity for Lesson, Easy, Hard, Revision. action_masks() gates prerequisites."],
                ["Transition", "StudentSimulator uses profile-level population BKT-style learning/forgetting rates and IRT response emissions. KnowledgeTracer uses exact-name per-topic calibration for response likelihoods and belief transitions."],
                ["Reward", f"r=alpha*dmastery+beta*first_mastery-lambda*(minutes/10)-delta*challenge-eta*prereq; first mastery uses expected hidden score. Weights: alpha={tune['chosen_weights']['alpha']:g}, beta={tune['chosen_weights']['beta']:g}, lambda={tune['chosen_weights']['lam']:g}, delta={tune['chosen_weights']['delta']:g}, eta={tune['chosen_weights']['eta']:g}."],
                ["Episode end", "True mastery >=0.85 on every topic, or truncation at 60 steps."],
             ], [1.3*inch,5.8*inch],fontsize=6.6),
             para("3. StudentEnv state and action specification", "Section"),
             table([
                ["Element", "Definition", "Value / encoding"],
                ["State", "Five topic mastery digits l_k in {0,1,2}", "s = sum(l_k * 3^k); topic 0 is least significant"],
                ["State set", "All level combinations", "|S|=3^5=243; initial=0; terminal=242 (all High)"],
                ["Action", "Choose topic k and difficulty d", "a=3k+d; kin[0,4], din{Easy,Medium,Hard}; |A|=15"],
                ["Exact export", "P(s,a,s_next), R(s,a,s_next)", "Both arrays have shape (243,15,243); row probabilities sum to 1"],
             ], [0.85*inch, 3.2*inch, 2.75*inch]),
             para("4. Five-skill curriculum and prerequisite diagram", "Section")]
    from src.environment import TABULAR_CURRICULUM
    curricula=[]
    for topic in TABULAR_CURRICULUM.topics:
        prereq=", ".join(TABULAR_CURRICULUM.topics[j].name for j in topic.prerequisites) or "None"
        curricula.append([str(topic.topic_id), topic.name, prereq, topic.justification])
    story.append(table([["ID","ASSISTments skill","Prerequisite","Role"]]+curricula,
                       [.28*inch,1.65*inch,1.55*inch,3.32*inch],fontsize=6.4))
    drawing=Drawing(500,38)
    labels=["Addition\nwhole numbers","Integer\nx / /","<=2-step\nequations","Finding\npercents","Proportion"]
    for i,label in enumerate(labels):
        x=3+i*99
        drawing.add(Rect(x,5,88,28,rx=4,ry=4,fillColor=colors.HexColor("#EAF0F7"),strokeColor=colors.HexColor("#17365D")))
        parts=label.split("\n")
        for q,line in enumerate(parts): drawing.add(String(x+5,22-q*10,line,fontName="Helvetica",fontSize=6.5,fillColor=colors.HexColor("#17365D")))
        if i<4:
            drawing.add(Line(x+88,19,x+98,19,strokeColor=colors.HexColor("#17365D"),strokeWidth=1.2))
            drawing.add(Line(x+94,22,x+98,19,strokeColor=colors.HexColor("#17365D"),strokeWidth=1.2))
            drawing.add(Line(x+94,16,x+98,19,strokeColor=colors.HexColor("#17365D"),strokeWidth=1.2))
    story += [drawing, para("The compressed chain is a finite tabular teaching abstraction. It is not claimed to be an empirically validated prerequisite graph. The broad ratio/percent progression is represented in Common Core mathematics standards [7].", "Small"), PageBreak(),
              para("StudentEnv - Transition, reward, and validation specification", "DocTitle"),
              para("5. StudentEnv transition model", "Section"),
              table([
                ["Outcome component", "Probability / rule", "State effect"],
                ["Selected skill learning", "p_up=min(max_p, T_k * profile_scale * exp(-kappa*(d-ideal(l_k)-offset)^2) * prereq_factor)", "Selected topic rises one mastery level if l_k<2"],
                ["Prerequisite factor", "1 if every prerequisite level >= 1; else configured block factor (default 0.25)", "Changes p_up; unmet prerequisite also incurs reward penalty"],
                ["Forgetting", "Each other topic with level>=1 independently forgets with profile-scaled, skill-calibrated F_k", "That topic drops one level; selected skill is refreshed"],
                ["Joint transition", "Enumerate learning x independent forgetting outcomes; merge duplicate next states", "step() samples the same outcome list used by get_model()"],
                ["Terminal / horizon", "All topics High is absorbing with zero reward; horizon 40 truncates", "Terminal state 242; truncation is not terminal"],
             ], [1.15*inch,3.4*inch,2.55*inch],fontsize=6.5),
              para("6. StudentEnv reward model", "Section"),
              table([
                ["Term", "Default", "Application"],
                ["Level gain / loss", "+5 / -5 per level", "Learning progress; forgetting is penalized symmetrically"],
                ["Step cost", "-1", "Every nonterminal transition"],
                ["Difficulty mismatch", "-2", "Difficulty outside {ideal, ideal+1}"],
                ["Prerequisite violation", "-1", "Chosen skill has a prerequisite below Medium"],
                ["Completion", "+20", "Entering all-High terminal state; terminal self-loop reward=0"],
             ], [1.5*inch,1.2*inch,4.4*inch]),
              para("7. Verification evidence and current limits", "Section")]
    probes=val["E5_E6_probes"]
    pair=probes.get("paired_random_valid_minus_tutor",{}).get("return",{})
    e9=val["E9_tracer"]
    e9_arms=e9["results"]["zpd_tutor"]
    metrics=[
        ["Check", "Current independent-test result"],
        ["Exact model", f"{val['E7_lln']['n_samples']:,} sampled transitions; maximum |z|={val['E7_lln']['max_abs_z']:.3f}; step/get_model consistency asserted by tests."],
        ["Reward behavior", f"Tutor return={probes['zpd_tutor']['return']:.3f}; random-valid={probes['random_valid']['return']:.3f}; paired random-valid - tutor={pair.get('mean_random_valid_minus_tutor',float('nan')):.3f} +/- {pair.get('ci95_half_width',float('nan')):.3f} (95% CI half-width). Random-valid is a legitimate baseline, not a hacking probe."],
        ["Reward tuning", f"{tune['configs_total']} candidates on validation only; rank alignment={tune['chosen_alignment']:.3f}; designated exploit margin={tune['chosen_hacking_margin']:.3f}. This margin does not imply tutor beats every valid policy."],
        ["Knowledge Tracer", f"Tutor E9 test MAE/r: legacy zero={e9_arms['legacy_zero']['mae']:.3f}/{e9_arms['legacy_zero']['corr']:.3f}; validation-selected {e9['selected_initial_prior']:.2f}={e9_arms['validation_selected']['mae']:.3f}/{e9_arms['validation_selected']['corr']:.3f}. Fixed-action diagnostic is in validation_summary.json."],
    ]
    ablation=pd.read_csv(ROOT/"results/m1/reward_policy_ablation_summary.csv")
    old_t=ablation[(ablation.initial_prior==0.0)&(ablation["lambda"]==0.60)&(ablation.policy=="zpd_tutor")].iloc[0]
    old_r=ablation[(ablation.initial_prior==0.0)&(ablation["lambda"]==0.60)&(ablation.policy=="random_valid")].iloc[0]
    new_t=ablation[(ablation.initial_prior==0.55)&(ablation["lambda"]==0.15)&(ablation.policy=="zpd_tutor")].iloc[0]
    new_r=ablation[(ablation.initial_prior==0.55)&(ablation["lambda"]==0.15)&(ablation.policy=="random_valid")].iloc[0]
    story += [table(metrics,[1.3*inch,5.8*inch],fontsize=6.6),
              para(f"Validation-only 2x2 ablation: old prior/weight tutor vs random return={old_t.mean_return:.3f}/{old_r.mean_return:.3f}, true gain={old_t.mean_true_gain:.3f}/{old_r.mean_true_gain:.3f}; selected prior/weight returns={new_t.mean_return:.3f}/{new_r.mean_return:.3f}, true gain={new_t.mean_true_gain:.3f}/{new_r.mean_true_gain:.3f}. See figures/fig_reward_policy_ablation.png.", "Small"),
              para("Model rationale: BKT estimates latent skill mastery from response sequences [1, 2, 4]. The selected continuous-mastery initial prior was calibrated on validation simulations; it is distinct from the ASSISTments BKT P(L0) parameter. Calibration data and its held-out split are reported separately [3, 6].", "Small"),
              para("References", "Section"),
              para("[1] Corbett & Anderson (1994), Knowledge Tracing, User Modeling and User-Adapted Interaction. [2] Baker, Corbett & Aleven (2008), contextual slip/guess in BKT. [3] Feng, Heffernan & Koedinger (2009), ASSISTments system. [4] Yudelson, Koedinger & Gordon (2013), individualized BKT. [6] Badrinath, Wang & Pardos (2021), pyBKT, EDM, pp. 468-474. [7] Common Core State Standards for Mathematics (2010), Grades 6-7.", "Small")]
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica",7); canvas.setFillColor(colors.grey)
        canvas.drawString(.55*inch,.35*inch,"Member 1 - MDP specification | regenerated from current artifacts")
        canvas.drawRightString(7.95*inch,.35*inch,f"Page {doc.page}"); canvas.restoreState()
    SimpleDocTemplate(str(path),pagesize=letter,rightMargin=.55*inch,leftMargin=.55*inch,
        topMargin=.45*inch,bottomMargin=.55*inch,title="Member 1 MDP Specification").build(
        story,onFirstPage=footer,onLaterPages=footer)


if __name__ == "__main__":
    update_docx(*load_results())
    build_pdf(*load_results())
    print(ROOT / "reports/Environment_Report_M1.docx")
    print(ROOT / "reports/MDP_Specification_M1.pdf")
