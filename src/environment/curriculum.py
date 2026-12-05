"""Curricula and prerequisite graphs (DAGs).

Two curricula are defined, one per environment.  Both use the **exact skill
names** from the ASSISTments 2009 dataset so that calibrated per-skill BKT
parameters can be matched by name at runtime.

* ``MAIN_CURRICULUM``    20 skills from ASSISTments (Phase One Gymnasium env).
* ``TABULAR_CURRICULUM`` 5 skills from ASSISTments → 243-state StudentEnv.

IRT difficulties ``b_k`` are set from the calibrated BKT prior via
  b_k = (0.5 - prior_k) * 3
which maps a rare skill (prior→0) to a high difficulty and a well-known skill
(prior→1) to a low difficulty.  They are rescaled by ``difficulty_scale``
at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import load_per_skill_params


@dataclass(frozen=True)
class Topic:
    topic_id: int
    name: str
    prerequisites: Tuple[int, ...]
    difficulty: float            # IRT difficulty b_k (logits)
    justification: str           # why it sits here in the DAG
    progression: str             # expected learning progression


@dataclass
class Curriculum:
    """A set of topics with a prerequisite DAG."""

    name: str
    topics: List[Topic] = field(default_factory=list)

    # ------------------------------------------------------------------ basic
    @property
    def n_topics(self) -> int:
        return len(self.topics)

    @property
    def names(self) -> List[str]:
        return [t.name for t in self.topics]

    def prerequisites(self, topic_id: int) -> Tuple[int, ...]:
        return self.topics[topic_id].prerequisites

    def difficulties(self) -> List[float]:
        return [t.difficulty for t in self.topics]

    def edges(self) -> List[Tuple[int, int]]:
        """(prerequisite, topic) pairs."""
        return [(p, t.topic_id) for t in self.topics for p in t.prerequisites]

    def dependents(self, topic_id: int) -> List[int]:
        """Topics that list ``topic_id`` as a direct prerequisite."""
        return [t.topic_id for t in self.topics if topic_id in t.prerequisites]

    def roots(self) -> List[int]:
        return [t.topic_id for t in self.topics if not t.prerequisites]

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        """Raise ValueError if ids are not 0..N-1, references are dangling or a cycle exists."""
        for i, t in enumerate(self.topics):
            if t.topic_id != i:
                raise ValueError(f"topic ids must be 0..N-1 in order; got {t.topic_id} at {i}")
            for p in t.prerequisites:
                if not 0 <= p < self.n_topics:
                    raise ValueError(f"{t.name}: unknown prerequisite {p}")
                if p == i:
                    raise ValueError(f"{t.name} lists itself as a prerequisite")
        if not self.roots():
            raise ValueError("a DAG needs at least one topic without prerequisites")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> List[int]:
        """Kahn's algorithm. Raises ValueError if the graph has a cycle."""
        indeg = {t.topic_id: len(t.prerequisites) for t in self.topics}
        ready = sorted(k for k, d in indeg.items() if d == 0)
        order: List[int] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for child in self.dependents(node):
                indeg[child] -= 1
                if indeg[child] == 0:
                    ready.append(child)
                    ready.sort()
        if len(order) != self.n_topics:
            cyclic = sorted(set(range(self.n_topics)) - set(order))
            raise ValueError(f"prerequisite graph has a cycle among topics {cyclic}")
        return order

    def is_acyclic(self) -> bool:
        try:
            self.topological_order()
            return True
        except ValueError:
            return False

    def depth(self) -> Dict[int, int]:
        """Longest path from a root (used for plotting layers)."""
        d: Dict[int, int] = {}
        for k in self.topological_order():
            pre = self.prerequisites(k)
            d[k] = 0 if not pre else 1 + max(d[p] for p in pre)
        return d

    def ancestors(self, topic_id: int) -> List[int]:
        seen, stack = set(), list(self.prerequisites(topic_id))
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self.prerequisites(p))
        return sorted(seen)

    # ----------------------------------------------------------------- export
    def as_table(self) -> List[Dict[str, object]]:
        return [
            {
                "topic_id": t.topic_id,
                "name": t.name,
                "prerequisites": [self.topics[p].name for p in t.prerequisites],
                "prerequisite_ids": list(t.prerequisites),
                "difficulty": t.difficulty,
                "justification": t.justification,
                "progression": t.progression,
            }
            for t in self.topics
        ]


# Calibrated priors are the single source of truth for IRT item difficulties.
_PER_SKILL_PARAMS = load_per_skill_params()

def _calibrated_irt_difficulty(skill_name: str) -> float:
    try:
        prior = float(_PER_SKILL_PARAMS[skill_name]["prior"])
    except KeyError as exc:
        raise RuntimeError(
            f"Missing ASSISTments per-skill calibration row for curriculum topic {skill_name!r}"
        ) from exc
    if not 0.0 <= prior <= 1.0:
        raise RuntimeError(f"Invalid BKT prior for {skill_name!r}: {prior}")
    return (0.5 - prior) * 3.0


# ---------------------------------------------------------------------------
# 20-topic mathematics curriculum — ASSISTments 2009 skill names
# Prerequisite DAG designed around standard K-8 math progression.
# Every IRT difficulty is computed exactly as b=(0.5-BKT_prior)*3.
# ---------------------------------------------------------------------------
_MAIN = [
    # id  name                                    prereqs  justification                                       progression
    (0,  "Addition Whole Numbers",                (),      "Root: foundation of all arithmetic.",              "Add single- and multi-digit whole numbers."),
    (1,  "Subtraction Whole Numbers",             (0,),   "Inverse of addition; requires addition first.",     "Subtract and check with addition."),
    (2,  "Addition and Subtraction Integers",     (0,),   "Extends whole-number addition to negatives.",       "Add/subtract positive and negative integers."),
    (3,  "Multiplication and Division Integers",  (1, 2), "Requires addition and integer concepts.",           "Multiply/divide integers, signs."),
    (4,  "Addition and Subtraction Fractions",    (0,),   "Fractions build on whole-number understanding.",    "Common denominators, mixed numbers."),
    (5,  "Addition and Subtraction Positive Decimals", (0,), "Decimal place value extends whole numbers.",     "Align decimals, add/subtract."),
    (6,  "Order of Operations All",               (3,),    "PEMDAS/BODMAS requires all four operations.",       "Evaluate expressions respecting operator precedence."),
    (7,  "Exponents",                             (3,),   "Repeated multiplication; needs multiplication.",    "Evaluate powers, square/cube roots."),
    (8,  "Ordering Integers",                     (2,),   "Comparing integers requires integer arithmetic.",   "Place integers on a number line, compare."),
    (9,  "Ordering Fractions",                    (4,),   "Comparing fractions requires fraction arithmetic.", "Find common denominators to compare."),
    (10, "Ordering Positive Decimals",            (5,),   "Comparing decimals requires decimal arithmetic.",   "Align place values to compare."),
    (11, "Multiplication Fractions",              (4,),    "Fraction multiplication follows fraction addition.", "Multiply numerators and denominators."),
    (12, "Division Fractions",                    (11,),  "Fraction division requires fraction multiplication.","Invert and multiply."),
    (13, "Conversion of Fraction Decimals Percents",(9,10),"Conversion requires ordering both fractions and decimals.", "Convert among fractions, decimals, percents."),
    (14, "Absolute Value",                        (2,),   "Distance from zero; requires integer arithmetic.",  "Evaluate |x|, solve |x|=c."),
    (15, "Percent Of",                            (13,),  "Percent of a number requires percent conversion.",  "Compute p% of n."),
    (16, "Finding Percents",                      (15,),   "Finding the percent requires knowing percent of.",  "Given part and whole, find percent."),
    (17, "Equation Solving Two or Fewer Steps",   (6,),    "Solving equations uses order of operations.",       "One- and two-step linear equations."),
    (18, "Proportion",                            (16,),  "Proportions extend percent and ratio concepts.",    "Set up and solve a:b = c:d."),
    (19, "Unit Rate",                             (18,),  "Unit rate is a special proportion.",                "Find the rate per one unit."),
]

MAIN_CURRICULUM = Curriculum(
    name="ASSISTments 2009 Mathematics (20 skills)",
    topics=[Topic(i, n, tuple(p), _calibrated_irt_difficulty(n), j, g)
             for (i, n, p, j, g) in _MAIN],
)

# ---------------------------------------------------------------------------
# 5-topic curriculum of the tabular StudentEnv — exact ASSISTments skill names.
# This is an intentionally compressed toy chain, not an induced subgraph of the
# 20-skill curriculum: omitted skills are summarized by the nearest included
# prerequisite so the finite MDP remains small for tabular-algorithm checks.
# Proportion retains the shared Finding Percents -> Proportion relationship.
# ---------------------------------------------------------------------------
TABULAR_CURRICULUM = Curriculum(
    name="ASSISTments 5-skill chain (tabular StudentEnv)",
    topics=[
        Topic(0, "Addition Whole Numbers",               (),   _calibrated_irt_difficulty("Addition Whole Numbers"),
              "Root: no prerequisites; all toy topics start Low.",
              "Add single- and multi-digit whole numbers."),
        Topic(1, "Multiplication and Division Integers", (0,), _calibrated_irt_difficulty("Multiplication and Division Integers"),
              "Requires addition; extends to multiplication and division.",
              "Multiply/divide integers with correct signs."),
        Topic(2, "Equation Solving Two or Fewer Steps",  (1,),  _calibrated_irt_difficulty("Equation Solving Two or Fewer Steps"),
              "One- and two-step equations require all basic operations.",
              "Isolate the variable; check solution."),
        Topic(3, "Finding Percents",                     (2,),  _calibrated_irt_difficulty("Finding Percents"),
              "Percent problems extend equation-solving to ratio contexts.",
              "Given part and whole, find the percent."),
        Topic(4, "Proportion",                           (3,), _calibrated_irt_difficulty("Proportion"),
              "Proportions extend percent and ratio reasoning; this prerequisite matches the main curriculum.",
              "Set up and solve equivalent ratios a:b = c:d."),
    ],
)

for _c in (MAIN_CURRICULUM, TABULAR_CURRICULUM):
    _c.validate()


def plot_prerequisite_graph(curriculum: Curriculum, path: Optional[str] = None,
                            mastery: Optional[Sequence[float]] = None, ax=None):
    """Draw the DAG in layers (longest-path depth). Optionally colour by mastery.

    Uses matplotlib only (no networkx dependency). Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    depth = curriculum.depth()
    layers: Dict[int, List[int]] = {}
    for k, d in depth.items():
        layers.setdefault(d, []).append(k)
    pos: Dict[int, Tuple[float, float]] = {}
    for d, nodes in layers.items():
        nodes.sort()
        for i, k in enumerate(nodes):
            pos[k] = (d * 2.4, -(i - (len(nodes) - 1) / 2) * 1.25)

    own_fig = ax is None
    if own_fig:
        n_layers = len(layers)
        fig, ax = plt.subplots(figsize=(max(8, 2.6 * n_layers), 7 if curriculum.n_topics > 6 else 3.5))
    else:
        fig = ax.figure
    cmap = plt.get_cmap("RdYlGn")
    for (p, c) in curriculum.edges():
        ax.add_patch(FancyArrowPatch(pos[p], pos[c], arrowstyle="-|>", mutation_scale=12,
                                     color="#7a7a7a", lw=0.9, shrinkA=22, shrinkB=22,
                                     connectionstyle="arc3,rad=0.06"))
    for k, (x, y) in pos.items():
        colour = cmap(mastery[k]) if mastery is not None else "#dbe9f6"
        ax.scatter([x], [y], s=1500, c=[colour], edgecolors="#1f3b57", zorder=3)
        label = curriculum.topics[k].name.replace(" & ", " &\n")
        if len(label) > 14:
            words = label.split()
            mid = len(words) // 2
            label = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
        ax.text(x, y, f"{k}\n{label}", ha="center", va="center", fontsize=6.0, zorder=4)
    ax.set_title(f"Prerequisite DAG — {curriculum.name}" + (" (colour = mastery)" if mastery is not None else ""))
    ax.set_xlabel("Curriculum depth (longest prerequisite chain) →")
    ax.set_yticks([])
    ax.set_xticks([d * 2.4 for d in sorted(layers)])
    ax.set_xticklabels([str(d) for d in sorted(layers)])
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.0, max(ys) + 1.0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if own_fig:
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=150)
    return fig
