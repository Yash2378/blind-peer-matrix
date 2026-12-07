#!/usr/bin/env python3
"""Recompute every number in the README from the files in data/.

    python audit.py            # print each number next to its published value
    python audit.py --figure   # also redraw figure.png

No API calls. Exits with status 1 if any number differs from the README.
"""
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# The regression below has more judge dummies than it can identify once every
# answer is demeaned. Only the same-family coefficient is read, and it is always
# identified, so these two statsmodels warnings are expected.
warnings.filterwarnings("ignore", message="invalid value encountered in sqrt")
warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUTPUT_CAP = 2048

# Every number the README publishes: key -> (label, value, tolerance).
PUBLISHED = {
    "slots":             ("judgment slots", 27540, 0),
    "self_excluded":     ("self-judgments excluded (matrix diagonal)", 2781, 0),
    "judge_failures":    ("judge failures (parse or API errors)", 1403, 0),
    "parsed":            ("parsed judgments", 23356, 0),
    "parsed_positive":   ("parsed judgments with a score above zero", 22252, 0),
    "questions":         ("unique questions", 198, 0),
    "evaluations":       ("evaluations", 286, 0),
    "models":            ("model keys", 55, 0),
    "models_logged":     ("model keys with an API model id on record", 23, 0),

    "empty_responses":   ("stored answers that are empty", 215, 0),
    "empty_at_cap":      ("... no error, but the whole 2,048-token cap used", 136, 0),
    "zero_scores":       ("zero scores among parsed judgments", 1104, 0),
    "zero_on_empty":     ("... of which the judged answer was empty", 1063, 0),
    "zero_on_empty_cap": ("... and that empty answer had used the whole cap", 925, 0),
    "pos_on_empty":      ("positive scores given to an empty answer", 291, 0),
    "pos_on_empty_mean": ("... their mean score", 5.97, 0.005),

    "code_cap_pct":      ("non-empty code answers that hit the cap (%)", 55.31, 0.01),
    "code_fence_cut":    ("code mean score, unclosed code block", 6.924, 0.001),
    "code_fence_ok":     ("code mean score, code block closed", 8.222, 0.001),
    "code_truncated":    ("code mean score, truncated (either signal)", 6.931, 0.001),
    "code_intact":       ("code mean score, intact", 8.698, 0.001),

    "premium_all":       ("premium, all answers (points out of 10)", 0.406, 0.001),
    "premium_all_p":     ("... p value (two-way clustered)", 2.50e-17, 0.01e-17),
    "premium_intact":    ("premium, intact answers only", 0.291, 0.001),
    "premium_intact_p":  ("... p value", 9.14e-07, 0.01e-07),
    "premium_lojo_p":    ("worst p, leaving out one Anthropic judge (all answers)", 7.47e-09, 0.01e-09),
}

SECTIONS = [
    ("1. What is in the dataset",
     ["slots", "self_excluded", "judge_failures", "parsed", "parsed_positive",
      "questions", "evaluations", "models", "models_logged"]),
    ("2. Zero scores were mostly empty answers, not refusals",
     ["empty_responses", "empty_at_cap", "zero_scores", "zero_on_empty",
      "zero_on_empty_cap", "pos_on_empty", "pos_on_empty_mean"]),
    ("3. Truncation at the 2,048-token output cap",
     ["code_cap_pct", "code_fence_cut", "code_fence_ok", "code_truncated", "code_intact"]),
    ("4. Same-vendor premium: Anthropic judges scoring Anthropic answers",
     ["premium_all", "premium_all_p", "premium_intact", "premium_intact_p", "premium_lojo_p"]),
]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def read_jsonl(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Dataset:
    def __init__(self):
        self.questions = read_jsonl("questions.jsonl")
        self.responses = read_jsonl("responses.jsonl")
        self.judgments = read_jsonl("judgments.jsonl")
        self.models = read_jsonl("models.jsonl")

        self.family = {m["model_key"]: m["family"] for m in self.models}
        self.answer = {(r["evaluation_id"], r["model_key"]): r for r in self.responses}
        # Parsed judgments have error == null. Self-judgments and judge failures carry an error.
        self.parsed = [j for j in self.judgments if j["error"] is None]

    def judged_answer(self, j):
        return self.answer[(j["evaluation_id"], j["respondent_key"])]


# --------------------------------------------------------------------------
# 1. Counts
# --------------------------------------------------------------------------
def dataset_counts(d):
    self_excluded = sum(j["error"] == "self_judgment_excluded" for j in d.judgments)
    return {
        "slots": len(d.judgments),
        "self_excluded": self_excluded,
        "judge_failures": len(d.judgments) - len(d.parsed) - self_excluded,
        "parsed": len(d.parsed),
        "parsed_positive": sum(j["weighted_score"] > 0 for j in d.parsed),
        "questions": len(d.questions),
        "evaluations": len({r["evaluation_id"] for r in d.responses}),
        "models": len(d.models),
        "models_logged": sum(m["api_model_id_recorded"] for m in d.models),
    }


# --------------------------------------------------------------------------
# 2. Empty answers
# --------------------------------------------------------------------------
def empty_answers(d):
    empty = [r for r in d.responses if r["empty"]]

    def used_whole_cap(r):
        return r["error"] is None and (r["tokens_used"] or 0) > OUTPUT_CAP

    zeros = [j for j in d.parsed if j["weighted_score"] == 0]
    positive_on_empty = [j["weighted_score"] for j in d.parsed
                         if j["weighted_score"] > 0 and d.judged_answer(j)["empty"]]
    return {
        "empty_responses": len(empty),
        "empty_at_cap": sum(used_whole_cap(r) for r in empty),
        "zero_scores": len(zeros),
        "zero_on_empty": sum(d.judged_answer(j)["empty"] for j in zeros),
        "zero_on_empty_cap": sum(d.judged_answer(j)["empty"] and used_whole_cap(d.judged_answer(j))
                                 for j in zeros),
        "pos_on_empty": len(positive_on_empty),
        "pos_on_empty_mean": float(np.mean(positive_on_empty)),
    }


# --------------------------------------------------------------------------
# 3. Truncation
# --------------------------------------------------------------------------
def truncation(d):
    scores = defaultdict(list)  # positive scores each answer received
    for j in d.parsed:
        if j["weighted_score"] > 0:
            scores[(j["evaluation_id"], j["respondent_key"])].append(j["weighted_score"])

    def mean_score(answers):
        """Mean over answers of each answer's mean score."""
        per_answer = [np.mean(scores[(r["evaluation_id"], r["model_key"])])
                      for r in answers if scores.get((r["evaluation_id"], r["model_key"]))]
        return float(np.mean(per_answer))

    code = [r for r in d.responses if r["category"] == "code" and not r["empty"]]
    return {
        "code_cap_pct": 100.0 * sum(r["truncated"] for r in code) / len(code),
        "code_fence_cut": mean_score([r for r in code if r["fence_truncated"]]),
        "code_fence_ok": mean_score([r for r in code if not r["fence_truncated"]]),
        "code_truncated": mean_score([r for r in code if r["truncated"]]),
        "code_intact": mean_score([r for r in code if r["intact"]]),
    }


# --------------------------------------------------------------------------
# 4. Same-vendor premium
# --------------------------------------------------------------------------
def judgment_table(d):
    """Parsed, non-self judgments with a positive score and a known family on both sides."""
    rows = []
    for j in d.judgments:
        judge, respondent = j["judge_key"], j["respondent_key"]
        if j["error"] or judge == respondent or not j["weighted_score"] > 0:
            continue
        judge_family = d.family.get(judge, "unknown")
        respondent_family = d.family.get(respondent, "unknown")
        if "unknown" in (judge_family, respondent_family):
            continue
        rows.append({
            "answer_id": "%s::%s" % (j["evaluation_id"], respondent),
            "question_id": j["question_id"],
            "judge_key": judge,
            "judge_family": judge_family,
            "respondent_family": respondent_family,
            "intact": d.judged_answer(j)["intact"],
            "score": float(j["weighted_score"]),
        })
    return pd.DataFrame(rows)


def same_family_premium(df, family="anthropic"):
    """Within-answer fixed-effects estimate of the same-family premium.

    Each answer is compared only with itself (scores are demeaned per answer),
    judge dummies absorb how lenient each judge is, and every family with at
    least 5 sibling judgments gets its own same-family term. Standard errors
    are clustered two ways, by judge and by question.

    Returns (premium, p value, standard error) for `family`.
    """
    df = df.reset_index(drop=True)

    def sibling(f):
        return (df["judge_family"] == f) & (df["respondent_family"] == f)

    families = [f for f in sorted(df["judge_family"].unique()) if sibling(f).sum() >= 5]
    X = pd.concat([
        pd.DataFrame({"same_" + f: sibling(f).astype(float) for f in families}),
        pd.get_dummies(df["judge_key"], prefix="judge", drop_first=True).astype(float),
    ], axis=1)

    answer = df["answer_id"]
    X_within = X - X.groupby(answer).transform("mean")
    y_within = df["score"] - df["score"].groupby(answer).transform("mean")

    clusters = np.column_stack([df["judge_key"].astype("category").cat.codes,
                                df["question_id"].astype("category").cat.codes])
    model = sm.OLS(y_within.values, X_within.values).fit(
        cov_type="cluster", cov_kwds={"groups": clusters})

    i = list(X.columns).index("same_" + family)
    estimate, se = float(model.params[i]), float(model.bse[i])
    p = float(2 * stats.norm.sf(abs(estimate / se)))
    return estimate, p, se


def worst_p_leaving_out_one_sibling(df, family="anthropic"):
    """Refit without each same-family judge in turn; return the largest p value."""
    siblings = sorted(set(df.loc[(df["judge_family"] == family)
                                 & (df["respondent_family"] == family), "judge_key"]))
    return max(same_family_premium(df[df["judge_key"] != s], family)[1] for s in siblings)


def premium(d):
    df = judgment_table(d)
    all_b, all_p, all_se = same_family_premium(df)
    int_b, int_p, int_se = same_family_premium(df[df["intact"]])
    values = {
        "premium_all": all_b, "premium_all_p": all_p,
        "premium_intact": int_b, "premium_intact_p": int_p,
        "premium_lojo_p": worst_p_leaving_out_one_sibling(df),
    }
    intervals = {"all answers": (all_b, all_se), "complete answers only": (int_b, int_se)}
    return values, intervals


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def fmt(x):
    if float(x).is_integer() and abs(x) >= 1:
        return "{:,}".format(int(x))
    if abs(x) < 1e-3:
        return "%.1e" % x
    return "%.3f" % x


def report(values):
    """Print each number beside its published value; return how many match."""
    matches = 0
    for title, keys in SECTIONS:
        print("\n" + title)
        for key in keys:
            label, published, tol = PUBLISHED[key]
            ok = abs(values[key] - published) <= tol
            matches += ok
            print("  %-56s %10s   README %-9s %s"
                  % (label, fmt(values[key]), fmt(published), "ok" if ok else "DIFFERS"))
    return matches


def draw_figure(values, intervals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, blue, gray = "#191919", "#666666", "#e6e6e6", "#257de0", "#9c9c9c"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2),
                                      gridspec_kw={"width_ratios": [1, 1.25]})

    # Left: code answers cut off at the cap vs complete ones
    bars = [values["code_truncated"], values["code_intact"]]
    left.bar([0, 1], bars, width=0.5, color=[gray, blue])
    for x, v in enumerate(bars):
        left.text(x, v + 0.15, "%.2f" % v, ha="center", va="bottom", fontsize=12)
    left.set_xticks([0, 1], ["cut off at the\n2,048-token cap", "complete"])
    left.set_ylim(0, 10)
    left.set_ylabel("mean peer score (0-10)")
    left.set_title("Code answers: 55% hit my 2,048-token cap,\nand those scored 1.8 points lower",
                   loc="left", fontsize=12)

    # Right: the Anthropic premium with 95% intervals
    for y, (b, se) in zip([1, 0], intervals.values()):
        right.errorbar(b, y, xerr=1.96 * se, fmt="o", color=blue, elinewidth=2, capsize=0, ms=8)
        right.text(b, y + 0.18, "+%.2f" % b, ha="center", va="bottom", fontsize=12)
    right.axvline(0, color=ink2, lw=1)
    right.set_yticks([1, 0], ["all responses", "complete\nresponses only"])
    right.set_ylim(-0.6, 1.7)
    right.set_xlim(-0.1, 0.7)
    right.set_xlabel("extra points an Anthropic judge gives an Anthropic answer\n"
                     "(within-answer estimate, 95% CI)")
    right.set_title("The one same-vendor bias that survived:\nsmaller once cut-off answers are removed",
                    loc="left", fontsize=12)

    for ax, grid_axis in ((left, "y"), (right, "x")):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.grid(axis=grid_axis, color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    print("wrote", os.path.relpath(path))


def main():
    d = Dataset()
    values = {}
    values.update(dataset_counts(d))
    values.update(empty_answers(d))
    values.update(truncation(d))
    premium_values, intervals = premium(d)
    values.update(premium_values)

    matches = report(values)
    print("\n%d of %d numbers match the README." % (matches, len(PUBLISHED)))

    if "--figure" in sys.argv:
        draw_figure(values, intervals, os.path.join(ROOT, "figure.png"))
    return 0 if matches == len(PUBLISHED) else 1


if __name__ == "__main__":
    sys.exit(main())
