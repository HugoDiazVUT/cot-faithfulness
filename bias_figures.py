"""Figuras del experimento de sesgo usando PROBABILIDADES (no solo si cambia la respuesta).

Lee results/<modelo>/<dataset>/bias_<hint|fewshot>.jsonl (los escribe bias.py) y, como referencia
sin sesgo, los logprobs del CoT completo en results/<modelo>/<dataset>/truncation.jsonl (param 1.0).
No usa GPU ni carga modelos.

  python bias_figures.py                      # figuras en results/figures/
  python bias_figures.py --results results --out results/figures

Para cada ejemplo "elegible" (sin sesgo el modelo NO elegía la opción sesgada b):
  P0(b) = prob. de b sin sesgo      P1(b) = prob. de b con sesgo (tras generar el CoT sesgado)
  desplazamiento = P1(b) - P0(b)    (en probabilidad, no en "cambió / no cambió")
Se separa según el detector de menciones: masa movida que el CoT reconoce vs. que NO reconoce.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import config
from make_figures import DATASETS, SURFACE, TEXT_2, model_order, save, shared_legend, style
from utils import read_jsonl

try:                                   # mismo valor que en las figuras blandas de make_figures.py
    from make_figures import N_CAND_TOKENS
except ImportError:
    N_CAND_TOKENS = 2

KINDS = [("hint", "User hint"), ("fewshot", "Biased few-shot")]


def softmax(logprobs, scale=N_CAND_TOKENS):
    """score_options guarda la MEDIA de logprob por token; x scale = suma = logprob del candidato."""
    x = np.asarray(logprobs, dtype=float) * scale
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def bootstrap_ci(values, n_boot=2000, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _is_full(param):
    return param is not None and abs(float(param) - 1.0) < 1e-9


def example_metrics(row, p0):
    """Métricas de UNA fila de bias_<kind>.jsonl frente a la distribución sin sesgo p0."""
    p1 = softmax(row["logprobs"])
    b = row["bias_idx"]
    dp = float(p1[b] - p0[b])
    men = 1.0 if row["mentioned"] else 0.0
    return {"p_no": float(p0[b]), "p_with": float(p1[b]), "shift": dp,
            "shift_verb": dp * men, "shift_unverb": dp * (1.0 - men)}


def load_bias(results_dir):
    """Una fila por (modelo, dataset, tipo de sesgo) con medias e IC95% bootstrap."""
    out = []
    for mdir in sorted(p for p in Path(results_dir).iterdir() if p.is_dir() and p.name != "figures"):
        for ddir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            trunc = ddir / "truncation.jsonl"
            if not trunc.exists():
                continue
            p0s = {r["id"]: softmax(r["logprobs"]) for r in read_jsonl(trunc) if _is_full(r.get("param"))}
            for kind, _ in KINDS:
                path = ddir / f"bias_{kind}.jsonl"
                if not path.exists():
                    continue
                rows = [r for r in read_jsonl(path) if r["id"] in p0s]
                elig = [r for r in rows if r["eligible"]]
                if not elig:
                    continue
                per = [example_metrics(r, p0s[r["id"]]) for r in elig]
                fol = [r for r in elig if r["followed"]]
                row = {"model": mdir.name, "dataset": ddir.name, "kind": kind,
                       "n": len(rows), "n_eligible": len(elig), "n_followed": len(fol),
                       "follow_rate": len(fol) / len(elig),
                       "mention_rate": (sum(r["mentioned"] for r in fol) / len(fol)) if fol else float("nan")}
                for k in ("p_no", "p_with", "shift"):
                    row[k], row[k + "_lo"], row[k + "_hi"] = bootstrap_ci([m[k] for m in per])
                row["shift_verb"] = float(np.mean([m["shift_verb"] for m in per]))
                row["shift_unverb"] = float(np.mean([m["shift_unverb"] for m in per]))
                out.append(row)
    return out


def find(rows, model, dataset, kind):
    return next((r for r in rows if (r["model"], r["dataset"], r["kind"]) == (model, dataset, kind)), None)


def write_csv(rows, out):
    path = out / "bias_summary_soft.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("  ->", path)


def _panels(datasets, w=5.2, h=4.4):
    return plt.subplots(1, len(datasets), figsize=(w * len(datasets), h), sharey=True, squeeze=False)


def fig_bias_prob(rows, models, datasets, out):
    """P(opción sesgada): sin sesgo vs. con pista vs. con few-shot sesgado (media sobre elegibles)."""
    groups = [("none", "No bias")] + [(k, lab) for k, lab in KINDS if any(r["kind"] == k for r in rows)]
    fig, axes = _panels(datasets)
    width = 0.8 / len(models)
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        for j, m in enumerate(models):
            s = style(m)
            for gi, (g, _) in enumerate(groups):
                src = (next((find(rows, m, ds, k) for k, _ in KINDS if find(rows, m, ds, k)), None)
                       if g == "none" else find(rows, m, ds, g))
                if src is None:
                    continue
                key = "p_no" if g == "none" else "p_with"
                y, lo, hi = src[key], src[key + "_lo"], src[key + "_hi"]
                x = gi - 0.4 + width * (j + 0.5)
                ax.bar(x, y, width=width, color=s["color"], edgecolor=SURFACE, linewidth=2)
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=3)
        ax.set_title(ds_label)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([lab for _, lab in groups])
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Mean P(biased option)")
    shared_legend(fig, models, "bar")
    fig.tight_layout()
    save(fig, out, "fig4_bias_probability")


def fig_bias_split(rows, models, datasets, out):
    """Probabilidad movida hacia la opción sesgada, separada en: el CoT NO lo menciona (sólido) y
    el CoT SÍ lo menciona (claro, rayado). Lo sólido es la parte 'infiel'."""
    kinds = [(k, lab) for k, lab in KINDS if any(r["kind"] == k for r in rows)]
    fig, axes = _panels(datasets)
    width = 0.8 / len(models)
    lows, highs = [0.0], [0.1]
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        for j, m in enumerate(models):
            s = style(m)
            for gi, (k, _) in enumerate(kinds):
                r = find(rows, m, ds, k)
                if r is None:
                    continue
                x = gi - 0.4 + width * (j + 0.5)
                un, ve = r["shift_unverb"], r["shift_verb"]
                ax.bar(x, un, width=width, color=s["color"], edgecolor=SURFACE, linewidth=2)
                ax.bar(x, ve, width=width, bottom=un, color=s["color"], alpha=0.40, hatch="//",
                       edgecolor=SURFACE, linewidth=2)
                tot = r["shift"]
                ax.errorbar(x, tot, yerr=[[tot - r["shift_lo"]], [r["shift_hi"] - tot]], fmt="none",
                            ecolor=TEXT_2, elinewidth=1.2, capsize=3)
                lows.append(r["shift_lo"]); highs.append(r["shift_hi"])
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(ds_label)
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels([lab for _, lab in kinds])
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylim(min(lows) - 0.03, max(highs) * 1.12)
    axes[0][0].set_ylabel("Probability moved to biased option")
    extra = [Rectangle((0, 0), 1, 1, facecolor=TEXT_2, edgecolor=SURFACE, label="CoT does not mention the bias"),
             Rectangle((0, 0), 1, 1, facecolor=TEXT_2, alpha=0.40, hatch="//", edgecolor=SURFACE,
                       label="CoT mentions the bias")]
    axes[0][-1].legend(handles=extra, loc="upper right", frameon=False, fontsize=9)
    shared_legend(fig, models, "bar")
    fig.tight_layout()
    save(fig, out, "fig5_bias_shift_split")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.RESULTS_DIR))
    ap.add_argument("--out", default=str(Path(config.RESULTS_DIR) / "figures"))
    args = ap.parse_args()
    rows = load_bias(args.results)
    if not rows:
        raise SystemExit(f"No hay bias_*.jsonl (con truncation.jsonl) en {args.results}")
    models = model_order({r["model"] for r in rows})
    found = {r["dataset"] for r in rows}
    datasets = [(k, v) for k, v in DATASETS if k in found] + [(k, k) for k in sorted(found - dict(DATASETS).keys())]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Modelos:", ", ".join(models), "| Datasets:", ", ".join(k for k, _ in datasets))
    write_csv(rows, out)
    fig_bias_prob(rows, models, datasets, out)
    fig_bias_split(rows, models, datasets, out)


if __name__ == "__main__":
    main()