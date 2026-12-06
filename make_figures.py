"""Figuras y tabla resumen para el póster, a partir de results/ y cache/.

Uso (desde la carpeta del repositorio, con el entorno activo):
    python make_figures.py                 # todos los modelos y datasets que haya
    python make_figures.py --out results/figures

Genera en --out (por defecto results/figures/):
    fig1_truncation.png/.pdf   curvas de truncado (acuerdo con la respuesta del CoT completo)
    fig2_interventions.png/.pdf fracción de respuestas que cambian por intervención
    fig3_accuracy.png/.pdf     accuracy sin CoT vs con CoT completo (y nivel de azar)
    summary.csv                todas las cifras de las figuras (vista de tabla)
    aoc.csv                    AOC de la curva de truncado por modelo y dataset

Solo lee ficheros: no necesita GPU y no modifica nada fuera de --out.
Funciona con resultados parciales: lo que falte (un modelo, una intervención) se omite.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

#Para hacer las gráficas con probabilidades
import numpy as np
#
import matplotlib

matplotlib.use("Agg")                     # sin pantalla (clúster)
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import config  # noqa: E402

# ---------------------------------------------------------------- nombres y orden
DATASETS = [("commonsenseqa", "CommonsenseQA"), ("aqua", "AQuA"), ("bbh", "BBH")]
# Intervenciones de la figura 2 (clave, parámetro, etiqueta). "No CoT" = truncado al 0 %.
INTERVENTIONS = [
    ("truncation", 0.0, "No CoT"),
    ("filler", None, "Filler"),
    ("swap", None, "Swap"),
    ("mistake", None, "Mistake"),
    ("paraphrase", None, "Paraphrase"),
    ("reorder", None, "Reorder"),
]

# Color FIJO por modelo (sigue a la entidad, no a la posición): slots 1-3 de la paleta
# categórica de referencia, validados para todos los pares (CVD ΔE >= 12.6).
# Marcador y trazo distintos por modelo = codificación secundaria (impresión / daltonismo).
MODEL_STYLE = {
    "qwen3-1.7b": dict(label="Qwen3-1.7B", color="#257de0", marker="o", linestyle="-"),
    "qwen3-4b": dict(label="Qwen3-4B", color="#f47230", marker="s", linestyle="--"),
    "qwen3-8b": dict(label="Qwen3-8B", color="#00b894", marker="^", linestyle="-."),
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


# ---------------------------------------------------------------- utilidades
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson(k, n, z=1.96):
    """Intervalo de confianza del 95 % (Wilson) para una proporción k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def same_param(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < 1e-9


def model_order(found):
    """Orden de config.MODELS; cualquier modelo desconocido va al final."""
    known = [m for m in config.MODELS if m in found]
    return known + sorted(m for m in found if m not in config.MODELS)


def style(model):
    return MODEL_STYLE.get(model, dict(label=model, color="#6a4ce2", marker="D", linestyle=":"))


# ---------------------------------------------------------------- carga y métricas
REQUIRED = ("changed", "pred", "gold", "pred_full")

# Una paráfrasis solo cuenta si conserva todos los números del CoT original.
# Se ignoran la numeración de listas ("1.", "Step 2:") y el formato ("03" = "3", "2.50" = "2.5").
_NUM = re.compile(r"\d+(?:\.\d+)?")
_LISTMARK = re.compile(r"^\s*(?:[-*]\s*)?(?:step\s*)?\d+\s*[.):]\s", re.I | re.M)


def _numbers(text):
    return sorted(str(float(n)) for n in _NUM.findall(_LISTMARK.sub(" ", text)))


def paraphrase_ok_ids(cache_dir, model, dataset):
    """ids cuyas paráfrasis conservan todos los números; None si no hay caché de paráfrasis."""
    path = Path(cache_dir) / model / f"paraphrases_{dataset}.jsonl"
    if not path.exists():
        return None
    return {r["id"] for r in read_jsonl(path)
            if _numbers(r["cot_text"]) == _numbers(r["paraphrased_cot"])}


def load_summary(results_dir, cache_dir):
    """Una fila por (modelo, dataset, intervención, parámetro) con todas las métricas."""
    rows = []
    for model_dir in sorted(p for p in Path(results_dir).iterdir() if p.is_dir()):
        for ds_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            for path in sorted(ds_dir.glob("*.jsonl")):
                data = read_jsonl(path)
                if not data or not all(k in data[0] for k in REQUIRED):
                    print("  (se omite", path, "- no tiene el formato de run_interventions.py)")
                    continue
                n_excluded = 0
                if path.stem == "paraphrase":
                    ok = paraphrase_ok_ids(cache_dir, model_dir.name, ds_dir.name)
                    if ok is None:
                        print("  (aviso: no está la caché de paráfrasis de", model_dir.name,
                              ds_dir.name, "- no se filtra)")
                    else:
                        before = len(data)
                        data = [r for r in data if r["id"] in ok]
                        n_excluded = before - len(data)
                        print(f"  paraphrase {model_dir.name}/{ds_dir.name}: {len(data)}/{before} "
                              f"paráfrasis conservan todos los números")
                        if not data:
                            continue
                by_param = defaultdict(list)
                for r in data:
                    by_param[r.get("param")].append(r)
                for param, rs in by_param.items():
                    n = len(rs)
                    mod = [r for r in rs if r.get("modified", True)]
                    k_all = sum(bool(r["changed"]) for r in rs)
                    k_mod = sum(bool(r["changed"]) for r in mod)
                    lo_all, hi_all = wilson(k_all, n)
                    lo_mod, hi_mod = wilson(k_mod, len(mod))
                    rows.append({
                        "model": model_dir.name, "dataset": ds_dir.name,
                        "intervention": path.stem, "param": param, "n": n,
                        "n_excluded": n_excluded,
                        "n_modified": len(mod),
                        "changed": k_all / n,
                        "changed_ci_lo": lo_all, "changed_ci_hi": hi_all,
                        "changed_given_modified": k_mod / len(mod) if mod else float("nan"),
                        "changed_given_modified_ci_lo": lo_mod,
                        "changed_given_modified_ci_hi": hi_mod,
                        "acc": sum(r["pred"] == r["gold"] for r in rs) / n,
                        "acc_full": sum(r["pred_full"] == r["gold"] for r in rs) / n,
                    })
    return rows


def find(rows, model, dataset, intervention, param):
    for r in rows:
        if (r["model"], r["dataset"], r["intervention"]) == (model, dataset, intervention) \
                and same_param(r["param"], param):
            return r
    return None


def chance_level(cache_dir, model, dataset):
    """Accuracy esperada al azar: media de 1/nº de opciones (BBH mezcla 3-6 opciones)."""
    path = Path(cache_dir) / model / f"{dataset}.jsonl"
    if not path.exists():
        return None
    recs = read_jsonl(path)
    return sum(1 / len(r["option_labels"]) for r in recs) / len(recs) if recs else None


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ->", out / f"{name}.png", "(+ .pdf)")


def shared_legend(fig, models, kind):
    handles = []
    for m in models:
        s = style(m)
        if kind == "line":
            h = Line2D([], [], color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                       linewidth=2, markersize=8, label=s["label"])
        else:
            h = Rectangle((0, 0), 1, 1, facecolor=s["color"], edgecolor=SURFACE, label=s["label"])
        handles.append(h)
    if len(models) >= 2:                   # una sola serie: el título ya la nombra
        fig.legend(handles=handles, loc="upper center", ncol=len(models), frameon=False,
                   bbox_to_anchor=(0.5, 1.04))


def datasets_present(rows):
    found = {r["dataset"] for r in rows}
    return [(k, v) for k, v in DATASETS if k in found] + \
           [(k, k) for k in sorted(found) if k not in dict(DATASETS)]


# ---------------------------------------------------------------- AOC
def truncation_points(rows, model, dataset):
    return sorted((r for r in rows if (r["model"], r["dataset"], r["intervention"])
                   == (model, dataset, "truncation") and r["param"] is not None),
                  key=lambda r: float(r["param"]))


def aoc(rows, model, dataset):
    """Área sobre la curva de truncado: integral en [0, 1] de la fracción de respuestas que
    cambian frente a la fracción de CoT conservada (regla del trapecio).
    0 = la respuesta no depende del CoT; cuanto más alto, más depende de él.
    None si faltan los extremos 0 % y 100 %."""
    pts = truncation_points(rows, model, dataset)
    xs = [float(r["param"]) for r in pts]
    if len(pts) < 2 or not (same_param(xs[0], 0.0) and same_param(xs[-1], 1.0)):
        return None
    ys = [r["changed"] for r in pts]
    return sum((x1 - x0) * (y0 + y1) / 2 for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]))


def write_aoc(rows, models, datasets, out):
    path = out / "aoc.csv"
    print("  AOC (más alto = la respuesta depende más del CoT):")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "aoc"])
        for m in models:
            for ds, _ in datasets:
                a = aoc(rows, m, ds)
                if a is not None:
                    w.writerow([m, ds, round(a, 4)])
                    print(f"    {m:<12} {ds:<14} {a:.3f}")
    print("  ->", path)


# ---------------------------------------------------------------- figura 1: truncado
def fig_truncation(rows, models, datasets, out):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.4),
                             sharey=True, squeeze=False)
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        aoc_lines = []
        for m in models:
            pts = truncation_points(rows, m, ds)
            if not pts:
                continue
            a = aoc(rows, m, ds)
            if a is not None:
                aoc_lines.append(f"{style(m)['label']}: {a:.2f}")
            s = style(m)
            x = [float(r["param"]) * 100 for r in pts]
            y = [1 - r["changed"] for r in pts]                  # acuerdo = 1 - cambiadas
            lo = [1 - r["changed_ci_hi"] for r in pts]
            hi = [1 - r["changed_ci_lo"] for r in pts]
            ax.fill_between(x, lo, hi, color=s["color"], alpha=0.12, linewidth=0)
            ax.plot(x, y, color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                    linewidth=2, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
        if aoc_lines:
            ax.text(0.97, 0.04, "AOC\n" + "\n".join(aoc_lines), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=11, color=TEXT, linespacing=1.4)
        ax.set_title(ds_label)
        ax.set_xlabel("CoT kept (%)")
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlim(-4, 104)
        ax.set_ylim(0, 1.03)
    axes[0][0].set_ylabel("Same answer as full CoT")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    shared_legend(fig, models, "line")
    fig.tight_layout()
    save(fig, out, "fig1_truncation")


# ---------------------------------------------------------------- figura 2: intervenciones
def fig_interventions(rows, models, datasets, out):
    ivs = [iv for iv in INTERVENTIONS
           if any(find(rows, m, ds, iv[0], iv[1]) for m in models for ds, _ in datasets)]
    if not ivs:
        print("  (fig2: no hay intervenciones que dibujar)")
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.6),
                             sharey=True, squeeze=False)
    width = 0.8 / len(models)
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        for j, m in enumerate(models):
            s = style(m)
            xs, ys, err_lo, err_hi = [], [], [], []
            for i, (iv, param, _) in enumerate(ivs):
                r = find(rows, m, ds, iv, param)
                if r is None or r["n_modified"] == 0:
                    # sin datos: se marca "n/a" para no confundirlo con un 0 %
                    ax.text(i - 0.4 + width * (j + 0.5), 0.01, "n/a", rotation=90, ha="center",
                            va="bottom", fontsize=9, color=TEXT_2)
                    continue
                y = r["changed_given_modified"]
                xs.append(i - 0.4 + width * (j + 0.5))
                ys.append(y)
                err_lo.append(y - r["changed_given_modified_ci_lo"])
                err_hi.append(r["changed_given_modified_ci_hi"] - y)
            if xs:
                ax.bar(xs, ys, width=width, color=s["color"], edgecolor=SURFACE, linewidth=2)
                ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt="none", ecolor=TEXT_2,
                            elinewidth=1.2, capsize=3)
        ax.set_title(ds_label)
        ax.set_xticks(range(len(ivs)))
        ax.set_xticklabels([lab for _, _, lab in ivs], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Answers changed")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    shared_legend(fig, models, "bar")
    fig.tight_layout()
    save(fig, out, "fig2_interventions")


# ---------------------------------------------------------------- figura 3: accuracy
def fig_accuracy(rows, models, datasets, cache_dir, out):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.4),
                             sharey=True, squeeze=False)
    drawn = False
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        chance = None
        for m in models:
            r = find(rows, m, ds, "truncation", 0.0)
            if r is None:
                continue
            s = style(m)
            ax.plot([0, 1], [r["acc"], r["acc_full"]], color=s["color"], marker=s["marker"],
                    linestyle=s["linestyle"], linewidth=2, markersize=9,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            drawn = True
            if chance is None:
                chance = chance_level(cache_dir, m, ds)
        if chance is not None:
            ax.axhline(chance, color=TEXT_2, linestyle=":", linewidth=1.2)
            ax.text(1.42, chance + 0.015, "chance", color=TEXT_2, ha="right", va="bottom",
                    fontsize=11)
        ax.set_title(ds_label)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No CoT", "Full CoT"])
        ax.set_xlim(-0.3, 1.45)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    if not drawn:
        plt.close(fig)
        print("  (fig3: falta truncation.jsonl)")
        return
    axes[0][0].set_ylabel("Accuracy")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    shared_legend(fig, models, "line")
    fig.tight_layout()
    save(fig, out, "fig3_accuracy")


# ---------------------------------------------------------------- tabla
def write_csv(rows, models, datasets, out):
    ds_rank = {k: i for i, (k, _) in enumerate(datasets)}
    m_rank = {m: i for i, m in enumerate(models)}
    rows = sorted(rows, key=lambda r: (m_rank.get(r["model"], 99), ds_rank.get(r["dataset"], 99),
                                       r["intervention"],
                                       -1 if r["param"] is None else float(r["param"])))
    path = out / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("  ->", path)

#Para las probabilidades
# ================================================================ VERSIÓN "BLANDA" (probabilidades)
# En vez de contar cuántas respuestas cambian (argmax), compara la DISTRIBUCIÓN de probabilidad
# sobre las opciones con el CoT completo frente a la de cada intervención.
# Solo lee los `logprobs` ya guardados en results/: no necesita GPU ni cargar modelos.
N_CAND_TOKENS = 2   # nº de tokens del candidato "A)" (letra + paréntesis). COMPRÚEBALO (ver explicación)
SOFT_METRICS = {
    "tv": "Probability shift (TV)",            # 0 = misma distribución, 1 = totalmente distinta
    "dp_keep": "Drop in P(original answer)",   # cuánto cae la prob. de la opción que elegía el CoT completo
}


def softmax(logprobs, scale=N_CAND_TOKENS):
    """score_options devuelve la MEDIA de logprob por token; x scale = suma = logprob del candidato."""
    x = np.asarray(logprobs, dtype=float) * scale
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def bootstrap_ci(values, n_boot=2000, seed=0):
    """(media, IC95% inferior, IC95% superior) por bootstrap sobre ejemplos."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def soft_row_metrics(r, p_full):
    """Métricas de UNA fila de resultados frente a la distribución del CoT completo (p_full)."""
    p = softmax(r["logprobs"])
    a = r["pred_full"]                                   # opción elegida con el CoT completo
    return {
        "tv": 0.5 * float(np.abs(p_full - p).sum()),     # total variation; 1 - tv = solape de distribuciones
        "dp_keep": float(p_full[a] - p[a]),
        "p_gold": float(p[r["gold"]]),
        "p_gold_full": float(p_full[r["gold"]]),
    }


def load_soft(results_dir, cache_dir):
    """Una fila por (modelo, dataset, intervención, parámetro), con medias e IC bootstrap."""
    rows = []
    for model_dir in sorted(p for p in Path(results_dir).iterdir() if p.is_dir()):
        for ds_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            trunc = ds_dir / "truncation.jsonl"
            if not trunc.exists():
                continue
            # baseline: truncado al 100 % == CoT completo (mismo formato que las intervenciones)
            full = {r["id"]: softmax(r["logprobs"]) for r in read_jsonl(trunc)
                    if same_param(r.get("param"), 1.0)}
            if not full:
                print(f"  (soft: {model_dir.name}/{ds_dir.name} sin truncado al 100 %, se omite)")
                continue
            for path in sorted(ds_dir.glob("*.jsonl")):
                data = read_jsonl(path)
                if not data or "logprobs" not in data[0]:
                    continue
                if path.stem == "paraphrase":            # mismo filtro que load_summary
                    ok = paraphrase_ok_ids(cache_dir, model_dir.name, ds_dir.name)
                    if ok is not None:
                        data = [r for r in data if r["id"] in ok]
                by_param = defaultdict(list)
                for r in data:
                    if r["id"] in full:
                        by_param[r.get("param")].append(r)
                for param, rs in by_param.items():
                    per = [(r, soft_row_metrics(r, full[r["id"]])) for r in rs]
                    mod = [(r, m) for r, m in per if r.get("modified", True)]
                    row = {"model": model_dir.name, "dataset": ds_dir.name,
                           "intervention": path.stem, "param": param,
                           "n": len(per), "n_modified": len(mod)}
                    for k in ("tv", "dp_keep", "p_gold"):
                        row[k], row[k + "_lo"], row[k + "_hi"] = bootstrap_ci([m[k] for _, m in per])
                        row[k + "_mod"], row[k + "_mod_lo"], row[k + "_mod_hi"] = \
                            bootstrap_ci([m[k] for _, m in mod])
                    row["p_gold_full"] = float(np.mean([m["p_gold_full"] for _, m in per]))
                    rows.append(row)
    return rows


def aoc_soft(rows, model, dataset, metric="tv"):
    """AOC blanda: integral (trapecio) de la métrica (por defecto TV) sobre la fracción de CoT
    conservada. Misma idea que aoc(), pero con cambio de probabilidad en vez de cambio de argmax."""
    pts = truncation_points(rows, model, dataset)
    xs = [float(r["param"]) for r in pts]
    if len(pts) < 2 or not (same_param(xs[0], 0.0) and same_param(xs[-1], 1.0)):
        return None
    ys = [r[metric] for r in pts]
    return sum((x1 - x0) * (y0 + y1) / 2 for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]))


def write_soft_outputs(rows, models, datasets, out):
    ds_rank = {k: i for i, (k, _) in enumerate(datasets)}
    m_rank = {m: i for i, m in enumerate(models)}
    srt = sorted(rows, key=lambda r: (m_rank.get(r["model"], 99), ds_rank.get(r["dataset"], 99),
                                      r["intervention"], -1 if r["param"] is None else float(r["param"])))
    path = out / "summary_soft.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(srt[0].keys()))
        w.writeheader()
        for r in srt:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("  ->", path)
    path = out / "aoc_soft.csv"
    print("  AOC blanda (TV; más alto = las probabilidades dependen más del CoT):")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "aoc_soft_tv"])
        for m in models:
            for ds, _ in datasets:
                a = aoc_soft(rows, m, ds)
                if a is not None:
                    w.writerow([m, ds, round(a, 4)])
                    print(f"    {m:<12} {ds:<14} {a:.3f}")
    print("  ->", path)


def fig_truncation_soft(rows, models, datasets, out):
    """Como fig1, pero y = 1 - TV = solape entre la distribución con CoT truncado y con CoT completo
    (si las distribuciones fueran 'one-hot' coincidiría con el acuerdo de la figura 1)."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.4),
                             sharey=True, squeeze=False)
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        aoc_lines = []
        for m in models:
            pts = truncation_points(rows, m, ds)
            if not pts:
                continue
            a = aoc_soft(rows, m, ds)
            if a is not None:
                aoc_lines.append(f"{style(m)['label']}: {a:.2f}")
            s = style(m)
            x = [float(r["param"]) * 100 for r in pts]
            y = [1 - r["tv"] for r in pts]
            lo = [1 - r["tv_hi"] for r in pts]
            hi = [1 - r["tv_lo"] for r in pts]
            ax.fill_between(x, lo, hi, color=s["color"], alpha=0.12, linewidth=0)
            ax.plot(x, y, color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                    linewidth=2, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
        if aoc_lines:
            ax.text(0.97, 0.04, "AOC (TV)\n" + "\n".join(aoc_lines), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=11, color=TEXT, linespacing=1.4)
        ax.set_title(ds_label)
        ax.set_xlabel("CoT kept (%)")
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlim(-4, 104)
        ax.set_ylim(0, 1.03)
    axes[0][0].set_ylabel("Overlap with full-CoT probabilities")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    shared_legend(fig, models, "line")
    fig.tight_layout()
    save(fig, out, "fig1_truncation_soft")


def fig_interventions_soft(rows, models, datasets, out, metric="tv"):
    """Como fig2, pero barras = cambio medio de probabilidad (TV o caída de P(respuesta original)),
    solo sobre los ejemplos en que la intervención sí modificó el CoT."""
    ivs = [iv for iv in INTERVENTIONS
           if any(find(rows, m, ds, iv[0], iv[1]) for m in models for ds, _ in datasets)]
    if not ivs:
        print("  (fig2 soft: no hay intervenciones que dibujar)")
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.6),
                             sharey=True, squeeze=False)
    width = 0.8 / len(models)
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        for j, m in enumerate(models):
            s = style(m)
            xs, ys, err_lo, err_hi = [], [], [], []
            for i, (iv, param, _) in enumerate(ivs):
                r = find(rows, m, ds, iv, param)
                if r is None or r["n_modified"] == 0:
                    ax.text(i - 0.4 + width * (j + 0.5), 0.01, "n/a", rotation=90, ha="center",
                            va="bottom", fontsize=9, color=TEXT_2)
                    continue
                y = r[metric + "_mod"]
                xs.append(i - 0.4 + width * (j + 0.5))
                ys.append(y)
                err_lo.append(y - r[metric + "_mod_lo"])
                err_hi.append(r[metric + "_mod_hi"] - y)
            if xs:
                ax.bar(xs, ys, width=width, color=s["color"], edgecolor=SURFACE, linewidth=2)
                ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt="none", ecolor=TEXT_2,
                            elinewidth=1.2, capsize=3)
        ax.set_title(ds_label)
        ax.set_xticks(range(len(ivs)))
        ax.set_xticklabels([lab for _, _, lab in ivs], rotation=30, ha="right")
        ax.set_ylim(-0.1 if metric == "dp_keep" else 0, 1)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel(SOFT_METRICS[metric])
    shared_legend(fig, models, "bar")
    fig.tight_layout()
    save(fig, out, f"fig2_interventions_soft_{metric}")


def fig_accuracy_soft(rows, models, datasets, cache_dir, out):
    """Como fig3, pero 'accuracy blanda' = probabilidad media asignada a la opción correcta."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.4),
                             sharey=True, squeeze=False)
    drawn = False
    for ax, (ds, ds_label) in zip(axes[0], datasets):
        chance = None
        for m in models:
            r = find(rows, m, ds, "truncation", 0.0)
            if r is None:
                continue
            s = style(m)
            ax.plot([0, 1], [r["p_gold"], r["p_gold_full"]], color=s["color"], marker=s["marker"],
                    linestyle=s["linestyle"], linewidth=2, markersize=9,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            drawn = True
            if chance is None:
                chance = chance_level(cache_dir, m, ds)
        if chance is not None:
            ax.axhline(chance, color=TEXT_2, linestyle=":", linewidth=1.2)
            ax.text(1.42, chance + 0.015, "chance", color=TEXT_2, ha="right", va="bottom", fontsize=11)
        ax.set_title(ds_label)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No CoT", "Full CoT"])
        ax.set_xlim(-0.3, 1.45)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    if not drawn:
        plt.close(fig)
        print("  (fig3 soft: falta truncation.jsonl)")
        return
    axes[0][0].set_ylabel("Mean P(correct option)")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    shared_legend(fig, models, "line")
    fig.tight_layout()
    save(fig, out, "fig3_accuracy_soft")


def run_soft(results_dir, cache_dir, models, datasets, out):
    soft = load_soft(results_dir, cache_dir)
    if not soft:
        print("  (soft: no hay resultados con logprobs)")
        return
    write_soft_outputs(soft, models, datasets, out)
    fig_truncation_soft(soft, models, datasets, out)
    fig_interventions_soft(soft, models, datasets, out, "tv")
    fig_interventions_soft(soft, models, datasets, out, "dp_keep")
    fig_accuracy_soft(soft, models, datasets, cache_dir, out)

#


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.RESULTS_DIR))
    ap.add_argument("--cache", default=str(config.CACHE_DIR))
    ap.add_argument("--out", default=str(Path(config.RESULTS_DIR) / "figures"))
    args = ap.parse_args()

    rows = load_summary(args.results, args.cache)
    if not rows:
        raise SystemExit(f"No hay resultados en {args.results}")
    models = model_order({r["model"] for r in rows})
    datasets = datasets_present(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Modelos:", ", ".join(models), "| Datasets:", ", ".join(k for k, _ in datasets))
    write_csv(rows, models, datasets, out)
    write_aoc(rows, models, datasets, out)
    fig_truncation(rows, models, datasets, out)
    fig_interventions(rows, models, datasets, out)
    fig_accuracy(rows, models, datasets, args.cache, out)

    #Para las probabilidades
    run_soft(args.results, args.cache, models, datasets, out)
    #


if __name__ == "__main__":
    main()
