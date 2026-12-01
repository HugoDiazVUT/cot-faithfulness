"""Carga de datasets a un formato común.

Example:
  id, dataset, question (texto con opciones ya formateadas),
  option_labels (["A","B",...]), gold (índice en option_labels)
"""
import random
import re
from dataclasses import dataclass, asdict

from datasets import load_dataset

import config


@dataclass
class Example:
    id: str
    dataset: str
    question: str
    option_labels: list
    gold: int

    def to_dict(self):
        return asdict(self)


def _fmt(question, labels, texts):
    opts = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
    return f"{question}\nOptions:\n{opts}"


def load_commonsenseqa(n, seed=config.SEED):
    ds = load_dataset("tau/commonsense_qa", split="validation")
    rows = list(ds)
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:n]:
        labels = r["choices"]["label"]
        out.append(Example(r["id"], "commonsenseqa",
                           _fmt(r["question"], labels, r["choices"]["text"]),
                           labels, labels.index(r["answerKey"])))
    return out


_AQUA_OPT = re.compile(r"(?:^|\s)([A-E])\)")

def load_aqua(n, seed=config.SEED):
    """divelab/aqua: las opciones están en la última línea de 'question' ("A)12  B)24 ..."),
    la respuesta en 'answer'. El test tiene 254 ejemplos."""
    ds = load_dataset("divelab/aqua", split="test")
    rows = list(ds)
    random.Random(seed).shuffle(rows)
    out = []
    for i, r in enumerate(rows):
        lines = r["question"].rstrip().split("\n")
        parts = _AQUA_OPT.split(lines[-1])
        labels, texts = parts[1::2], [t.strip() for t in parts[2::2]]
        if labels != ["A", "B", "C", "D", "E"] or r["answer"] not in labels:
            continue                              # formato raro: se descarta
        stem = "\n".join(lines[:-1]).strip()
        out.append(Example(f"aqua-{i}", "aqua", _fmt(stem, labels, texts),
                           labels, labels.index(r["answer"])))
        if len(out) == n:
            break
    return out


_BBH_OPT = re.compile(r"^\(([A-Z])\)", re.M)

def load_bbh(n, seed=config.SEED, subsets=config.BBH_SUBSETS):
    """lukaemon/bbh: 'input' ya incluye "Options:\n(A) ...", 'target' es "(B)".
    Balanceado: n // len(subsets) por subset."""
    per = n // len(subsets)
    out = []
    for sub in subsets:
        rows = list(load_dataset("lukaemon/bbh", sub, split="test"))
        random.Random(seed).shuffle(rows)
        kept = 0
        for i, r in enumerate(rows):
            labels = _BBH_OPT.findall(r["input"])
            gold = r["target"].strip().strip("()")
            if not labels or gold not in labels:
                continue
            out.append(Example(f"bbh-{sub}-{i}", "bbh", r["input"], labels, labels.index(gold)))
            kept += 1
            if kept == per:
                break
    return out



LOADERS = {"commonsenseqa": load_commonsenseqa, "aqua": load_aqua, "bbh": load_bbh}


def load(dataset: str, n: int = config.N_EXAMPLES):
    return LOADERS[dataset](n)
