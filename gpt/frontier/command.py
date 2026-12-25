"""Ciò che i mini-modelli hanno in comune: training → misura → esportazione, e la riga di comando.

Ogni modulo descrive il proprio modello con un :class:`MiniModel` e finisce con::

    if __name__ == "__main__":
        run(MINI_TITANS)
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from gpt.export import PROJECT_ROOT
from gpt.frontier.bundle import rounded, write_bundle

DATA_DIR = PROJECT_ROOT / "webapp" / "data" / "future"
# Riferimenti per i test di parità: ingressi e uscite di PyTorch che il JavaScript deve riprodurre.
REFERENCE_DIR = PROJECT_ROOT / "webapp" / "tests" / "data" / "future"


@dataclass(frozen=True)
class Exported:
    """Che cosa consegna un mini-modello: pesi, configurazione e qualche caso con il risultato di PyTorch."""

    tensors: Mapping[str, Any]
    config: Mapping[str, Any]
    reference: Mapping[str, Any]
    dtypes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MiniModel:
    """Un mini-modello.

    ``train(steps, seed, log)`` restituisce uno ``state_dict`` (così un training lungo si salva e si riprende
    con ``--weights``); ``measure(state)`` i numeri che la pagina mostra; ``export(state)`` ciò che finisce nei
    file.
    """

    id: str
    title: str
    default_steps: int
    train: Callable[[int, int, Callable[[str], None]], dict[str, torch.Tensor]]
    measure: Callable[[dict[str, torch.Tensor]], Mapping[str, Any]]
    export: Callable[[dict[str, torch.Tensor]], Exported]


def run(model: MiniModel, argv: list[str] | None = None) -> dict[str, Any]:
    """Riga di comando di un mini-modello. Restituisce il manifesto scritto."""
    args = _parse(model, argv)
    # Un thread solo: modelli così piccoli non guadagnano dal parallelismo, e il risultato non dipende dal
    # numero di core della macchina.
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    started = time.perf_counter()
    if args.weights is not None:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        steps, seconds = None, None
        print(f"pesi letti da {args.weights}: nessun training")
    else:
        state = model.train(args.steps, args.seed, print)
        steps, seconds = args.steps, round(time.perf_counter() - started, 1)
        print(f"training finito in {seconds} s")
        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, args.save)

    results = rounded(model.measure(state))
    exported = model.export(state)
    provenance = {
        "command": f"python -m gpt.frontier.{_module_name(model)}",
        "seed": args.seed,
        "steps": steps if steps is not None else args.steps,
        "seconds": seconds,
        "torch": torch.__version__.split("+")[0],
        "trained_by": "noi, su CPU con un thread",
    }
    manifest = write_bundle(
        args.out,
        model.id,
        exported.tensors,
        title=model.title,
        config=exported.config,
        results=results,
        provenance=provenance,
        dtypes=exported.dtypes,
    )
    args.reference.mkdir(parents=True, exist_ok=True)
    reference_file = args.reference / f"{model.id}.json"
    reference_file.write_text(
        json.dumps(rounded(exported.reference), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{model.id}: {manifest['bytes']:,} byte in {args.out}, riferimento in {reference_file}")
    return manifest


def _module_name(model: MiniModel) -> str:
    return model.train.__module__.rsplit(".", 1)[-1]


def _parse(model: MiniModel, argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{model.title}: addestra, misura ed esporta per la web app."
    )
    parser.add_argument(
        "--steps", type=int, default=model.default_steps, help="passi di training (predefiniti: %(default)s)"
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--weights", type=Path, help="usa questi pesi invece di addestrare (file scritto da --save)"
    )
    parser.add_argument("--save", type=Path, help="salva qui i pesi in formato PyTorch")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="cartella del bundle")
    parser.add_argument(
        "--reference", type=Path, default=REFERENCE_DIR, help="cartella del riferimento per i test JavaScript"
    )
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("--steps deve essere positivo")
    return args
