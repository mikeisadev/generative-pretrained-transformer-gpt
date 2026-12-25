"""Formato con cui i mini-modelli di ``gpt/frontier`` arrivano alla web app.

Un *bundle* è una coppia di file in ``webapp/data/future/``:

``<id>.json``
    il manifesto: configurazione, posizione e forma di ogni tensore, risultati misurati, provenienza. La
    pagina prende da qui anche i numeri che mostra: niente valori copiati a mano che vanno fuori sincrono.
``<id>.bin``
    i tensori uno dopo l'altro, riga per riga (C order), little-endian, senza intestazione.

È lo schema di ``weights.json`` + ``weights.f32.bin`` (vedi ``gpt/export.py``) con due differenze: ogni
tensore dichiara il proprio tipo, e gli ``offset`` sono in BYTE, sempre multipli di 4. In JavaScript basta
quindi una vista sul file, senza copie::

    new Float32Array(buffer, offset, numel)
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1

# Nome nel manifesto → tipo numpy. f16 dimezza il file dove 11 bit di precisione bastano (nuvole di punti,
# stati registrati).
DTYPES: dict[str, np.dtype] = {
    "f32": np.dtype("<f4"),
    "f16": np.dtype("<f2"),
    "i32": np.dtype("<i4"),
    "u16": np.dtype("<u2"),
    "u8": np.dtype("u1"),
}

_ALIGNMENT = 4
_VALID_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def write_bundle(
    directory: Path,
    bundle_id: str,
    tensors: Mapping[str, Any],
    *,
    title: str,
    config: Mapping[str, Any],
    results: Mapping[str, Any],
    provenance: Mapping[str, Any],
    dtypes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Scrive ``<bundle_id>.json`` e ``<bundle_id>.bin`` e restituisce il manifesto.

    ``tensors`` accetta tensori PyTorch o array numpy; ``dtypes`` dice il tipo su disco di quelli che non
    sono ``f32``.
    """
    if not _VALID_ID.fullmatch(bundle_id):
        raise ValueError(f"id non valido: {bundle_id!r} (solo minuscole, cifre e trattini)")
    dtypes = dict(dtypes or {})
    unknown = dtypes.keys() - tensors.keys()
    if unknown:
        raise ValueError(f"dtypes cita tensori che non esistono: {sorted(unknown)}")

    layout: list[dict[str, Any]] = []
    blob = bytearray()
    for name, value in tensors.items():
        dtype = dtypes.get(name, "f32")
        array = _to_numpy(name, value, DTYPES[dtype])
        layout.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(array.shape),
                "offset": len(blob),
                "numel": int(array.size),
            }
        )
        blob += array.tobytes()
        blob += bytes(-len(blob) % _ALIGNMENT)

    manifest = {
        "format_version": FORMAT_VERSION,
        "id": bundle_id,
        "title": title,
        "byte_order": "little",
        "file": f"{bundle_id}.bin",
        "bytes": len(blob),
        "config": dict(config),
        "tensors": layout,
        "results": dict(results),
        "provenance": dict(provenance),
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / manifest["file"]).write_bytes(bytes(blob))
    (directory / f"{bundle_id}.json").write_text(text + "\n", encoding="utf-8")
    return manifest


def read_bundle(directory: Path, bundle_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Rilegge un bundle. Lo usano i test, che confrontano ciò che è su disco con ciò che era in memoria."""
    manifest = json.loads((directory / f"{bundle_id}.json").read_text(encoding="utf-8"))
    raw = (directory / manifest["file"]).read_bytes()
    if len(raw) != manifest["bytes"]:
        raise ValueError(f"{manifest['file']}: attesi {manifest['bytes']} byte, trovati {len(raw)}")
    tensors = {
        t["name"]: np.frombuffer(raw, DTYPES[t["dtype"]], count=t["numel"], offset=t["offset"]).reshape(
            t["shape"]
        )
        for t in manifest["tensors"]
    }
    return manifest, tensors


def _to_numpy(name: str, value: Any, dtype: np.dtype) -> np.ndarray:
    """Converte nel tipo su disco, rifiutando ciò che cambierebbe i numeri senza dirlo."""
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} contiene valori non finiti")
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        if array.dtype.kind not in "iub" or (
            array.size and not limits.min <= array.min() <= array.max() <= limits.max
        ):
            raise ValueError(f"{name} non è fatto di interi tra {limits.min} e {limits.max}")
    with np.errstate(
        over="ignore"
    ):  # l'eventuale infinito lo segnaliamo noi qui sotto, con il nome del tensore
        converted = array.astype(dtype)
    if dtype.kind == "f" and not np.isfinite(converted).all():
        raise ValueError(f"{name} supera il massimo rappresentabile in {dtype.itemsize * 8} bit")
    return np.ascontiguousarray(converted)


def rounded(value: Any, digits: int = 7) -> Any:
    """Arrotonda i numeri di una struttura JSON a ``digits`` cifre significative: file piccoli e leggibili."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("un riferimento non può contenere valori non finiti")
        return float(f"{value:.{digits}g}")
    if isinstance(value, Mapping):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    return value
