"""Formato dei mini-modelli esportati (gpt/frontier/bundle.py) e loro riga di comando (command.py)."""

import json

import numpy as np
import pytest
import torch

from gpt.frontier.bundle import read_bundle, rounded, write_bundle
from gpt.frontier.command import Exported, MiniModel, run

META = {"title": "Prova", "config": {"width": 3}, "results": {"loss": 1.5}, "provenance": {"seed": 1}}


def test_tensors_come_back_unchanged(tmp_path):
    tensors = {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7,
        "flags": np.array([0, 1, 255], dtype=np.uint8),  # 3 byte: il tensore dopo deve restare allineato
        "ids": np.array([[-5, 70_000]], dtype=np.int64),
        "cloud": np.linspace(-1, 1, 5),
    }
    manifest = write_bundle(
        tmp_path, "prova", tensors, dtypes={"flags": "u8", "ids": "i32", "cloud": "f16"}, **META
    )
    on_disk, loaded = read_bundle(tmp_path, "prova")

    assert on_disk == manifest
    assert all(t["offset"] % 4 == 0 for t in manifest["tensors"])
    np.testing.assert_array_equal(loaded["weight"], tensors["weight"].numpy())
    np.testing.assert_array_equal(loaded["flags"], tensors["flags"])
    np.testing.assert_array_equal(loaded["ids"], tensors["ids"])
    np.testing.assert_allclose(loaded["cloud"], tensors["cloud"], atol=1e-3)


@pytest.mark.parametrize(
    ("tensors", "dtypes", "message"),
    [
        ({"a": np.array([1.0, np.nan])}, {}, "non finiti"),
        ({"a": np.array([1e6])}, {"a": "f16"}, "massimo rappresentabile"),
        ({"a": np.array([300])}, {"a": "u8"}, "interi tra 0 e 255"),
        ({"a": np.array([0.5])}, {"a": "i32"}, "interi tra"),
        ({"a": np.array([1.0])}, {"b": "f16"}, "non esistono"),
    ],
)
def test_values_that_would_change_silently_are_rejected(tmp_path, tensors, dtypes, message):
    with pytest.raises(ValueError, match=message):
        write_bundle(tmp_path, "prova", tensors, dtypes=dtypes, **META)
    assert not list(tmp_path.iterdir())  # niente file scritti a metà


def test_bundle_id_cannot_leave_the_directory(tmp_path):
    with pytest.raises(ValueError, match="id non valido"):
        write_bundle(tmp_path, "../fuori", {}, **META)


def test_truncated_file_is_detected(tmp_path):
    write_bundle(tmp_path, "prova", {"a": np.ones(4)}, **META)
    (tmp_path / "prova.bin").write_bytes(b"\0" * 8)
    with pytest.raises(ValueError, match="attesi 16 byte, trovati 8"):
        read_bundle(tmp_path, "prova")


def test_rounded_keeps_structure_and_significant_digits():
    assert rounded({"p": [0.123456789, 1e-9], "n": 3, "t": torch.tensor([0.5])}, 3) == {
        "p": [0.123, 1e-9],
        "n": 3,
        "t": [0.5],
    }
    with pytest.raises(ValueError, match="non finiti"):
        rounded([float("inf")])


def _toy_model() -> MiniModel:
    def train(steps, seed, log):
        log(f"{steps} passi, seme {seed}")
        return {"w": torch.randn(3)}

    return MiniModel(
        id="giocattolo",
        title="Giocattolo",
        default_steps=2,
        train=train,
        measure=lambda state: {"norm": float(state["w"].norm())},
        export=lambda state: Exported(tensors=state, config={"n": 3}, reference={"double": state["w"] * 2}),
    )


def test_command_trains_measures_and_exports(tmp_path):
    paths = ["--out", str(tmp_path / "out"), "--reference", str(tmp_path / "ref")]
    manifest = run(_toy_model(), [*paths, "--save", str(tmp_path / "w.pt")])
    _, tensors = read_bundle(tmp_path / "out", "giocattolo")
    reference = json.loads((tmp_path / "ref" / "giocattolo.json").read_text(encoding="utf-8"))

    assert manifest["results"]["norm"] == pytest.approx(float(np.linalg.norm(tensors["w"])), rel=1e-6)
    np.testing.assert_allclose(reference["double"], tensors["w"] * 2, rtol=1e-6)

    again = run(
        _toy_model(), [*paths, "--weights", str(tmp_path / "w.pt")]
    )  # riprende i pesi senza addestrare
    assert again["results"] == manifest["results"]
    assert again["provenance"]["seconds"] is None
