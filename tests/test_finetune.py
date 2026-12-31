"""Training data for the embedding model."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "finetune" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validation_file_has_the_name_that_training_reads(tmp_path):
    prepare = _load("prepare_embedder_data")
    pairs = [{"query": str(i), "pos": "p", "neg": "n"} for i in range(10)]
    prepare.save_splits(pairs, tmp_path / "embedder_train.jsonl", 0.1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "embedder_train.jsonl", "embedder_val.jsonl",
    ]
