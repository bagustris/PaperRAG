"""The embedding model of an index: kept for queries and updates, rebuilt on change."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from paperrag.chunker import Chunk
from paperrag.cli import app
from paperrag.config import PaperRAGConfig, index_embed_model
from paperrag.repl import _handle_index
from paperrag.retriever import Retriever, _embedder_cache
from paperrag.vectorstore import VectorStore

DEFAULT = PaperRAGConfig().embedder.model_name


class FakeEmbedder:
    """All models have the same dimension, as a fine-tuned model and its base do."""

    dimension = 2

    def __init__(self, config):
        self.model_name = config.model_name

    def embed(self, texts):
        vector = [1.0, 0.0] if self.model_name == DEFAULT else [0.0, 1.0]
        return np.array([vector] * len(texts), dtype=np.float32)


def _fake_parse(paths, *args, **kwargs):
    return [
        (p, p.read_bytes().hex(), [Chunk(0, "h", "text", "T", "S", str(p), "h")], None)
        for p in paths
    ]


@pytest.fixture
def papers(tmp_path, monkeypatch):
    monkeypatch.setattr("paperrag.cli.load_rc", lambda path: {})
    monkeypatch.setattr("paperrag.cli._print_gpu_info", lambda: None)
    monkeypatch.setattr("paperrag.embedder.Embedder", FakeEmbedder)
    monkeypatch.setattr("paperrag.retriever.Embedder", FakeEmbedder)
    monkeypatch.setattr("paperrag.parallel.parallel_process_pdfs", _fake_parse)
    monkeypatch.setattr(
        "paperrag.parser.compute_file_hashes_parallel",
        lambda paths, n: {str(p): p.read_bytes().hex() for p in paths},
    )
    _embedder_cache.clear()
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "a.pdf").write_bytes(b"a")
    yield folder
    _embedder_cache.clear()


def _index(folder: Path, *args: str) -> str:
    result = CliRunner().invoke(app, ["index", "-d", str(folder), "-w", "1", *args])
    assert result.exit_code == 0, result.output
    return result.output


def _config(folder: Path) -> PaperRAGConfig:
    return PaperRAGConfig(input_dir=str(folder))


def _vectors(folder: Path) -> list[list[float]]:
    index = VectorStore.load(folder / ".paperrag-index").index
    return index.reconstruct_n(0, index.ntotal).tolist()


def test_queries_use_the_model_of_the_index(papers):
    _index(papers, "--embed-model", "tuned")
    config = _config(papers)
    results = Retriever(config).retrieve("q")
    assert results[0].score == pytest.approx(1.0)
    assert config.embedder.model_name == "tuned"


def test_a_new_model_rebuilds_the_index(papers):
    _index(papers)
    assert _vectors(papers) == [[1.0, 0.0]]
    assert "rebuilding" in _index(papers, "--embed-model", "tuned")
    assert _vectors(papers) == [[0.0, 1.0]]
    assert "up-to-date" in _index(papers, "--embed-model", "tuned")


@pytest.mark.parametrize("update", [_index, lambda folder: _handle_index(_config(folder))])
def test_updates_keep_the_model_of_the_index(papers, update):
    _index(papers, "--embed-model", "tuned")
    (papers / "b.pdf").write_bytes(b"b")
    update(papers)
    assert _vectors(papers) == [[0.0, 1.0]] * 2
    assert index_embed_model(papers / ".paperrag-index") == "tuned"


def test_a_local_model_folder_is_stored_as_an_absolute_path(papers, tmp_path, monkeypatch):
    (tmp_path / "models" / "embedder").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    _index(papers, "--embed-model", "models/embedder")
    monkeypatch.chdir(papers)
    assert index_embed_model(papers / ".paperrag-index") == str(tmp_path / "models" / "embedder")
