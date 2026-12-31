"""Regression tests: parallel parsing, paper filter, per-paper limit, manifest, status."""

import multiprocessing
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from paperrag.chunker import Chunk
from paperrag.cli import app
from paperrag.config import ChunkerConfig, ParserConfig, PaperRAGConfig, RetrieverConfig
from paperrag.parallel import parallel_process_pdfs
from paperrag.parser import compute_file_hash
from paperrag.repl import _handle_index
from paperrag.retriever import Retriever
from paperrag.vectorstore import VectorStore


def _chunk(file_path: str, i: int) -> Chunk:
    return Chunk(
        chunk_id=i, hash_id=f"{file_path}-{i}", text=f"{file_path} {i}", paper_title="P",
        section_name="S", file_path=file_path, file_hash="h",
    )


def _vec(score: float) -> list[float]:
    """Unit vector whose similarity to [1, 0] is *score*."""
    return [score, float(np.sqrt(1 - score**2))]


QUERY = np.array([[1.0, 0.0]], dtype=np.float32)


@pytest.fixture
def crowded_store(tmp_path):
    """150 chunks of a.pdf that all match better than the few of b.pdf and c.pdf."""
    store = VectorStore(tmp_path, 2)
    for path, n, score in (("/a.pdf", 150, 0.9), ("/b.pdf", 3, 0.5), ("/c.pdf", 3, 0.4)):
        vecs = np.array([_vec(score - i * 1e-4) for i in range(n)], dtype=np.float32)
        store.add(vecs, [_chunk(path, i) for i in range(n)])
    return store


def _start_and_end(path, config=None, manifest=None):
    start = time.time()
    time.sleep(0.5)
    raise ValueError(f"{start} {time.time()}")


def test_pdfs_are_parsed_in_parallel_with_a_timeout(monkeypatch):
    monkeypatch.setattr("paperrag.parallel.Process", multiprocessing.get_context("fork").Process)
    monkeypatch.setattr("paperrag.parser.parse_pdf", _start_and_end)

    results = parallel_process_pdfs(
        [Path("/one.pdf"), Path("/two.pdf")], ParserConfig(), ChunkerConfig(),
        n_workers=2, timeout=30,
    )
    (start_1, end_1), (start_2, end_2) = (map(float, r[3].split()) for r in results)
    assert start_2 < end_1 and start_1 < end_2


def test_filter_finds_a_paper_ranked_below_many_others(crowded_store):
    results = crowded_store.search(QUERY, top_k=2, file_path="/b.pdf")
    assert [(m["file_path"], m["chunk_id"]) for m, _ in results] == [("/b.pdf", 0), ("/b.pdf", 1)]


def test_per_paper_limit_is_filled_from_other_papers(tmp_path):
    store = VectorStore(tmp_path, 2)
    for path, score in (("/a.pdf", 0.9), ("/b.pdf", 0.5), ("/c.pdf", 0.4)):
        vecs = np.array([_vec(score - i * 1e-3) for i in range(6)], dtype=np.float32)
        store.add(vecs, [_chunk(path, i) for i in range(6)])

    with patch("paperrag.retriever.Embedder") as embedder:
        embedder.return_value = MagicMock(dimension=2, embed=MagicMock(return_value=QUERY))
        config = PaperRAGConfig(retriever=RetrieverConfig(top_k=5, max_results_per_paper=2))
        config.embedder.model_name = "fake-model-for-per-paper-limit"
        results = Retriever(config, store=store).retrieve("q")

    assert [r.file_path for r in results] == ["/a.pdf"] * 2 + ["/b.pdf"] * 2 + ["/c.pdf"]


@pytest.mark.parametrize("overlap", [200, 300])
def test_overlap_must_be_smaller_than_chunk_size(overlap):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkerConfig(chunk_size=200, chunk_overlap=overlap)


@pytest.fixture
def papers(tmp_path, monkeypatch):
    monkeypatch.setattr("paperrag.cli.load_rc", lambda path: {})
    monkeypatch.setattr("paperrag.cli._print_gpu_info", lambda: None)
    folder = tmp_path / "papers"
    folder.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (folder / name).write_bytes(name.encode())
    return folder


def test_index_passes_the_manifest_on(papers, tmp_path):
    manifest = tmp_path / "papers.csv"
    manifest.write_text("filename,title,authors\na.pdf,Real title,Someone\n", encoding="utf-8")
    failed = [(papers / n, None, None, "not parsed in this test") for n in ("a.pdf", "b.pdf")]
    with (
        patch("paperrag.embedder.Embedder", return_value=MagicMock(dimension=2)),
        patch("paperrag.parallel.parallel_process_pdfs", return_value=failed) as process,
    ):
        result = CliRunner().invoke(
            app, ["index", "-d", str(papers), "--manifest", str(manifest), "-w", "1"]
        )
    assert result.exit_code == 0, result.output
    assert process.call_args.kwargs["manifest"]["a.pdf"]["title"] == "Real title"


def test_index_stops_when_the_manifest_is_missing(papers, tmp_path):
    result = CliRunner().invoke(
        app, ["index", "-d", str(papers), "--manifest", str(tmp_path / "none.csv")]
    )
    assert result.exit_code == 1
    assert "manifest not found" in result.output


def _build_index(folder: Path, indexed: list[str]) -> Path:
    config = PaperRAGConfig(input_dir=str(folder))
    store = VectorStore(Path(config.index_dir), 2)
    for name in indexed:
        path = folder / name
        store.add(np.array([_vec(0.5)], dtype=np.float32), [_chunk(str(path), 0)])
        store.set_file_hash(str(path), compute_file_hash(path) if path.exists() else "gone")
    store.save(config=config)
    return store.index_dir


def test_status_reports_an_index_in_sync(papers):
    index_dir = _build_index(papers, ["a.pdf", "b.pdf"])
    result = CliRunner().invoke(app, ["status", "-i", str(index_dir)])
    assert result.exit_code == 0, result.output
    assert "fully up-to-date" in result.output
    assert "Error" not in result.output


def test_status_tells_new_modified_and_deleted_files_apart(papers):
    index_dir = _build_index(papers, ["a.pdf", "gone.pdf"])
    (papers / "a.pdf").write_bytes(b"changed")
    output = CliRunner().invoke(app, ["status", "-i", str(index_dir)]).output
    assert "1 file(s) have been modified" in output
    assert "1 file(s) are not indexed yet" in output
    assert "1 file(s) have been deleted" in output


@pytest.mark.parametrize("command", ["index", "repl"])
def test_a_file_that_failed_to_reindex_is_not_up_to_date(papers, command):
    index_dir = _build_index(papers, ["a.pdf", "b.pdf"])
    original = (papers / "a.pdf").read_bytes()
    (papers / "a.pdf").write_bytes(b"broken")
    failed = [(papers / "a.pdf", None, None, "broken")]
    with (
        patch("paperrag.embedder.Embedder", return_value=MagicMock(dimension=2)),
        patch("paperrag.parallel.parallel_process_pdfs", return_value=failed),
    ):
        if command == "index":
            CliRunner().invoke(app, ["index", "-d", str(papers), "-w", "1"])
        else:
            _handle_index(PaperRAGConfig(input_dir=str(papers)))

    (papers / "a.pdf").write_bytes(original)
    output = CliRunner().invoke(app, ["status", "-i", str(index_dir)]).output
    assert "1 file(s) are not indexed yet" in output
