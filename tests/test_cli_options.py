"""Documented options of the commands, .paperragrc in all commands, REPL input."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from typer.testing import CliRunner

from paperrag.chunker import Chunk
from paperrag.cli import app
from paperrag.config import PaperRAGConfig, apply_rc
from paperrag.repl import start_repl
from paperrag.vectorstore import VectorStore


@pytest.fixture
def rc(monkeypatch, tmp_path):
    """Settings of a fake global .paperragrc."""
    values = {}
    monkeypatch.setattr("paperrag.cli.load_rc", lambda p: values if p.parent == Path.home() else {})
    monkeypatch.setattr("paperrag.cli._print_gpu_info", lambda: None)
    monkeypatch.chdir(tmp_path)
    return values


@pytest.fixture
def papers(tmp_path):
    """A folder with an index of six papers; similarity to the query 0.9, 0.8, ... 0.4."""
    folder = tmp_path / "papers"
    store = VectorStore(folder / ".paperrag-index", 2)
    for i in range(6):
        score = 0.9 - i / 10
        vector = np.array([[score, np.sqrt(1 - score**2)]], dtype=np.float32)
        path = str(folder / f"{i}.pdf")
        store.add(vector, [Chunk(0, "h", f"text {i}", "T", "S", path, "h")])
        store.set_file_hash(path, "h")
    store.save(config=PaperRAGConfig(input_dir=str(folder)))
    embedder = MagicMock(dimension=2)
    embedder.embed.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
    with (
        patch("paperrag.retriever.Embedder", return_value=embedder),
        patch.dict("paperrag.retriever._embedder_cache", clear=True),
    ):
        yield folder


def _run(*args) -> str:
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def _export(tmp_path, *args) -> int:
    out = tmp_path / "out.json"
    _run("export", "-q", "x", "-o", out, "--format", "json", *args)
    return json.loads(out.read_text())["total_results"]


def test_export_options(rc, papers, tmp_path):
    index = papers / ".paperrag-index"
    assert _export(tmp_path, "-i", index) == 3
    assert _export(tmp_path, "-i", index, "--threshold", "0.75") == 2
    rc.update({"index-dir": str(index), "topk": 4})
    assert _export(tmp_path) == 4


def test_query_top_k(rc, papers):
    def n_results(*args):
        return len(re.findall(r"chunk 0", _run("query", "x", "-i", papers, "--no-llm", *args)))

    assert n_results() == 3
    assert n_results("--topk", 5) == 5
    rc["topk"] = 2
    assert n_results() == 2


def test_evaluate_uses_the_configured_index(rc, papers, tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"question": "x", "relevant_documents": ["0.pdf"]}\n')
    rc["index-dir"] = str(papers)
    assert "mrr: 1.0000" in _run("evaluate", questions)
    # An explicit PDF folder comes with its own index
    rc["index-dir"] = str(tmp_path / "elsewhere")
    assert "mrr: 1.0000" in _run("evaluate", questions, "-d", papers)


def test_status_finds_the_index(rc, papers, tmp_path, monkeypatch):
    assert "Indexed PDFs" in _run("status", "-i", papers)
    rc["index-dir"] = str(papers)
    assert "Indexed PDFs" in _run("status")
    rc.clear()
    monkeypatch.chdir(papers)
    assert "Indexed PDFs" in _run("status")


def _index(folder, *args):
    """Index 12 new files with faked parsing; return (worker count, number of saves)."""
    folder.mkdir()
    for i in range(12):
        (folder / f"{i}.pdf").write_bytes(str(i).encode())

    def parse(paths, parser, chunker, n_workers, **kwargs):
        workers.append(n_workers)
        return [(p, "h", [Chunk(0, "h", "t", "T", "S", str(p), "h")], None) for p in paths]

    workers = []
    embedder = MagicMock(dimension=2)
    embedder.embed.return_value = np.ones((1, 2), dtype=np.float32)
    with (
        patch("paperrag.embedder.Embedder", return_value=embedder),
        patch("paperrag.parallel.parallel_process_pdfs", parse),
        patch("multiprocessing.cpu_count", return_value=4),
        patch("psutil.virtual_memory", return_value=SimpleNamespace(available=64 * 1024**3)),
        patch.object(VectorStore, "save", autospec=True) as save,
    ):
        (folder / ".paperrag-index").mkdir()
        _run("index", "-d", folder, *args)
    return workers[0], save.call_count


def test_zero_workers_means_auto_detect(rc, tmp_path):
    assert _index(tmp_path / "new", "--workers", 0)[0] == 3


@pytest.mark.parametrize("args, saves", [([], 4), (["-c", 0], 1), (["-c", 8], 2)])
def test_checkpoint_interval(rc, tmp_path, args, saves):
    # Three batches (5, 5, 2 files), and one save at the end
    assert _index(tmp_path / "new", "-w", 1, *args)[1] == saves


def test_rc_input_dir_expands_the_home_directory():
    cfg = PaperRAGConfig()
    apply_rc(cfg, {"input-dir": "~/papers"})
    assert cfg.input_dir == str(Path.home() / "papers")


def test_no_llm_prints_brackets_in_the_text(rc, papers):
    text = "models [e.g., wav2vec] and [/INST] tokens"
    store = VectorStore.load(papers / ".paperrag-index")
    store.chunks[0]["text"] = text
    store.save()
    assert text in _run("query", "x", "-i", papers, "--no-llm")


def _repl(papers, *commands, handle_index=None):
    session = MagicMock()
    session.prompt.side_effect = [*commands, "/exit"]
    cfg = PaperRAGConfig(input_dir=str(papers))
    with (
        patch("paperrag.repl.PromptSession", return_value=session),
        patch("paperrag.repl.FileHistory"),
        patch("paperrag.llm.prewarm_ollama", return_value=False),
        patch("paperrag.repl._handle_index", handle_index or MagicMock()),
    ):
        start_repl(cfg)
    return cfg


def test_repl_paths_expand_the_home_directory(papers, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert _repl(papers, "/index ~/papers").input_dir == str(papers)
    _repl(papers, "/no-llm on", "question", "/export ~/session.md")
    assert (tmp_path / "session.md").is_file()


def test_repl_refuses_topk_zero(papers):
    assert _repl(papers, "/no-llm on", "/topk 0", "question").retriever.top_k == 5
