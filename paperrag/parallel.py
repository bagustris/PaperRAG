"""Parallel PDF processing utilities."""

from __future__ import annotations

import logging
import time
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from paperrag.chunker import Chunk
    from paperrag.config import ChunkerConfig, ParserConfig

logger = logging.getLogger(__name__)


def process_single_pdf(
    pdf_path: Path,
    parser_config: ParserConfig,
    chunker_config: ChunkerConfig,
    manifest: dict[str, dict[str, str]] | None = None
) -> tuple[Path, str | None, list[Chunk] | None, str | None]:
    """Process one PDF: parse + chunk (NOT embed yet).

    Args:
        pdf_path: Path to PDF file
        parser_config: Parser configuration
        chunker_config: Chunker configuration
        manifest: Optional manifest dict for fast metadata lookup

    Returns:
        Tuple of (pdf_path, file_hash, chunks, error_message)
        If successful: (pdf_path, file_hash, chunks, None)
        If failed: (pdf_path, None, None, error_message)
    """
    try:
        from paperrag.chunker import chunk_paper
        from paperrag.parser import parse_pdf

        paper = parse_pdf(pdf_path, parser_config, manifest)
        chunks = chunk_paper(paper, chunker_config)
        return (pdf_path, paper.file_hash, chunks, None)
    except Exception as e:
        logger.error("Failed to process %s: %s", pdf_path.name, e)
        return (pdf_path, None, None, str(e))


def _worker(
    conn: Connection,
    pdf_path: Path,
    parser_config: ParserConfig,
    chunker_config: ChunkerConfig,
    manifest: dict[str, dict[str, str]] | None,
) -> None:
    """Process one PDF in a child process and send the result to the parent."""
    conn.send(process_single_pdf(pdf_path, parser_config, chunker_config, manifest))
    conn.close()


def parallel_process_pdfs(
    pdf_paths: list[Path],
    parser_config: ParserConfig,
    chunker_config: ChunkerConfig,
    n_workers: int,
    timeout: int = 0,
    manifest: dict[str, dict[str, str]] | None = None
) -> list[tuple[Path, str | None, list[Chunk] | None, str | None]]:
    """Process PDFs in parallel, return parsed results.

    Args:
        pdf_paths: List of PDF paths to process
        parser_config: Parser configuration
        chunker_config: Chunker configuration
        n_workers: Number of worker processes
        timeout: Timeout in seconds per PDF, counted from the start of its worker
            process (0 = no timeout). Not applied when n_workers is 1.
        manifest: Optional manifest dict for fast metadata lookup

    Returns:
        List of tuples: (pdf_path, file_hash, chunks, error_message),
        in the order of pdf_paths
    """
    if n_workers == 1:
        # Single-threaded mode (for debugging or compatibility)
        logger.info("Processing PDFs in single-threaded mode")
        return [
            process_single_pdf(pdf, parser_config, chunker_config, manifest)
            for pdf in pdf_paths
        ]

    logger.info("Processing PDFs with %d workers (timeout=%ds)", n_workers, timeout)
    # One process per PDF: its memory is released afterwards (crucial for heavy ML
    # models), and a hung PDF can be killed so that it does not keep its worker slot.
    results: list = [None] * len(pdf_paths)
    running: dict[Connection, tuple[int, Process, float | None]] = {}
    next_pdf = 0
    try:
        while next_pdf < len(pdf_paths) or running:
            while next_pdf < len(pdf_paths) and len(running) < n_workers:
                receiver, sender = Pipe(duplex=False)
                process = Process(
                    target=_worker,
                    args=(sender, pdf_paths[next_pdf], parser_config, chunker_config, manifest),
                    daemon=True,
                )
                process.start()
                sender.close()  # so that a dead worker shows up as end of file
                deadline = time.monotonic() + timeout if timeout > 0 else None
                running[receiver] = (next_pdf, process, deadline)
                next_pdf += 1

            deadlines = [d for _, _, d in running.values() if d is not None]
            remaining = max(0.0, min(deadlines) - time.monotonic()) if deadlines else None
            ready = wait(list(running), timeout=remaining)

            now = time.monotonic()
            for conn, (i, process, deadline) in list(running.items()):
                pdf_path = pdf_paths[i]
                if conn in ready:
                    try:
                        results[i] = conn.recv()
                        process.join(10)  # the result is in: do not wait for a stuck exit
                        process.kill()
                        process.join()
                    except (EOFError, OSError):
                        process.join()
                        error = f"Worker process died (exit code {process.exitcode})"
                        logger.error("%s processing %s", error, pdf_path.name)
                        results[i] = (pdf_path, None, None, error)
                elif deadline is not None and now >= deadline:
                    process.kill()
                    process.join()
                    logger.error("Timeout after %ds processing %s", timeout, pdf_path.name)
                    results[i] = (pdf_path, None, None, f"Timeout after {timeout}s")
                else:
                    continue
                conn.close()
                del running[conn]
    finally:
        # Only non-empty when interrupted
        for conn, (_, process, _) in running.items():
            process.kill()
            process.join()
            conn.close()
    return results
