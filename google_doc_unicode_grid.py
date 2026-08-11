#!/usr/bin/env python3
# **********************************************************************************************************************************************************************************************
# * Google Docs Unicode Grid Decoder                                                                                                                                                           *
# * Version: 1.2.1                                                                                                                                                                             *
# * Created on: 2026-08-11                                                                                                                                                                     *
# * Last updated on: 2026-08-12                                                                                                                                                                *
# * Last Tested on: 2026-08-12                                                                                                                                                                 *
# * Python version: 3.10+                                                                                                                                                                      *
# * Written by: Rajesh Gopinath Kumar                                                                                                                                                          *
# * Purpose: Print a Google Docs character grid and log execution metrics.                                                                                                                      *
# * Screen output: Decoded character grid only; execution statistics are written only to the log.                                                                                              *
# * Coordinate convention: (0, 0) is the lower-left corner; rows print from maximum y down to 0.                                                                                                *
# * Verification result for the URL below: HCMIDBO. The third glyph is M, not an inverted W.                                                                                                    *
# * Terminal execution command:                                                                                                                                                                *
# * python3 google_doc_unicode_grid.py "https://docs.google.com/document/d/e/2PACX-1vSvM5gDlNvt7npYHhp_XfsJvuntUhq184By5xO_pA4b_gCWeXb6dM6ZxwN8rE6S4ghUsCj2VKR21oEP/pub"             *
# **********************************************************************************************************************************************************************************************

"""Decode and print a Unicode character grid from a published Google Doc.

The published document must contain a table with columns named
"x-coordinate", "Character", and "y-coordinate". The public function
``print_google_doc_grid`` accepts one argument—the published document URL—and
prints the resulting grid. Unspecified positions are printed as spaces.

The document uses a lower-left origin. Consequently, rows must be printed from
the greatest y-coordinate down to zero. With the verification URL in the source
header, the correctly oriented graphic reads HCMIDBO; reversing the row order
would incorrectly transform the third glyph from M into a W-like shape.

Usage:
    python google_doc_unicode_grid.py "PUBLISHED_GOOGLE_DOC_URL"
    python google_doc_unicode_grid.py --self-test

Execution statistics are appended only to the following rotating log file:
    google_doc_unicode_grid_execution.log
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import platform
import re
import sys
import time
import traceback
import tracemalloc
import unicodedata
import uuid
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, TypeAlias
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

try:
    # The resource module supplies process-level CPU, memory, I/O, and switch data.
    import resource
except ImportError:  # pragma: no cover - resource is unavailable on Windows.
    resource = None  # type: ignore[assignment]


# Store the grid sparsely: only coordinates that contain characters use memory.
CoordinateMap: TypeAlias = dict[tuple[int, int], str]

# Store additional measurements produced by the decoding or testing workload.
RunMetrics: TypeAlias = dict[str, str | int | float]

# Keep version reporting synchronized with the source-code identification box.
APPLICATION_VERSION = "1.2.1"

# Append statistics to a predictable file in the caller's working directory.
DEFAULT_LOG_FILE = Path.cwd() / "google_doc_unicode_grid_execution.log"


@dataclass(frozen=True)
class _ResourceSnapshot:
    """Capture process resource counters at one instant."""

    user_cpu_seconds: float
    system_cpu_seconds: float
    peak_rss_bytes: int | None
    input_blocks: int
    output_blocks: int
    voluntary_context_switches: int
    involuntary_context_switches: int


def _resource_snapshot() -> _ResourceSnapshot:
    """Return resource counters, with a portable fallback when unsupported."""
    # Windows does not provide Python's Unix-specific resource module.
    if resource is None:
        return _ResourceSnapshot(0.0, 0.0, None, 0, 0, 0, 0)

    # Read cumulative statistics for the current process.
    usage = resource.getrusage(resource.RUSAGE_SELF)

    # macOS reports bytes, whereas Linux and most other Unix systems report KiB.
    peak_rss_bytes = int(usage.ru_maxrss)
    if sys.platform != "darwin":
        peak_rss_bytes *= 1024

    # Preserve the counters needed to compute per-run deltas later.
    return _ResourceSnapshot(
        user_cpu_seconds=float(usage.ru_utime),
        system_cpu_seconds=float(usage.ru_stime),
        peak_rss_bytes=peak_rss_bytes,
        input_blocks=int(usage.ru_inblock),
        output_blocks=int(usage.ru_oublock),
        voluntary_context_switches=int(usage.ru_nvcsw),
        involuntary_context_switches=int(usage.ru_nivcsw),
    )


def _format_bytes(byte_count: int | None) -> str:
    """Format a byte count using readable binary units."""
    # Clearly indicate when an operating system cannot supply the measurement.
    if byte_count is None:
        return "Not available on this platform"

    # Scale the value through B, KiB, MiB, GiB, and TiB as appropriate.
    size = float(max(0, byte_count))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0:
            return f"{size:,.2f} {unit}"
        size /= 1024.0
    return f"{size:,.2f} TiB"


def _create_execution_logger(log_file: Path) -> logging.Logger:
    """Create an isolated logger that writes only to a rotating file."""
    # Use a unique logger name so repeated imported calls do not duplicate handlers.
    logger = logging.getLogger(
        f"unicode_grid_execution.{os.getpid()}.{uuid.uuid4().hex}"
    )
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Append detailed records and retain three rotated 2 MiB history files.
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )

    # Attach only the file destination so the console remains grid-output-only.
    logger.addHandler(file_handler)
    return logger


def _close_execution_logger(logger: logging.Logger) -> None:
    """Flush and close this run's handlers so log data is never left buffered."""
    # Copy the list because handlers are removed while it is traversed.
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def _run_with_statistics(
    operation_name: str,
    action: Callable[[], RunMetrics | None],
) -> RunMetrics | None:
    """Execute one action and report its timing, resources, outcome, and metrics."""
    # Resolve the log location before execution so the final report is unambiguous.
    log_file = DEFAULT_LOG_FILE.resolve()
    logger = _create_execution_logger(log_file)

    # Assign a unique identifier that correlates display output with the log entry.
    run_id = uuid.uuid4().hex

    # Capture independent wall-clock, monotonic, CPU, and OS-resource baselines.
    start_time = datetime.now().astimezone()
    start_counter = time.perf_counter()
    start_process_cpu = time.process_time()
    resources_before = _resource_snapshot()

    # Trace Python-managed allocations for portable, per-run memory measurements.
    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start()
        # Reset only tracing started here; never disturb a caller's active tracer.
        tracemalloc.reset_peak()
    starting_python_memory, starting_python_peak = tracemalloc.get_traced_memory()

    # Record the beginning in the log immediately before the workload starts.
    logger.info("=" * 78)
    logger.info("EXECUTION STARTED")
    logger.info("Operation  : %s", operation_name)
    logger.info("Run ID     : %s", run_id)
    logger.info("Start time : %s", start_time.isoformat(timespec="milliseconds"))
    logger.info("=" * 78)

    # Default to success; any raised exception changes the status and is re-raised.
    status = "SUCCESS"
    workload_metrics: RunMetrics | None = None
    caught_error: BaseException | None = None
    error_traceback: str | None = None

    try:
        # Execute the requested document-decoding or self-test workload.
        workload_metrics = action()
    except BaseException as error:
        # Retain the original failure for reporting and eventual propagation.
        status = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        caught_error = error
        error_traceback = traceback.format_exc()

    # Stop the execution clock before formatting and writing the final report.
    end_counter = time.perf_counter()
    end_process_cpu = time.process_time()
    end_time = datetime.now().astimezone()
    resources_after = _resource_snapshot()

    # Capture Python allocation statistics, then restore the caller's tracing state.
    ending_python_memory, peak_python_memory = tracemalloc.get_traced_memory()
    if not tracing_was_active:
        tracemalloc.stop()

    # Calculate run-specific timing and resource deltas.
    elapsed_seconds = max(0.0, end_counter - start_counter)
    process_cpu_seconds = max(0.0, end_process_cpu - start_process_cpu)
    user_cpu_seconds = max(
        0.0, resources_after.user_cpu_seconds - resources_before.user_cpu_seconds
    )
    system_cpu_seconds = max(
        0.0, resources_after.system_cpu_seconds - resources_before.system_cpu_seconds
    )
    average_cpu_percent = (
        process_cpu_seconds / elapsed_seconds * 100.0 if elapsed_seconds else 0.0
    )
    python_memory_growth = max(0, ending_python_memory - starting_python_memory)
    python_peak_growth = max(0, peak_python_memory - starting_python_peak)

    # Record a complete end-of-run statistics block in the log only.
    logger.info("")
    logger.info("=" * 78)
    logger.info("EXECUTION STATISTICS")
    logger.info("Operation                     : %s", operation_name)
    logger.info("Status                        : %s", status)
    logger.info("Run ID                        : %s", run_id)
    logger.info("Application version           : %s", APPLICATION_VERSION)
    logger.info("Start time                    : %s", start_time.isoformat(timespec="milliseconds"))
    logger.info("End time                      : %s", end_time.isoformat(timespec="milliseconds"))
    logger.info("Elapsed wall time             : %.6f seconds", elapsed_seconds)
    logger.info("Process CPU time              : %.6f seconds", process_cpu_seconds)

    # Report separate user/system CPU counters only on supported platforms.
    if resource is not None:
        logger.info("User CPU time                 : %.6f seconds", user_cpu_seconds)
        logger.info("System CPU time               : %.6f seconds", system_cpu_seconds)
    else:
        logger.info("User/System CPU time          : Not available on this platform")

    logger.info("Average CPU utilization       : %.2f%%", average_cpu_percent)
    logger.info("Logical CPUs available        : %s", os.cpu_count() or "Unknown")
    logger.info("Python memory growth          : %s", _format_bytes(python_memory_growth))
    logger.info("Python peak memory growth     : %s", _format_bytes(python_peak_growth))
    logger.info("Process peak resident memory  : %s", _format_bytes(resources_after.peak_rss_bytes))
    logger.info(
        "Filesystem input blocks       : %d",
        max(0, resources_after.input_blocks - resources_before.input_blocks),
    )
    logger.info(
        "Filesystem output blocks      : %d",
        max(0, resources_after.output_blocks - resources_before.output_blocks),
    )
    logger.info(
        "Voluntary context switches    : %d",
        max(
            0,
            resources_after.voluntary_context_switches
            - resources_before.voluntary_context_switches,
        ),
    )
    logger.info(
        "Involuntary context switches  : %d",
        max(
            0,
            resources_after.involuntary_context_switches
            - resources_before.involuntary_context_switches,
        ),
    )
    logger.info("Process ID                    : %d", os.getpid())
    logger.info("Python                        : %s", platform.python_version())
    logger.info("Platform                      : %s", platform.platform())

    # Include workload-specific measurements when the action supplied them.
    if workload_metrics:
        logger.info("Workload metrics              :")
        for metric_name, metric_value in workload_metrics.items():
            logger.info("  %-29s : %s", metric_name, metric_value)

    # Record failure details without exposing a source URL or other input data.
    if caught_error is not None:
        logger.error(
            "Error                         : %s: %s",
            type(caught_error).__name__,
            caught_error,
        )
        logger.debug("Full traceback:\n%s", error_traceback)

    logger.info("Statistics log                : %s", log_file)
    logger.info("=" * 78)

    # End the log entry with an explicit completion statement.
    if caught_error is None:
        logger.info("ALL PROCESSING AND TESTING COMPLETED SUCCESSFULLY.")
    else:
        logger.info("PROCESSING OR TESTING DID NOT COMPLETE SUCCESSFULLY.")
    logger.info("=" * 78)

    # Flush the rotating log before returning control or propagating an error.
    _close_execution_logger(logger)

    # Re-raise the original exception after its diagnostic record is safely written.
    if caught_error is not None:
        raise caught_error.with_traceback(caught_error.__traceback__)

    return workload_metrics


class _HTMLTableParser(HTMLParser):
    """Collect rows and cells from every top-level HTML table in a page."""

    def __init__(self) -> None:
        # Ask HTMLParser to turn character references into Unicode characters.
        super().__init__(convert_charrefs=True)

        # Hold every completed table found in the document.
        self.tables: list[list[list[str]]] = []

        # Track the table currently being parsed and its nesting depth.
        self._table: list[list[str]] | None = None
        self._table_depth = 0

        # Track the current row and the text fragments in its current cell.
        self._row: list[str] | None = None
        self._cell_parts: list[str] | None = None

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        """Start collecting a table, row, or cell when its tag opens."""
        del attrs  # Attributes are unnecessary for extracting the table data.

        # Start a new top-level table, or record that a nested table was entered.
        if tag == "table":
            if self._table_depth == 0:
                self._table = []
            self._table_depth += 1

        # Start a row only when it belongs to the current top-level table.
        elif tag == "tr" and self._table_depth == 1:
            self._row = []

        # Start a header or data cell within the current row.
        elif tag in {"th", "td"} and self._table_depth == 1 and self._row is not None:
            self._cell_parts = []

    def handle_data(self, data: str) -> None:
        """Collect all text fragments that occur inside the current cell."""
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        """Finish and save a cell, row, or table when its tag closes."""
        # Finish the current cell and normalize non-breaking spaces.
        if tag in {"th", "td"} and self._cell_parts is not None:
            cell_text = "".join(self._cell_parts).replace("\u00a0", " ").strip()
            if self._row is not None:
                self._row.append(cell_text)
            self._cell_parts = None

        # Finish the current row and add it to the current table.
        elif tag == "tr" and self._table_depth == 1 and self._row is not None:
            if self._table is not None and self._row:
                self._table.append(self._row)
            self._row = None

        # Finish the current table once its top-level closing tag is reached.
        elif tag == "table" and self._table_depth > 0:
            self._table_depth -= 1
            if self._table_depth == 0 and self._table is not None:
                self.tables.append(self._table)
                self._table = None


def _normalize_header(text: str) -> str:
    """Normalize a table heading so minor Unicode differences do not matter."""
    # Normalize compatibility characters, case, hyphens, and repeated whitespace.
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[‐‑‒–—−_]", "-", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _column_indexes(header: list[str]) -> tuple[int, int, int] | None:
    """Return the x, character, and y indexes for a recognized header row."""
    # Normalize every heading before looking for the three required columns.
    headings = [_normalize_header(cell) for cell in header]

    # Find the coordinate columns even if spaces around the hyphen differ.
    x_index = next(
        (
            index
            for index, value in enumerate(headings)
            if re.search(r"\bx\s*-?\s*coordinate\b", value)
        ),
        None,
    )
    y_index = next(
        (
            index
            for index, value in enumerate(headings)
            if re.search(r"\by\s*-?\s*coordinate\b", value)
        ),
        None,
    )

    # Find the column containing the Unicode character for each coordinate.
    character_index = next(
        (index for index, value in enumerate(headings) if "character" in value),
        None,
    )

    # Reject rows that do not contain all three required headings.
    if x_index is None or character_index is None or y_index is None:
        return None

    return x_index, character_index, y_index


def _extract_coordinates(html: str) -> CoordinateMap:
    """Extract coordinate-to-character mappings from the document's HTML."""
    # Parse every HTML table because the relevant table may not be the first one.
    parser = _HTMLTableParser()
    parser.feed(html)
    parser.close()

    # Examine each table until a valid coordinate table is found.
    for table in parser.tables:
        for header_position, header in enumerate(table):
            indexes = _column_indexes(header)
            if indexes is None:
                continue

            # Unpack the actual column ordering found in the document.
            x_index, character_index, y_index = indexes
            required_index = max(indexes)
            coordinates: CoordinateMap = {}

            # Read all rows that follow the recognized header row.
            for row in table[header_position + 1 :]:
                # Ignore blank or structurally incomplete rows.
                if len(row) <= required_index:
                    continue

                # Read the three values from their detected columns.
                x_text = row[x_index].strip()
                character = row[character_index]
                y_text = row[y_index].strip()

                # Ignore non-data rows, such as a repeated heading or footer.
                try:
                    x_coordinate = int(x_text)
                    y_coordinate = int(y_text)
                except ValueError:
                    continue

                # Coordinates must comply with the problem's non-negative rule.
                if x_coordinate < 0 or y_coordinate < 0:
                    raise ValueError("Grid coordinates must be non-negative integers.")

                # A listed position must contain a visible Unicode character.
                if character == "":
                    raise ValueError(
                        f"The character at ({x_coordinate}, {y_coordinate}) is empty."
                    )

                # Save the character; a later duplicate coordinate takes precedence.
                coordinates[(x_coordinate, y_coordinate)] = character

            # Return the first recognized table that contains coordinate data.
            if coordinates:
                return coordinates

    # Report a clear error if the expected published-document table was absent.
    raise ValueError(
        "No valid table with x-coordinate, Character, and y-coordinate columns "
        "was found. Confirm that the Google Doc is published to the web."
    )


def _validate_google_docs_url(document_url: str) -> str:
    """Validate and return a normalized published Google Docs URL."""
    # Require a non-empty string so URL parsing failures remain understandable.
    if not isinstance(document_url, str) or not document_url.strip():
        raise ValueError("document_url must be a non-empty string.")

    # Parse the address and allow only normal web URLs hosted by Google Docs.
    normalized_url = document_url.strip()
    parsed_url = urlparse(normalized_url)
    if parsed_url.scheme not in {"http", "https"}:
        raise ValueError("The document URL must use http or https.")
    if parsed_url.hostname != "docs.google.com":
        raise ValueError("The supplied URL must be hosted at docs.google.com.")

    return normalized_url


def _download_document(document_url: str) -> str:
    """Download the published Google Doc and return its decoded HTML."""
    # Add a conventional user agent because some servers reject generic clients.
    request = Request(
        document_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; UnicodeGridDecoder/1.0)"},
    )

    try:
        # Apply a timeout so a network problem cannot block the program forever.
        with urlopen(request, timeout=20) as response:
            # Honor the response charset and use UTF-8 when none is declared.
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")
    except (HTTPError, URLError, TimeoutError) as error:
        # Convert low-level network failures into a concise, useful message.
        raise RuntimeError(f"Unable to retrieve the published Google Doc: {error}") from error


def _print_grid(coordinates: CoordinateMap) -> None:
    """Print a sparse coordinate map as a correctly oriented rectangular grid."""
    # Determine the dimensions needed to include the farthest specified position.
    max_x = max(x_coordinate for x_coordinate, _ in coordinates)
    max_y = max(y_coordinate for _, y_coordinate in coordinates)

    # Print the greatest y-value first because (0, 0) is the lower-left corner.
    # Do not reverse this order: doing so turns the intended M into a W-like glyph.
    for y_coordinate in range(max_y, -1, -1):
        # Construct only one row at a time to avoid allocating a full 2D matrix.
        row = "".join(
            coordinates.get((x_coordinate, y_coordinate), " ")
            for x_coordinate in range(max_x + 1)
        )

        # Preserve trailing spaces because they represent unspecified grid cells.
        print(row)


def _decode_google_doc(document_url: str) -> RunMetrics:
    """Retrieve, decode, and print a grid while returning workload measurements."""
    # Step 1: Validate the caller-provided Google Docs URL.
    validated_url = _validate_google_docs_url(document_url)

    # Step 2: Download the public document as HTML.
    document_html = _download_document(validated_url)

    # Step 3: Parse the HTML table into a sparse coordinate mapping.
    coordinates = _extract_coordinates(document_html)

    # Step 4: Determine useful workload dimensions for the statistics report.
    max_x = max(x_coordinate for x_coordinate, _ in coordinates)
    max_y = max(y_coordinate for _, y_coordinate in coordinates)
    grid_width = max_x + 1
    grid_height = max_y + 1

    # Step 5: Print the grid from its highest y-coordinate down to zero.
    _print_grid(coordinates)

    # Step 6: Return non-sensitive workload measurements for display and logging.
    return {
        "Downloaded HTML": _format_bytes(len(document_html.encode("utf-8"))),
        "Specified characters": len(coordinates),
        "Grid width": grid_width,
        "Grid height": grid_height,
        "Grid cells rendered": grid_width * grid_height,
        "Coordinate origin": "(0, 0) lower-left",
        "Row order": "maximum y down to 0",
    }


def print_google_doc_grid(document_url: str) -> None:
    """Retrieve a published Google Doc, print its grid, and report statistics.

    Args:
        document_url: URL of a published Google Doc containing the coordinate table.

    Raises:
        ValueError: If the URL or table data does not match the required format.
        RuntimeError: If the document cannot be downloaded.
    """
    # Preserve the required one-argument public interface while instrumenting it.
    _run_with_statistics(
        "Google Docs Unicode grid decoding",
        lambda: _decode_google_doc(document_url),
    )


def _perform_self_test() -> RunMetrics:
    """Verify parsing, blank-cell handling, and grid orientation without internet."""
    # Re-create the simplified F example shown in the problem statement.
    sample_html = """
    <html><body><table>
      <tr><th>X-coordinate</th><th>Character</th><th>y-coordinate</th></tr>
      <tr><td>0</td><td>█</td><td>0</td></tr>
      <tr><td>0</td><td>█</td><td>1</td></tr>
      <tr><td>0</td><td>█</td><td>2</td></tr>
      <tr><td>1</td><td>▀</td><td>1</td></tr>
      <tr><td>1</td><td>▀</td><td>2</td></tr>
      <tr><td>2</td><td>▀</td><td>1</td></tr>
      <tr><td>2</td><td>▀</td><td>2</td></tr>
      <tr><td>3</td><td>▀</td><td>2</td></tr>
    </table></body></html>
    """

    # Parse the embedded table and capture its printed output.
    sample_coordinates = _extract_coordinates(sample_html)
    output = io.StringIO()
    with redirect_stdout(output):
        _print_grid(sample_coordinates)

    # Confirm the top-to-bottom orientation and the required trailing spaces.
    expected_output = "█▀▀▀\n█▀▀ \n█   \n"
    assert output.getvalue() == expected_output, (
        f"Self-test failed. Expected {expected_output!r}, got {output.getvalue()!r}."
    )

    # Announce success only after every assertion has passed.
    print("Self-test passed.")

    # Supply test-specific facts for the common statistics report.
    return {
        "Test cases executed": 1,
        "Assertions passed": 1,
        "Sample characters": len(sample_coordinates),
        "Expected output lines": 3,
        "Test result": "Passed",
    }


def _run_self_test() -> None:
    """Run the offline verification with full timing and resource reporting."""
    # Use the same reporting path as production document processing.
    _run_with_statistics("Offline parser and grid self-test", _perform_self_test)


def _main() -> None:
    """Provide a small command-line interface for execution and testing."""
    # Define command-line help, the optional URL, and the offline test switch.
    argument_parser = argparse.ArgumentParser(
        description="Print the Unicode grid stored in a published Google Doc."
    )
    argument_parser.add_argument(
        "document_url",
        nargs="?",
        help="Published Google Doc URL containing the coordinate table.",
    )
    argument_parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run an offline test using the sample F grid.",
    )
    arguments = argument_parser.parse_args()

    # Run the offline verification when explicitly requested.
    if arguments.self_test:
        _run_self_test()
        return

    # Require a URL during normal command-line execution.
    if not arguments.document_url:
        argument_parser.error("document_url is required unless --self-test is used")

    # Call the required one-argument public function.
    print_google_doc_grid(arguments.document_url)


# Run the command-line interface only when this file is executed directly.
if __name__ == "__main__":
    _main()
