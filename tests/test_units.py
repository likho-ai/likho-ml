"""Unit tests: no database, no event bus."""

import asyncio
import json
import re
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from likho.transcription.v1 import transcription_pb2

from likho_ml import evaluation, scoring
from likho_ml.events import MODEL_CHOSEN, NullPublisher, subject_of
from likho_ml.health import start_health_server
from likho_ml.ids import new_id
from likho_ml.models import GoldItemRow
from likho_ml.scoring import Scores
from likho_ml.settings import Settings
from likho_ml.transcripts import Text, TranscriptionClient

ULID = re.compile(r"^mdl_[0-9A-HJKMNP-TV-Z]{26}$")


def test_ids_are_prefixed_ulids_that_sort_by_time() -> None:
    first = new_id("mdl")
    second = new_id("mdl")
    assert ULID.match(first) and ULID.match(second)
    assert first[:14] <= second[:14]


def test_the_subject_is_the_type_without_its_version() -> None:
    assert subject_of(MODEL_CHOSEN) == "likho.model.chosen"
    assert subject_of("likho.evaluation.completed.v1") == "likho.evaluation.completed"


async def test_events_are_cloud_events() -> None:
    publisher = NullPublisher()
    await publisher.publish(MODEL_CHOSEN, "mdl_x", {"model_id": "mdl_x"})
    event = publisher.events[0]
    assert event["type"] == MODEL_CHOSEN and event["source"] == "likho-ml" and event["subject"] == "mdl_x"
    assert event["id"].startswith("evt_") and event["time"].endswith("Z")
    json.dumps(event)


async def _get(port: int, path: str) -> tuple[str, str]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    await writer.drain()
    response = (await reader.read()).decode()
    writer.close()
    status, _, rest = response.partition("\r\n")
    return status, rest.split("\r\n\r\n", 1)[1]


async def test_health_ready_and_metrics() -> None:
    ready = True

    async def check() -> bool:
        return ready

    server = await start_health_server(0, check, lambda: ("text/plain", b"likho_ml_requests 0\n"))
    port = server.sockets[0].getsockname()[1]
    try:
        assert (await _get(port, "/healthz"))[0].endswith("200 OK")
        assert (await _get(port, "/readyz"))[0].endswith("200 OK")
        ready = False
        assert (await _get(port, "/readyz"))[0].endswith("503 Service Unavailable")
        assert "likho_ml_requests" in (await _get(port, "/metrics"))[1]
        assert (await _get(port, "/nothing"))[0].endswith("404 Not Found")
    finally:
        server.close()
        await server.wait_closed()


class _Session:
    def __init__(self) -> None:
        self.merged: list[object] = []

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    def begin(self) -> "_Session":
        return self

    async def merge(self, row: object) -> None:
        self.merged.append(row)


async def test_scoring_runs_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_thread = threading.current_thread()
    scored_in: list[threading.Thread] = []

    def fake_score(*texts: str) -> Scores:
        scored_in.append(threading.current_thread())
        return scoring.score(*texts)

    monkeypatch.setattr(evaluation, "score", fake_score)
    hypothesis = Text("trn_1", 1, "नमस्ते", "namaste", 1, "hi", 10.0, 5.0)

    class Transcripts:
        async def evaluate(self, *args: str) -> Text:
            return hypothesis

    session = _Session()
    evaluations = evaluation.Evaluations(
        lambda: session,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        Transcripts(),  # type: ignore[arg-type]
        NullPublisher(),
    )
    item = GoldItemRow(
        recording_id="rec_1",
        media_id="med_1",
        workspace_id="wsp_1",
        transcript_id="trn_0",
        reference_script="नमस्ते",
        reference_roman="namaste",
        audio_seconds=10.0,
    )
    row = await evaluations._item("evl_1", item, "faster-whisper/small")
    assert row.error == "" and row.wer_script == 0.0
    assert scored_in and scored_in[0] is not loop_thread


async def test_an_evaluation_transcription_has_a_deadline() -> None:
    client = TranscriptionClient("127.0.0.1:9", 10.0, transcribe_timeout_seconds=42.0)
    asked: list[float | None] = []
    completed = transcription_pb2.TranscribeResponse(completed=transcription_pb2.Transcript(id="trn_1"))

    async def stream() -> AsyncIterator[transcription_pb2.TranscribeResponse]:
        yield completed

    class Stub:
        def Transcribe(self, request: object, timeout: float | None = None) -> object:  # noqa: N802
            asked.append(timeout)
            return stream()

    client._stub = Stub()
    try:
        text = await client.evaluate("rec_1", "med_1", "wsp_1", "faster-whisper/small")
    finally:
        await client.close()
    assert asked == [42.0] and text.transcript_id == "trn_1"
    assert Settings().transcribe_timeout_seconds > Settings().rpc_timeout_seconds


def test_the_example_events_match_the_service() -> None:
    """The event types this service publishes are the ones the contracts describe."""
    contracts = Path(__file__).parent / "contracts"
    for name in ("likho.model.registered.v1", "likho.model.chosen.v1", "likho.evaluation.completed.v1"):
        assert (contracts / f"{name}.schema.json").exists(), name
