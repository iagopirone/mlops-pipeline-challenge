from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence
from uuid import uuid4

from pydantic import ValidationError

from src.messaging.rabbitmq import (
    create_connection,
    declare_queues,
    parse_json_body,
    publish_json,
)


class Clock(Protocol):
    def now(self) -> str:
        ...


class PathResolver(Protocol):
    def resolve(self, path_as_string: str) -> Path:
        ...

    def relative_to_root(self, path: Path) -> str:
        ...


class JsonBodyParser(Protocol):
    def parse(self, body: bytes) -> dict[str, Any]:
        ...


class QueuePublisher(Protocol):
    def publish(self, channel: Any, queue: str, message: dict[str, Any]) -> None:
        ...


class JsonLineStore(Protocol):
    def append(self, file_path: Path, record: dict[str, Any]) -> None:
        ...

    def count_non_empty_lines(self, file_path: Path) -> int:
        ...


class JsonDocumentStore(Protocol):
    def read_optional(self, file_path: Path) -> dict[str, Any] | None:
        ...

    def write_atomic(self, file_path: Path, document: dict[str, Any]) -> None:
        ...


class ProcessRunner(Protocol):
    def run(
        self,
        command: Sequence[str],
        cwd: Path,
        *,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        ...


class VersionFactory(Protocol):
    def make(self) -> str:
        ...


class WorkerMessageHandler(Protocol):
    def handle(self, channel: Any, body: bytes) -> None:
        ...


class SystemClock:
    def now(self) -> str:
        return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ProjectPathResolver:
    root_dir: Path

    def resolve(self, path_as_string: str) -> Path:
        path = Path(path_as_string)
        if path.is_absolute():
            return path
        return self.root_dir / path

    def relative_to_root(self, path: Path) -> str:
        return path.relative_to(self.root_dir).as_posix()


class RabbitMqJsonBodyParser:
    def parse(self, body: bytes) -> dict[str, Any]:
        return parse_json_body(body)


class RabbitMqPublisher:
    def publish(self, channel: Any, queue: str, message: dict[str, Any]) -> None:
        publish_json(channel=channel, queue=queue, message=message)


class LocalJsonLineStore:
    def append(self, file_path: Path, record: dict[str, Any]) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def count_non_empty_lines(self, file_path: Path) -> int:
        if not file_path.exists():
            return 0

        total = 0
        with file_path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    total += 1
        return total


class LocalJsonDocumentStore:
    def read_optional(self, file_path: Path) -> dict[str, Any] | None:
        if not file_path.exists():
            return None
        return json.loads(file_path.read_text(encoding="utf-8"))

    def write_atomic(self, file_path: Path, document: dict[str, Any]) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = file_path.with_suffix(f"{file_path.suffix}.tmp")
        temp_file.write_text(
            json.dumps(document, indent=2),
            encoding="utf-8",
        )
        temp_file.replace(file_path)


class SubprocessCommandRunner:
    def run(
        self,
        command: Sequence[str],
        cwd: Path,
        *,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(command),
            cwd=cwd,
            check=True,
            capture_output=capture_output,
            text=True,
            encoding="utf-8",
            errors="replace",
        )


@dataclass(frozen=True)
class TimestampUuidVersionFactory:
    prefix: str

    def make(self) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short_id = uuid4().hex[:6]
        return f"{self.prefix}-{timestamp}-{short_id}"


class RabbitMqWorkerApp:
    """
    RabbitMQ runtime adapter.

    Business handlers do not know how to connect, declare queues, ack, or nack.
    They only receive a channel plus the raw body and execute the use case.
    """

    def __init__(
        self,
        *,
        worker_name: str,
        input_queue: str,
        queues_to_declare: list[str],
        handler: WorkerMessageHandler,
    ) -> None:
        self.worker_name = worker_name
        self.input_queue = input_queue
        self.queues_to_declare = queues_to_declare
        self.handler = handler

    def _on_message(self, channel: Any, method: Any, properties: Any, body: bytes) -> None:
        try:
            self.handler.handle(channel, body)
            channel.basic_ack(delivery_tag=method.delivery_tag)
            print(f"[{self.worker_name}] Message acknowledged")

        except ValidationError as error:
            print(f"[{self.worker_name}] Invalid message")
            print(error)
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

        except subprocess.CalledProcessError as error:
            print(f"[{self.worker_name}] Subprocess failed")
            print(error)
            if error.stdout:
                print(error.stdout)
            if error.stderr:
                print(error.stderr)
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

        except Exception as error:
            print(f"[{self.worker_name}] Error while processing message: {error}")
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    def start(self) -> None:
        connection = create_connection()
        channel = connection.channel()

        declare_queues(channel, self.queues_to_declare)
        channel.basic_qos(prefetch_count=1)
        channel.basic_consume(
            queue=self.input_queue,
            on_message_callback=self._on_message,
            auto_ack=False,
        )

        print(f"[{self.worker_name}] Waiting for messages from {self.input_queue}")
        print(f"[{self.worker_name}] Press CTRL+C to stop")

        try:
            channel.start_consuming()
        except KeyboardInterrupt:
            print(f"\n[{self.worker_name}] Stopping...")
        finally:
            connection.close()


def configure_project_root(current_file: str) -> Path:
    root_dir = Path(current_file).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    return root_dir
