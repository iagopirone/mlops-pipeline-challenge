from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from src.contracts.messages import InferResultEvent, LabelTaskEvent
from src.workers.solid_runtime import (
    Clock,
    JsonBodyParser,
    PathResolver,
    ProjectPathResolver,
    QueuePublisher,
    RabbitMqJsonBodyParser,
    RabbitMqPublisher,
    RabbitMqWorkerApp,
    SystemClock,
    configure_project_root,
)


ROOT_DIR = configure_project_root(__file__)

INFER_RESULT_QUEUE = "q.infer.result"
LABEL_TASK_QUEUE = "q.label.task"

QUEUES = [
    INFER_RESULT_QUEUE,
    LABEL_TASK_QUEUE,
]


class LabelTaskPolicy(Protocol):
    def should_create_task(self, infer_result_event: InferResultEvent) -> bool:
        ...

    @property
    def threshold(self) -> float:
        ...


class CandidateImageStore(Protocol):
    def store(self, image_uri: str, label_task_id: str) -> str | None:
        ...


class CandidateRecordStore(Protocol):
    def save(self, label_task_event: LabelTaskEvent, candidate_image_uri: str | None) -> None:
        ...


@dataclass(frozen=True)
class CollectWorkerConfig:
    low_conf_threshold: float = 0.50
    candidates_dir: Path = ROOT_DIR / "storage" / "label_candidates"

    @property
    def candidate_images_dir(self) -> Path:
        return self.candidates_dir / "images"

    @property
    def candidates_file(self) -> Path:
        return self.candidates_dir / "candidates.jsonl"


@dataclass(frozen=True)
class LowConfidenceLabelTaskPolicy:
    low_conf_threshold: float

    @property
    def threshold(self) -> float:
        return self.low_conf_threshold

    def should_create_task(self, infer_result_event: InferResultEvent) -> bool:
        return infer_result_event.min_conf < self.low_conf_threshold


class LocalCandidateImageStore:
    def __init__(self, path_resolver: PathResolver, target_dir: Path) -> None:
        self.path_resolver = path_resolver
        self.target_dir = target_dir

    def store(self, image_uri: str, label_task_id: str) -> str | None:
        source_path = self.path_resolver.resolve(image_uri)

        if not source_path.exists():
            print(f"[Collect Worker Real] Warning: image not found: {source_path}")
            return None

        self.target_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.target_dir / f"{label_task_id}_{source_path.name}"
        shutil.copy2(source_path, target_path)

        return self.path_resolver.relative_to_root(target_path)


class JsonlCandidateRecordStore:
    def __init__(self, file_path: Path, clock: Clock) -> None:
        self.file_path = file_path
        self.clock = clock

    def save(self, label_task_event: LabelTaskEvent, candidate_image_uri: str | None) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "label_task": label_task_event.model_dump(mode="json"),
            "candidate_image_uri": candidate_image_uri,
            "stored_at": self.clock.now(),
        }

        with self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


class LabelTaskEventFactory:
    def __init__(self, policy: LabelTaskPolicy, clock: Clock) -> None:
        self.policy = policy
        self.clock = clock

    def create(self, infer_result_event: InferResultEvent) -> LabelTaskEvent:
        return LabelTaskEvent(
            label_task_id=f"label-{uuid4().hex[:8]}",
            reason="low_confidence",
            inference_id=infer_result_event.inference_id,
            image_uri=infer_result_event.image_uri,
            model_version=infer_result_event.model_version,
            min_conf=infer_result_event.min_conf,
            threshold=self.policy.threshold,
            status="pending_annotation",
            created_at=self.clock.now(),
            source_event=infer_result_event.model_dump(mode="json"),
        )


class CollectInferenceResultUseCase:
    def __init__(
        self,
        *,
        policy: LabelTaskPolicy,
        label_task_factory: LabelTaskEventFactory,
        image_store: CandidateImageStore,
        record_store: CandidateRecordStore,
        publisher: QueuePublisher,
    ) -> None:
        self.policy = policy
        self.label_task_factory = label_task_factory
        self.image_store = image_store
        self.record_store = record_store
        self.publisher = publisher

    def execute(self, channel: Any, infer_result_event: InferResultEvent) -> None:
        print(f"[Collect Worker Real] min_conf={infer_result_event.min_conf}")
        print(f"[Collect Worker Real] threshold={self.policy.threshold}")

        if not self.policy.should_create_task(infer_result_event):
            print("[Collect Worker Real] Confidence is acceptable")
            print("[Collect Worker Real] No label task was created")
            return

        label_task_event = self.label_task_factory.create(infer_result_event)
        candidate_image_uri = self.image_store.store(
            image_uri=infer_result_event.image_uri,
            label_task_id=label_task_event.label_task_id,
        )

        self.record_store.save(label_task_event, candidate_image_uri)
        self.publisher.publish(
            channel=channel,
            queue=LABEL_TASK_QUEUE,
            message=label_task_event.model_dump(mode="json"),
        )

        print(f"[Collect Worker Real] Published label task to {LABEL_TASK_QUEUE}")
        print("[Collect Worker Real] Saved candidate metadata")

        if candidate_image_uri is not None:
            print(f"[Collect Worker Real] Copied candidate image to {candidate_image_uri}")

        print("[Collect Worker Real] Dataset rebuild was NOT triggered automatically")


class CollectWorkerMessageHandler:
    def __init__(self, parser: JsonBodyParser, use_case: CollectInferenceResultUseCase) -> None:
        self.parser = parser
        self.use_case = use_case

    def handle(self, channel: Any, body: bytes) -> None:
        print("\n[Collect Worker Real] Received inference result")
        raw_message = self.parser.parse(body)
        infer_result_event = InferResultEvent.model_validate(raw_message)

        print("[Collect Worker Real] Validated inference result:")
        print(infer_result_event.model_dump(mode="json"))

        self.use_case.execute(channel, infer_result_event)


def build_handler() -> CollectWorkerMessageHandler:
    config = CollectWorkerConfig()
    clock = SystemClock()
    path_resolver = ProjectPathResolver(ROOT_DIR)
    policy = LowConfidenceLabelTaskPolicy(config.low_conf_threshold)
    label_task_factory = LabelTaskEventFactory(policy=policy, clock=clock)

    use_case = CollectInferenceResultUseCase(
        policy=policy,
        label_task_factory=label_task_factory,
        image_store=LocalCandidateImageStore(
            path_resolver=path_resolver,
            target_dir=config.candidate_images_dir,
        ),
        record_store=JsonlCandidateRecordStore(
            file_path=config.candidates_file,
            clock=clock,
        ),
        publisher=RabbitMqPublisher(),
    )

    return CollectWorkerMessageHandler(
        parser=RabbitMqJsonBodyParser(),
        use_case=use_case,
    )


def main() -> None:
    app = RabbitMqWorkerApp(
        worker_name="Collect Worker Real",
        input_queue=INFER_RESULT_QUEUE,
        queues_to_declare=QUEUES,
        handler=build_handler(),
    )
    print("[Collect Worker Real] This worker does not trigger q.data.build automatically")
    app.start()


if __name__ == "__main__":
    main()
