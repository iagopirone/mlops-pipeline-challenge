from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.contracts.messages import LabelTaskEvent
from src.workers.solid_runtime import (
    Clock,
    JsonBodyParser,
    JsonLineStore,
    LocalJsonLineStore,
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

LABEL_TASK_QUEUE = "q.label.task"
DATA_BUILD_QUEUE = "q.data.build"

QUEUES = [
    LABEL_TASK_QUEUE,
    DATA_BUILD_QUEUE,
    "q.train.run",
    "q.model.promoted",
    "q.infer.request",
    "q.infer.result",
]


class LabelFinder(Protocol):
    def find_for_image(self, image_path: Path) -> Path:
        ...


class AnnotatedSampleStore(Protocol):
    def store(self, label_task_event: LabelTaskEvent) -> tuple[Path, Path]:
        ...


class AnnotationRecordFactory(Protocol):
    def create(
        self,
        label_task_event: LabelTaskEvent,
        target_image_path: Path,
        target_label_path: Path,
    ) -> dict[str, Any]:
        ...


class DataBuildEventFactory(Protocol):
    def create(self) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class OracleAnnotationWorkerConfig:
    raw_images_dir: Path = ROOT_DIR / "data" / "raw" / "images"
    raw_labels_dir: Path = ROOT_DIR / "data" / "raw" / "labels"
    oracle_labels_dir: Path = ROOT_DIR / "data" / "oracle" / "labels"
    annotation_log_file: Path = ROOT_DIR / "storage" / "oracle_annotations" / "annotations.jsonl"


class CompositeOracleLabelFinder:
    def __init__(self, candidate_dirs: list[Path]) -> None:
        self.candidate_dirs = candidate_dirs

    def find_for_image(self, image_path: Path) -> Path:
        candidates = [directory / f"{image_path.stem}.txt" for directory in self.candidate_dirs]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(
            "Could not find oracle label for image "
            f"{image_path}. Tried: {[str(path) for path in candidates]}"
        )


class RawFolderAnnotatedSampleStore:
    def __init__(
        self,
        *,
        path_resolver: PathResolver,
        label_finder: LabelFinder,
        raw_images_dir: Path,
        raw_labels_dir: Path,
    ) -> None:
        self.path_resolver = path_resolver
        self.label_finder = label_finder
        self.raw_images_dir = raw_images_dir
        self.raw_labels_dir = raw_labels_dir

    def store(self, label_task_event: LabelTaskEvent) -> tuple[Path, Path]:
        source_image_path = self.path_resolver.resolve(label_task_event.image_uri)

        if not source_image_path.exists():
            raise FileNotFoundError(f"Source image not found: {source_image_path}")

        oracle_label_path = self.label_finder.find_for_image(source_image_path)

        self.raw_images_dir.mkdir(parents=True, exist_ok=True)
        self.raw_labels_dir.mkdir(parents=True, exist_ok=True)

        target_stem = f"oracle_{label_task_event.label_task_id}_{source_image_path.stem}"
        target_image_path = self.raw_images_dir / f"{target_stem}{source_image_path.suffix}"
        target_label_path = self.raw_labels_dir / f"{target_stem}.txt"

        shutil.copy2(source_image_path, target_image_path)
        shutil.copy2(oracle_label_path, target_label_path)

        return target_image_path, target_label_path


class OracleAnnotationRecordFactory:
    def __init__(self, path_resolver: PathResolver, clock: Clock) -> None:
        self.path_resolver = path_resolver
        self.clock = clock

    def create(
        self,
        label_task_event: LabelTaskEvent,
        target_image_path: Path,
        target_label_path: Path,
    ) -> dict[str, Any]:
        return {
            "event": "oracle.annotation.completed",
            "label_task_id": label_task_event.label_task_id,
            "inference_id": label_task_event.inference_id,
            "source_image_uri": label_task_event.image_uri,
            "target_image_uri": self.path_resolver.relative_to_root(target_image_path),
            "target_label_uri": self.path_resolver.relative_to_root(target_label_path),
            "model_version": label_task_event.model_version,
            "min_conf": label_task_event.min_conf,
            "threshold": label_task_event.threshold,
            "created_at": self.clock.now(),
            "source_event": label_task_event.model_dump(mode="json"),
        }


class FeedbackDataBuildEventFactory:
    def create(self) -> dict[str, Any]:
        return {
            "event": "data.build",
            "trigger": "feedback",
            "raw_uri": "data/raw",
            "params": {
                "val_frac": 0.15,
                "test_frac": 0.15,
                "seed": 42,
            },
        }


class CompleteOracleAnnotationUseCase:
    def __init__(
        self,
        *,
        sample_store: AnnotatedSampleStore,
        record_factory: AnnotationRecordFactory,
        data_build_factory: DataBuildEventFactory,
        annotation_log: JsonLineStore,
        annotation_log_file: Path,
        publisher: QueuePublisher,
    ) -> None:
        self.sample_store = sample_store
        self.record_factory = record_factory
        self.data_build_factory = data_build_factory
        self.annotation_log = annotation_log
        self.annotation_log_file = annotation_log_file
        self.publisher = publisher

    def execute(self, channel: Any, label_task_event: LabelTaskEvent) -> None:
        target_image_path, target_label_path = self.sample_store.store(label_task_event)
        annotation_record = self.record_factory.create(
            label_task_event=label_task_event,
            target_image_path=target_image_path,
            target_label_path=target_label_path,
        )

        self.annotation_log.append(self.annotation_log_file, annotation_record)

        print("[Oracle Annotation Worker] Oracle annotation completed")
        print(f"  target_image={target_image_path}")
        print(f"  target_label={target_label_path}")
        print(f"  annotation_log={self.annotation_log_file}")

        self.publisher.publish(
            channel=channel,
            queue=DATA_BUILD_QUEUE,
            message=self.data_build_factory.create(),
        )

        print(
            "[Oracle Annotation Worker] Published feedback data build event "
            f"to {DATA_BUILD_QUEUE}"
        )


class OracleWorkerMessageHandler:
    def __init__(self, parser: JsonBodyParser, use_case: CompleteOracleAnnotationUseCase) -> None:
        self.parser = parser
        self.use_case = use_case

    def handle(self, channel: Any, body: bytes) -> None:
        print("\n[Oracle Annotation Worker] Received label task")
        raw_message = self.parser.parse(body)
        label_task_event = LabelTaskEvent.model_validate(raw_message)

        print("[Oracle Annotation Worker] Validated input event:")
        print(label_task_event.model_dump(mode="json"))

        self.use_case.execute(channel, label_task_event)


def build_handler() -> OracleWorkerMessageHandler:
    config = OracleAnnotationWorkerConfig()
    clock = SystemClock()
    path_resolver = ProjectPathResolver(ROOT_DIR)
    label_finder = CompositeOracleLabelFinder(
        candidate_dirs=[
            config.oracle_labels_dir,
            ROOT_DIR / "data" / "raw" / "labels",
            ROOT_DIR / "data" / "labels",
            ROOT_DIR / "storage" / "datasets" / "labels",
        ]
    )

    use_case = CompleteOracleAnnotationUseCase(
        sample_store=RawFolderAnnotatedSampleStore(
            path_resolver=path_resolver,
            label_finder=label_finder,
            raw_images_dir=config.raw_images_dir,
            raw_labels_dir=config.raw_labels_dir,
        ),
        record_factory=OracleAnnotationRecordFactory(
            path_resolver=path_resolver,
            clock=clock,
        ),
        data_build_factory=FeedbackDataBuildEventFactory(),
        annotation_log=LocalJsonLineStore(),
        annotation_log_file=config.annotation_log_file,
        publisher=RabbitMqPublisher(),
    )

    return OracleWorkerMessageHandler(
        parser=RabbitMqJsonBodyParser(),
        use_case=use_case,
    )


def main() -> None:
    app = RabbitMqWorkerApp(
        worker_name="Oracle Annotation Worker",
        input_queue=LABEL_TASK_QUEUE,
        queues_to_declare=QUEUES,
        handler=build_handler(),
    )
    app.start()


if __name__ == "__main__":
    main()
