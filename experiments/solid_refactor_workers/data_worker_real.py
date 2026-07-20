from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.contracts.messages import DataBuildMessage, DatasetCounts, TrainRunEvent
from src.workers.solid_runtime import (
    Clock,
    JsonBodyParser,
    JsonDocumentStore,
    JsonLineStore,
    LocalJsonDocumentStore,
    LocalJsonLineStore,
    PathResolver,
    ProcessRunner,
    ProjectPathResolver,
    QueuePublisher,
    RabbitMqJsonBodyParser,
    RabbitMqPublisher,
    RabbitMqWorkerApp,
    SubprocessCommandRunner,
    SystemClock,
    TimestampUuidVersionFactory,
    VersionFactory,
    configure_project_root,
)


ROOT_DIR = configure_project_root(__file__)

DATA_BUILD_QUEUE = "q.data.build"
TRAIN_RUN_QUEUE = "q.train.run"

CLASSES = ["RBC", "WBC", "Platelets"]

QUEUES = [
    DATA_BUILD_QUEUE,
    TRAIN_RUN_QUEUE,
    "q.model.promoted",
    "q.infer.request",
    "q.infer.result",
    "q.label.task",
]


class DatasetInspector(Protocol):
    def count_images(self, dataset_dir: Path, split: str) -> int:
        ...


class DatasetBuilder(Protocol):
    def build(self, data_build_message: DataBuildMessage) -> "DatasetBuildResult":
        ...


class AnnotationProgressTracker(Protocol):
    def snapshot(self) -> "AnnotationProgress":
        ...

    def mark_dataset_built(self, dataset_version: str, oracle_annotation_count: int) -> None:
        ...


@dataclass(frozen=True)
class DataWorkerConfig:
    classes: list[str]
    oracle_annotation_log_file: Path = ROOT_DIR / "storage" / "oracle_annotations" / "annotations.jsonl"
    data_worker_state_file: Path = ROOT_DIR / "storage" / "datasets" / "_data_worker_state.json"


@dataclass(frozen=True)
class AnnotationProgress:
    added_this_cycle: int
    current_oracle_annotation_count: int
    previous_oracle_annotation_count: int


@dataclass(frozen=True)
class DatasetBuildResult:
    dataset_version: str
    dataset_dir: Path
    counts: DatasetCounts


class YoloDatasetInspector:
    def count_images(self, dataset_dir: Path, split: str) -> int:
        images_dir = dataset_dir / "images" / split
        if not images_dir.exists():
            return 0

        return sum(
            len(list(images_dir.glob(extension)))
            for extension in ["*.jpg", "*.jpeg", "*.png"]
        )


class JsonFileAnnotationProgressTracker:
    def __init__(
        self,
        *,
        annotation_log_file: Path,
        state_file: Path,
        json_lines: JsonLineStore,
        json_documents: JsonDocumentStore,
        clock: Clock,
    ) -> None:
        self.annotation_log_file = annotation_log_file
        self.state_file = state_file
        self.json_lines = json_lines
        self.json_documents = json_documents
        self.clock = clock

    def _read_state(self) -> dict[str, Any]:
        state = self.json_documents.read_optional(self.state_file)
        if state is None:
            return {
                "last_oracle_annotation_count": 0,
                "last_dataset_version": None,
            }
        return state

    def snapshot(self) -> AnnotationProgress:
        state = self._read_state()
        previous_count = int(state.get("last_oracle_annotation_count", 0))
        current_count = self.json_lines.count_non_empty_lines(self.annotation_log_file)

        return AnnotationProgress(
            added_this_cycle=max(0, current_count - previous_count),
            current_oracle_annotation_count=current_count,
            previous_oracle_annotation_count=previous_count,
        )

    def mark_dataset_built(self, dataset_version: str, oracle_annotation_count: int) -> None:
        self.json_documents.write_atomic(
            self.state_file,
            {
                "last_dataset_version": dataset_version,
                "last_oracle_annotation_count": oracle_annotation_count,
                "updated_at": self.clock.now(),
            },
        )


class PrepDataScriptDatasetBuilder:
    def __init__(
        self,
        *,
        root_dir: Path,
        path_resolver: PathResolver,
        version_factory: VersionFactory,
        process_runner: ProcessRunner,
        inspector: DatasetInspector,
    ) -> None:
        self.root_dir = root_dir
        self.path_resolver = path_resolver
        self.version_factory = version_factory
        self.process_runner = process_runner
        self.inspector = inspector

    def build(self, data_build_message: DataBuildMessage) -> DatasetBuildResult:
        dataset_version = self.version_factory.make()
        dataset_dir = self.root_dir / "storage" / "datasets" / dataset_version
        raw_dir = self.path_resolver.resolve(data_build_message.raw_uri)

        print("[Data Worker Real] Building dataset")
        print(f"  raw_dir={raw_dir}")
        print(f"  dataset_dir={dataset_dir}")

        command = [
            sys.executable,
            str(self.root_dir / "src" / "prep_data.py"),
            "--raw",
            str(raw_dir),
            "--out",
            str(dataset_dir),
            "--val",
            str(data_build_message.params.val_frac),
            "--test",
            str(data_build_message.params.test_frac),
            "--seed",
            str(data_build_message.params.seed),
        ]

        self.process_runner.run(command, cwd=self.root_dir)

        counts = DatasetCounts(
            train=self.inspector.count_images(dataset_dir, "train"),
            val=self.inspector.count_images(dataset_dir, "val"),
            test=self.inspector.count_images(dataset_dir, "test"),
        )

        return DatasetBuildResult(
            dataset_version=dataset_version,
            dataset_dir=dataset_dir,
            counts=counts,
        )


class DatasetMetadataWriter:
    def __init__(self, *, path_resolver: PathResolver, clock: Clock, classes: list[str]) -> None:
        self.path_resolver = path_resolver
        self.clock = clock
        self.classes = classes

    def write(
        self,
        *,
        data_build_message: DataBuildMessage,
        build_result: DatasetBuildResult,
        progress: AnnotationProgress,
    ) -> None:
        raw_dir = self.path_resolver.resolve(data_build_message.raw_uri)
        dataset_uri = self.path_resolver.relative_to_root(build_result.dataset_dir)

        metadata = {
            "dataset_version": build_result.dataset_version,
            "dataset_uri": dataset_uri,
            "raw_uri": data_build_message.raw_uri,
            "raw_dir": str(raw_dir),
            "classes": self.classes,
            "counts": build_result.counts.model_dump(mode="json"),
            "added_this_cycle": progress.added_this_cycle,
            "oracle_annotation_count": {
                "previous": progress.previous_oracle_annotation_count,
                "current": progress.current_oracle_annotation_count,
            },
            "created_at": self.clock.now(),
            "source_event": data_build_message.model_dump(mode="json"),
        }

        metadata_file = build_result.dataset_dir / "metadata.json"
        LocalJsonDocumentStore().write_atomic(metadata_file, metadata)
        print(f"[Data Worker Real] Dataset metadata written to {metadata_file}")


class TrainRunEventFactory:
    def __init__(self, *, path_resolver: PathResolver, clock: Clock, classes: list[str]) -> None:
        self.path_resolver = path_resolver
        self.clock = clock
        self.classes = classes

    def create(
        self,
        *,
        data_build_message: DataBuildMessage,
        build_result: DatasetBuildResult,
        progress: AnnotationProgress,
    ) -> TrainRunEvent:
        return TrainRunEvent(
            run_request_id=f"train-{TimestampUuidVersionFactory('run').make().split('-', 1)[1]}",
            dataset_version=build_result.dataset_version,
            dataset_uri=self.path_resolver.relative_to_root(build_result.dataset_dir),
            classes=self.classes,
            counts=build_result.counts,
            added_this_cycle=progress.added_this_cycle,
            created_at=self.clock.now(),
            source_event=data_build_message.model_dump(mode="json"),
        )


class BuildDatasetUseCase:
    def __init__(
        self,
        *,
        progress_tracker: AnnotationProgressTracker,
        dataset_builder: DatasetBuilder,
        metadata_writer: DatasetMetadataWriter,
        train_event_factory: TrainRunEventFactory,
        publisher: QueuePublisher,
    ) -> None:
        self.progress_tracker = progress_tracker
        self.dataset_builder = dataset_builder
        self.metadata_writer = metadata_writer
        self.train_event_factory = train_event_factory
        self.publisher = publisher

    def execute(self, channel: Any, data_build_message: DataBuildMessage) -> None:
        progress = self.progress_tracker.snapshot()

        print("[Data Worker Real] Annotation progress:")
        print(f"  previous_oracle_annotation_count={progress.previous_oracle_annotation_count}")
        print(f"  current_oracle_annotation_count={progress.current_oracle_annotation_count}")
        print(f"  added_this_cycle={progress.added_this_cycle}")

        build_result = self.dataset_builder.build(data_build_message)
        self.metadata_writer.write(
            data_build_message=data_build_message,
            build_result=build_result,
            progress=progress,
        )

        train_event = self.train_event_factory.create(
            data_build_message=data_build_message,
            build_result=build_result,
            progress=progress,
        )

        self.publisher.publish(
            channel=channel,
            queue=TRAIN_RUN_QUEUE,
            message=train_event.model_dump(mode="json"),
        )

        self.progress_tracker.mark_dataset_built(
            dataset_version=build_result.dataset_version,
            oracle_annotation_count=progress.current_oracle_annotation_count,
        )

        print(f"[Data Worker Real] Dataset version created: {build_result.dataset_version}")
        print(f"[Data Worker Real] Counts: {build_result.counts.model_dump(mode='json')}")
        print(f"[Data Worker Real] Added this cycle: {progress.added_this_cycle}")
        print(f"[Data Worker Real] Published train event to {TRAIN_RUN_QUEUE}")


class DataWorkerMessageHandler:
    def __init__(self, parser: JsonBodyParser, use_case: BuildDatasetUseCase) -> None:
        self.parser = parser
        self.use_case = use_case

    def handle(self, channel: Any, body: bytes) -> None:
        print("\n[Data Worker Real] Received data build request")
        raw_message = self.parser.parse(body)
        data_build_message = DataBuildMessage.model_validate(raw_message)

        print("[Data Worker Real] Validated input event:")
        print(data_build_message.model_dump(mode="json"))

        self.use_case.execute(channel, data_build_message)


def build_handler() -> DataWorkerMessageHandler:
    config = DataWorkerConfig(classes=CLASSES)
    clock = SystemClock()
    path_resolver = ProjectPathResolver(ROOT_DIR)
    json_documents = LocalJsonDocumentStore()
    json_lines = LocalJsonLineStore()

    use_case = BuildDatasetUseCase(
        progress_tracker=JsonFileAnnotationProgressTracker(
            annotation_log_file=config.oracle_annotation_log_file,
            state_file=config.data_worker_state_file,
            json_lines=json_lines,
            json_documents=json_documents,
            clock=clock,
        ),
        dataset_builder=PrepDataScriptDatasetBuilder(
            root_dir=ROOT_DIR,
            path_resolver=path_resolver,
            version_factory=TimestampUuidVersionFactory("ds"),
            process_runner=SubprocessCommandRunner(),
            inspector=YoloDatasetInspector(),
        ),
        metadata_writer=DatasetMetadataWriter(
            path_resolver=path_resolver,
            clock=clock,
            classes=config.classes,
        ),
        train_event_factory=TrainRunEventFactory(
            path_resolver=path_resolver,
            clock=clock,
            classes=config.classes,
        ),
        publisher=RabbitMqPublisher(),
    )

    return DataWorkerMessageHandler(
        parser=RabbitMqJsonBodyParser(),
        use_case=use_case,
    )


def main() -> None:
    app = RabbitMqWorkerApp(
        worker_name="Data Worker Real",
        input_queue=DATA_BUILD_QUEUE,
        queues_to_declare=QUEUES,
        handler=build_handler(),
    )
    app.start()


if __name__ == "__main__":
    main()
