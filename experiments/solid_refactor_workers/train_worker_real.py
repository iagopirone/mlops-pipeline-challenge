from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.contracts.messages import ModelMetrics, ModelPromotedEvent, TrainRunEvent
from src.workers.solid_runtime import (
    Clock,
    JsonBodyParser,
    JsonDocumentStore,
    LocalJsonDocumentStore,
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

TRAIN_RUN_QUEUE = "q.train.run"
MODEL_PROMOTED_QUEUE = "q.model.promoted"

QUEUES = [
    TRAIN_RUN_QUEUE,
    MODEL_PROMOTED_QUEUE,
    "q.data.build",
    "q.infer.request",
    "q.infer.result",
    "q.label.task",
]


class CheckpointResolver(Protocol):
    def resolve(self) -> "CheckpointReference":
        ...


class TrainingExecutor(Protocol):
    def execute(self, train_run_event: TrainRunEvent, model_version: str) -> "TrainingResult":
        ...


class QualityGate(Protocol):
    @property
    def baseline(self) -> float:
        ...

    def is_approved(self, map50: float) -> bool:
        ...


class ModelArtifactRegistry(Protocol):
    def register(self, model_version: str, weights_dir: Path) -> Path:
        ...


@dataclass(frozen=True)
class TrainWorkerConfig:
    default_base_model_version: str = "v0"
    default_base_model_uri: str = "models/v0"
    baseline_map50: float = 0.50
    production_pointer_file: Path = ROOT_DIR / "storage" / "models" / "production.json"
    epochs: int = 1
    imgsz: int = 640
    batch: int = 8


@dataclass(frozen=True)
class CheckpointReference:
    model_version: str
    checkpoint_path: Path


@dataclass(frozen=True)
class TrainingResult:
    map50: float
    weights_dir: Path
    base_model_version: str


class ProductionPointerStore:
    def __init__(self, *, file_path: Path, json_store: JsonDocumentStore, clock: Clock) -> None:
        self.file_path = file_path
        self.json_store = json_store
        self.clock = clock

    def read(self) -> dict[str, Any] | None:
        return self.json_store.read_optional(self.file_path)

    def write(self, model_promoted_event: ModelPromotedEvent) -> None:
        pointer = {
            "model_version": model_promoted_event.model_version,
            "model_uri": model_promoted_event.model_uri,
            "dataset_version": model_promoted_event.dataset_version,
            "metrics": model_promoted_event.metrics.model_dump(mode="json"),
            "baseline": model_promoted_event.baseline,
            "base_model": model_promoted_event.base_model,
            "updated_at": self.clock.now(),
        }
        self.json_store.write_atomic(self.file_path, pointer)
        print(f"[Train Worker Real] Updated production pointer at {self.file_path}")


class ProductionOrDefaultCheckpointResolver:
    def __init__(
        self,
        *,
        pointer_store: ProductionPointerStore,
        path_resolver: PathResolver,
        default_model_version: str,
        default_model_uri: str,
    ) -> None:
        self.pointer_store = pointer_store
        self.path_resolver = path_resolver
        self.default_model_version = default_model_version
        self.default_model_uri = default_model_uri

    def resolve(self) -> CheckpointReference:
        pointer = self.pointer_store.read()

        if pointer is None:
            return CheckpointReference(
                model_version=self.default_model_version,
                checkpoint_path=self.path_resolver.resolve(self.default_model_uri) / "best.pt",
            )

        model_version = pointer["model_version"]
        model_uri = pointer["model_uri"]
        checkpoint_path = self.path_resolver.resolve(model_uri) / "best.pt"

        if checkpoint_path.exists():
            return CheckpointReference(model_version=model_version, checkpoint_path=checkpoint_path)

        print(
            "[Train Worker Real] Warning: production checkpoint not found. "
            "Falling back to v0."
        )
        return CheckpointReference(
            model_version=self.default_model_version,
            checkpoint_path=self.path_resolver.resolve(self.default_model_uri) / "best.pt",
        )


class TrainStdoutMap50Parser:
    def parse(self, train_stdout: str) -> float:
        match = re.search(r"TEST\s+mAP50=([0-9.]+)", train_stdout)
        if match is None:
            raise ValueError("Could not find TEST mAP50 in train.py output")
        return float(match.group(1))


class TrainScriptExecutor:
    def __init__(
        self,
        *,
        root_dir: Path,
        path_resolver: PathResolver,
        checkpoint_resolver: CheckpointResolver,
        process_runner: ProcessRunner,
        map50_parser: TrainStdoutMap50Parser,
        epochs: int,
        imgsz: int,
        batch: int,
    ) -> None:
        self.root_dir = root_dir
        self.path_resolver = path_resolver
        self.checkpoint_resolver = checkpoint_resolver
        self.process_runner = process_runner
        self.map50_parser = map50_parser
        self.epochs = epochs
        self.imgsz = imgsz
        self.batch = batch

    def execute(self, train_run_event: TrainRunEvent, model_version: str) -> TrainingResult:
        dataset_dir = self.path_resolver.resolve(train_run_event.dataset_uri)
        data_yaml = dataset_dir / "data.yaml"

        if not data_yaml.exists():
            raise FileNotFoundError(f"Dataset data.yaml not found: {data_yaml}")

        checkpoint = self.checkpoint_resolver.resolve()

        print("[Train Worker Real] Starting training")
        print(f"  dataset_version={train_run_event.dataset_version}")
        print(f"  dataset_uri={train_run_event.dataset_uri}")
        print(f"  data_yaml={data_yaml}")
        print(f"  base_model_version={checkpoint.model_version}")
        print(f"  base_model_path={checkpoint.checkpoint_path}")
        print(f"  epochs={self.epochs}")

        command = [
            sys.executable,
            str(self.root_dir / "src" / "train.py"),
            "--data",
            str(data_yaml),
            "--base",
            str(checkpoint.checkpoint_path),
            "--epochs",
            str(self.epochs),
            "--imgsz",
            str(self.imgsz),
            "--batch",
            str(self.batch),
            "--name",
            model_version,
        ]

        result = self.process_runner.run(
            command,
            cwd=self.root_dir,
            capture_output=True,
        )

        print("[Train Worker Real] train.py stdout:")
        print(result.stdout)

        if result.stderr:
            print("[Train Worker Real] train.py stderr:")
            print(result.stderr)

        return TrainingResult(
            map50=self.map50_parser.parse(result.stdout),
            weights_dir=self.root_dir / "runs" / model_version / "weights",
            base_model_version=checkpoint.model_version,
        )


@dataclass(frozen=True)
class Map50QualityGate:
    minimum_map50: float

    @property
    def baseline(self) -> float:
        return self.minimum_map50

    def is_approved(self, map50: float) -> bool:
        return map50 >= self.minimum_map50


class LocalModelArtifactRegistry:
    def __init__(self, *, root_dir: Path) -> None:
        self.root_dir = root_dir

    def register(self, model_version: str, weights_dir: Path) -> Path:
        best_pt = weights_dir / "best.pt"
        best_onnx = weights_dir / "best.onnx"

        if not best_pt.exists():
            raise FileNotFoundError(f"best.pt not found: {best_pt}")

        model_dir = self.root_dir / "storage" / "models" / model_version
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, model_dir / "best.pt")

        if best_onnx.exists():
            shutil.copy2(best_onnx, model_dir / "best.onnx")
        else:
            print(f"[Train Worker Real] Warning: best.onnx not found at {best_onnx}")

        return model_dir


class ModelPromotedEventFactory:
    def __init__(self, *, path_resolver: PathResolver, quality_gate: QualityGate, clock: Clock) -> None:
        self.path_resolver = path_resolver
        self.quality_gate = quality_gate
        self.clock = clock

    def create(
        self,
        *,
        train_run_event: TrainRunEvent,
        model_version: str,
        model_dir: Path,
        map50: float,
        base_model_version: str,
    ) -> ModelPromotedEvent:
        return ModelPromotedEvent(
            model_version=model_version,
            base_model=base_model_version,
            model_uri=self.path_resolver.relative_to_root(model_dir),
            dataset_version=train_run_event.dataset_version,
            metrics=ModelMetrics(
                mAP50=map50,
                per_class={},
            ),
            baseline=self.quality_gate.baseline,
            promoted=True,
            created_at=self.clock.now(),
            source_event=train_run_event.model_dump(mode="json"),
        )


class TrainAndPromoteModelUseCase:
    def __init__(
        self,
        *,
        version_factory: VersionFactory,
        training_executor: TrainingExecutor,
        quality_gate: QualityGate,
        artifact_registry: ModelArtifactRegistry,
        promoted_event_factory: ModelPromotedEventFactory,
        pointer_store: ProductionPointerStore,
        publisher: QueuePublisher,
    ) -> None:
        self.version_factory = version_factory
        self.training_executor = training_executor
        self.quality_gate = quality_gate
        self.artifact_registry = artifact_registry
        self.promoted_event_factory = promoted_event_factory
        self.pointer_store = pointer_store
        self.publisher = publisher

    def execute(self, channel: Any, train_run_event: TrainRunEvent) -> None:
        model_version = self.version_factory.make()
        training_result = self.training_executor.execute(train_run_event, model_version)

        print(f"[Train Worker Real] TEST mAP50={training_result.map50:.4f}")
        print(f"[Train Worker Real] Baseline mAP50={self.quality_gate.baseline:.4f}")

        if not self.quality_gate.is_approved(training_result.map50):
            print("[Train Worker Real] Model did not pass the quality gate")
            print("[Train Worker Real] No model.promoted event was published")
            return

        model_dir = self.artifact_registry.register(
            model_version=model_version,
            weights_dir=training_result.weights_dir,
        )

        promoted_event = self.promoted_event_factory.create(
            train_run_event=train_run_event,
            model_version=model_version,
            model_dir=model_dir,
            map50=training_result.map50,
            base_model_version=training_result.base_model_version,
        )

        self.pointer_store.write(promoted_event)
        self.publisher.publish(
            channel=channel,
            queue=MODEL_PROMOTED_QUEUE,
            message=promoted_event.model_dump(mode="json"),
        )

        print("[Train Worker Real] Model passed the quality gate")
        print(f"[Train Worker Real] Model registered at {model_dir}")
        print(f"[Train Worker Real] Published model event to {MODEL_PROMOTED_QUEUE}")


class TrainWorkerMessageHandler:
    def __init__(self, parser: JsonBodyParser, use_case: TrainAndPromoteModelUseCase) -> None:
        self.parser = parser
        self.use_case = use_case

    def handle(self, channel: Any, body: bytes) -> None:
        print("\n[Train Worker Real] Received train request")
        raw_message = self.parser.parse(body)
        train_run_event = TrainRunEvent.model_validate(raw_message)

        print("[Train Worker Real] Validated input event:")
        print(train_run_event.model_dump(mode="json"))

        self.use_case.execute(channel, train_run_event)


def build_handler() -> TrainWorkerMessageHandler:
    config = TrainWorkerConfig()
    clock = SystemClock()
    path_resolver = ProjectPathResolver(ROOT_DIR)
    json_store = LocalJsonDocumentStore()
    pointer_store = ProductionPointerStore(
        file_path=config.production_pointer_file,
        json_store=json_store,
        clock=clock,
    )
    checkpoint_resolver = ProductionOrDefaultCheckpointResolver(
        pointer_store=pointer_store,
        path_resolver=path_resolver,
        default_model_version=config.default_base_model_version,
        default_model_uri=config.default_base_model_uri,
    )
    quality_gate = Map50QualityGate(config.baseline_map50)

    use_case = TrainAndPromoteModelUseCase(
        version_factory=TimestampUuidVersionFactory("model"),
        training_executor=TrainScriptExecutor(
            root_dir=ROOT_DIR,
            path_resolver=path_resolver,
            checkpoint_resolver=checkpoint_resolver,
            process_runner=SubprocessCommandRunner(),
            map50_parser=TrainStdoutMap50Parser(),
            epochs=config.epochs,
            imgsz=config.imgsz,
            batch=config.batch,
        ),
        quality_gate=quality_gate,
        artifact_registry=LocalModelArtifactRegistry(root_dir=ROOT_DIR),
        promoted_event_factory=ModelPromotedEventFactory(
            path_resolver=path_resolver,
            quality_gate=quality_gate,
            clock=clock,
        ),
        pointer_store=pointer_store,
        publisher=RabbitMqPublisher(),
    )

    return TrainWorkerMessageHandler(
        parser=RabbitMqJsonBodyParser(),
        use_case=use_case,
    )


def main() -> None:
    app = RabbitMqWorkerApp(
        worker_name="Train Worker Real",
        input_queue=TRAIN_RUN_QUEUE,
        queues_to_declare=QUEUES,
        handler=build_handler(),
    )
    app.start()


if __name__ == "__main__":
    main()
