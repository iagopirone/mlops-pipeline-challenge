from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import cv2

from src.contracts.messages import Detection, InferRequestEvent, InferResultEvent
from src.infer import Detector
from src.workers.solid_runtime import (
    Clock,
    JsonBodyParser,
    JsonDocumentStore,
    LocalJsonDocumentStore,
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

INFER_REQUEST_QUEUE = "q.infer.request"
INFER_RESULT_QUEUE = "q.infer.result"

QUEUES = [
    INFER_REQUEST_QUEUE,
    INFER_RESULT_QUEUE,
]


class ActiveModelProvider(Protocol):
    def ensure_latest_model(self) -> "LoadedModel":
        ...


class ImageReader(Protocol):
    def read(self, image_path: Path) -> Any:
        ...


class InferenceResultStore(Protocol):
    def save(self, infer_result_event: InferResultEvent) -> None:
        ...


@dataclass(frozen=True)
class InferenceWorkerConfig:
    default_model_version: str = "v0"
    default_model_uri: str = "models/v0"
    production_pointer_file: Path = ROOT_DIR / "storage" / "models" / "production.json"
    conf_threshold: float = 0.25
    results_dir: Path = ROOT_DIR / "storage" / "inference_results"

    @property
    def results_file(self) -> Path:
        return self.results_dir / "results.jsonl"


@dataclass(frozen=True)
class ProductionModelPointer:
    model_version: str
    model_uri: str


@dataclass(frozen=True)
class LoadedModel:
    model_version: str
    model_uri: str
    model_path: Path
    detector: Detector


class ProductionPointerReader:
    def __init__(
        self,
        *,
        file_path: Path,
        json_store: JsonDocumentStore,
        default_model_version: str,
        default_model_uri: str,
    ) -> None:
        self.file_path = file_path
        self.json_store = json_store
        self.default_model_version = default_model_version
        self.default_model_uri = default_model_uri

    def read(self) -> ProductionModelPointer:
        pointer = self.json_store.read_optional(self.file_path)

        if pointer is None:
            return ProductionModelPointer(
                model_version=self.default_model_version,
                model_uri=self.default_model_uri,
            )

        if "model_version" not in pointer or "model_uri" not in pointer:
            raise ValueError(f"Invalid production pointer: {self.file_path}")

        return ProductionModelPointer(
            model_version=pointer["model_version"],
            model_uri=pointer["model_uri"],
        )


class OnnxModelPathResolver:
    def __init__(self, path_resolver: PathResolver) -> None:
        self.path_resolver = path_resolver

    def resolve(self, model_uri: str) -> Path:
        model_path = self.path_resolver.resolve(model_uri) / "best.onnx"
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        return model_path


class DetectorFactory:
    def __init__(self, conf_threshold: float) -> None:
        self.conf_threshold = conf_threshold

    def create(self, model_path: Path) -> Detector:
        return Detector(str(model_path), conf=self.conf_threshold)


class CachedActiveModelProvider:
    def __init__(
        self,
        *,
        pointer_reader: ProductionPointerReader,
        model_path_resolver: OnnxModelPathResolver,
        detector_factory: DetectorFactory,
    ) -> None:
        self.pointer_reader = pointer_reader
        self.model_path_resolver = model_path_resolver
        self.detector_factory = detector_factory
        self.loaded_model: LoadedModel | None = None

    def ensure_latest_model(self) -> LoadedModel:
        pointer = self.pointer_reader.read()

        if self.loaded_model is None:
            return self._load(pointer)

        model_changed = (
            pointer.model_version != self.loaded_model.model_version
            or pointer.model_uri != self.loaded_model.model_uri
        )

        if model_changed:
            print("[Inference Worker Real] Production model changed. Reloading...")
            return self._load(pointer)

        print("[Inference Worker Real] Active model is already up to date")
        return self.loaded_model

    def _load(self, pointer: ProductionModelPointer) -> LoadedModel:
        model_path = self.model_path_resolver.resolve(pointer.model_uri)

        print("[Inference Worker Real] Loading model")
        print(f"  model_version={pointer.model_version}")
        print(f"  model_uri={pointer.model_uri}")
        print(f"  model_path={model_path}")

        self.loaded_model = LoadedModel(
            model_version=pointer.model_version,
            model_uri=pointer.model_uri,
            model_path=model_path,
            detector=self.detector_factory.create(model_path),
        )

        print("[Inference Worker Real] Model loaded successfully")
        return self.loaded_model


class OpenCvImageReader:
    def read(self, image_path: Path) -> Any:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return image


class JsonlInferenceResultStore:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    def save(self, infer_result_event: InferResultEvent) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(infer_result_event.model_dump(mode="json")) + "\n")


class DetectionNormalizer:
    def normalize(self, raw_detection: dict[str, Any]) -> Detection:
        return Detection(
            cls=str(raw_detection["cls"]),
            conf=float(raw_detection["conf"]),
            box=[float(value) for value in raw_detection["box"]],
        )


class InferResultEventFactory:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    def create(
        self,
        *,
        infer_request_event: InferRequestEvent,
        loaded_model: LoadedModel,
        detections: list[Detection],
        latency_ms: float,
    ) -> InferResultEvent:
        min_conf = min((detection.conf for detection in detections), default=0.0)

        return InferResultEvent(
            inference_id=f"inf-{uuid4().hex[:8]}",
            model_version=loaded_model.model_version,
            status="success",
            image_uri=infer_request_event.image_uri,
            latency_ms=latency_ms,
            min_conf=min_conf,
            ts=self.clock.now(),
            detections=detections,
            source_event=infer_request_event.model_dump(mode="json"),
        )


class RunInferenceUseCase:
    def __init__(
        self,
        *,
        active_model_provider: ActiveModelProvider,
        path_resolver: PathResolver,
        image_reader: ImageReader,
        detection_normalizer: DetectionNormalizer,
        result_factory: InferResultEventFactory,
        result_store: InferenceResultStore,
        publisher: QueuePublisher,
    ) -> None:
        self.active_model_provider = active_model_provider
        self.path_resolver = path_resolver
        self.image_reader = image_reader
        self.detection_normalizer = detection_normalizer
        self.result_factory = result_factory
        self.result_store = result_store
        self.publisher = publisher

    def execute(self, channel: Any, infer_request_event: InferRequestEvent) -> None:
        loaded_model = self.active_model_provider.ensure_latest_model()
        image_path = self.path_resolver.resolve(infer_request_event.image_uri)

        print("[Inference Worker Real] Running inference")
        print(f"  image_uri={infer_request_event.image_uri}")
        print(f"  image_path={image_path}")
        print(f"  active_model_version={loaded_model.model_version}")

        image = self.image_reader.read(image_path)
        start = time.perf_counter()
        raw_detections = loaded_model.detector(image)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        detections = [
            self.detection_normalizer.normalize(raw_detection)
            for raw_detection in raw_detections
        ]

        infer_result_event = self.result_factory.create(
            infer_request_event=infer_request_event,
            loaded_model=loaded_model,
            detections=detections,
            latency_ms=latency_ms,
        )

        self.publisher.publish(
            channel=channel,
            queue=INFER_RESULT_QUEUE,
            message=infer_result_event.model_dump(mode="json"),
        )
        self.result_store.save(infer_result_event)

        print(f"[Inference Worker Real] Published inference result to {INFER_RESULT_QUEUE}")
        print("[Inference Worker Real] Saved result to local JSONL store")
        print(f"[Inference Worker Real] detections={len(infer_result_event.detections)}")
        print(f"[Inference Worker Real] min_conf={infer_result_event.min_conf}")


class InferenceWorkerMessageHandler:
    def __init__(self, parser: JsonBodyParser, use_case: RunInferenceUseCase) -> None:
        self.parser = parser
        self.use_case = use_case

    def handle(self, channel: Any, body: bytes) -> None:
        print("\n[Inference Worker Real] Received inference request")
        raw_message = self.parser.parse(body)
        infer_request_event = InferRequestEvent.model_validate(raw_message)

        print("[Inference Worker Real] Validated inference request:")
        print(infer_request_event.model_dump(mode="json"))

        self.use_case.execute(channel, infer_request_event)


def build_handler() -> InferenceWorkerMessageHandler:
    config = InferenceWorkerConfig()
    path_resolver = ProjectPathResolver(ROOT_DIR)
    active_model_provider = CachedActiveModelProvider(
        pointer_reader=ProductionPointerReader(
            file_path=config.production_pointer_file,
            json_store=LocalJsonDocumentStore(),
            default_model_version=config.default_model_version,
            default_model_uri=config.default_model_uri,
        ),
        model_path_resolver=OnnxModelPathResolver(path_resolver),
        detector_factory=DetectorFactory(config.conf_threshold),
    )

    use_case = RunInferenceUseCase(
        active_model_provider=active_model_provider,
        path_resolver=path_resolver,
        image_reader=OpenCvImageReader(),
        detection_normalizer=DetectionNormalizer(),
        result_factory=InferResultEventFactory(SystemClock()),
        result_store=JsonlInferenceResultStore(config.results_file),
        publisher=RabbitMqPublisher(),
    )

    return InferenceWorkerMessageHandler(
        parser=RabbitMqJsonBodyParser(),
        use_case=use_case,
    )


def main() -> None:
    config = InferenceWorkerConfig()
    handler = build_handler()

    print("[Inference Worker Real] This worker does not consume q.model.promoted directly")
    print(f"[Inference Worker Real] It checks {config.production_pointer_file} before inference")

    app = RabbitMqWorkerApp(
        worker_name="Inference Worker Real",
        input_queue=INFER_REQUEST_QUEUE,
        queues_to_declare=QUEUES,
        handler=handler,
    )
    app.start()


if __name__ == "__main__":
    main()
