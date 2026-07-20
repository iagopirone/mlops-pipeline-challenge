# SOLID Refactor Proposal

This folder contains an experimental refactoring of the original workers using SOLID principles.

The goal is to improve separation of concerns, extensibility, testability, and dependency management without replacing the validated demo implementation.

The current demo workers remain in `src/workers/`. This version is intended as an architectural improvement proposal and should be validated end-to-end before replacing the current implementation.

See: [`../../docs/solid_refactor_report.md`](../../docs/solid_refactor_report.md).

## Files

- `solid_runtime.py`: shared runtime/adapters/protocols for RabbitMQ, JSON stores, path resolution, subprocess execution and version generation.
- `data_worker_real.py`: refactored Data Worker.
- `train_worker_real.py`: refactored Train Worker.
- `infer_worker_real.py`: refactored Inference Worker.
- `collect_worker_real.py`: refactored Collect Worker.
- `oracle_annotation_worker.py`: refactored Oracle Annotation Worker.

## Status

This is not the active runtime implementation. It is a documented architectural proposal based on SOLID.
