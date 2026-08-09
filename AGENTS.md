# Repository guide

This repository is the public, infrastructure-neutral reproduction package for
TRAIL. Keep every committed path relative and every upstream model or dataset
revision pinned. Do not commit raw third-party images, checkpoints, activation
maps, credentials, machine names, scheduler files, or personal filesystem paths.

Run `uv run trail self-test`, `uv run pytest`, `uv run ruff check .`, the result
checksum check, and a repository-wide privacy/secret scan before publishing a
change. Inference must remain mask-blind: masks may be opened only by preparation
or evaluation code. New persistent result directories require a local
`reproduction.txt` and an entry in `DATA.md`.
