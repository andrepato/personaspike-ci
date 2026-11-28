# personaspike-ci

Sources-only mirror of the PersonaSpike app tree (private repo:
`andrepato/personaspike`) whose only job is the macOS CI build.

From Build 9 the app links **MLX** (on-device LoRA training engine,
`Sources/LoRATrainer`). mlx-swift compiles its Metal shaders with
Apple's `metal` tool, which exists only on macOS — so the unsigned
`PersonaSpike.app` is built here on a `macos-26` runner with xtool
(`PERSONASPIKE_WITH_MLX=1`), and signing + App Store Connect upload
happen on the local pipeline (zsign with the App Store profile,
`prepare_persona.py` / `upload_persona.py` in the private repo).

Layout = the app tree root: `Package.swift`, `xtool.yml`,
`Sources/` (CLlama, CSDiffusion, PersonaSpikeApp, LoRATrainer),
`ci/` (Info.plist, the CLlama `default.metallib`, and
`clip_merges.txt` — the CLIP BPE merges the trainer's tokenizer
loads, extracted from the vendored sd.cpp tokenizer data).

Workflow: `.github/workflows/build-personaspike.yml`
(workflow_dispatch or push to main) → artifact
`PersonaSpike-app-unsigned` (30-day retention).
