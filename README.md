# Basic 10 frozen source snapshot

[简体中文](README.zh-CN.md)

This directory preserves the G1/Dex3 Basic 10 source from experiment `20261205_0013_basic10_astra_approach`. It implements Astra approach editing and revision, fixed-command G placement, continuous GRPO rescue, and independent exact replay. The recorded campaign certified 49 of its 100 selected sources.

`launch_campaign.sh` is the original entry point. `campaign/` contains the campaign stages and `code_v2/` contains qualification, physical replay and observations. `baseline.json` records the runtime and SONIC model fingerprints. Verify the exact source bytes from this directory with:

```bash
sha256sum -c SOURCE_SHA256
```

## Replay prerequisites

The entry point resolves workspace-level paths from the original location `experiments/2026-12/05/20261205_0013_basic10_astra_approach/`. Run it only in a prepared HUMANO workspace with that layout and the recorded input dependencies:

- Native HUMANO assets, G1/Dex3 and the pinned SONIC 1.0 CPU runtime through `cap-sim/scripts/humano_python.sh`.
- The Basic source dataset and the qualified cohort from `20261204_2352_basic10_astra_approach/input_verification_v2`.
- The frozen G projector from experiment `20261201_1718`, the historical G record `20261203_2149_humano_basic10_unrestricted_g`, and GRPO dependencies from `20261203_2018_humano_basic10_5cm` and `20261106_0903_single_position_grpo_ab`.
- Codex CLI with the recorded Astra model for the planning stages.

The repository copy serves as a source reference. Running the campaign requires the local assets, command tapes, and experiment records listed above.
