# ART + SPI simulator — source mirror

This is the source mirror of `ART_SPI_BIS_W_HANDOFF(2).zip`. Original physiological model and PPGA weights are retained. The public mirror intentionally omits fitted patient data, residual banks, case lists, parity inputs, archived trajectories, full verification manifests and patient-linked validation reports. Do not run it as a self-contained release. To execute, restore the original trusted archive into the ignored local runtime using [the simulator instructions](../README.md). The upstream README describes the complete original archive, not this public mirror.

**Important:** `art_spi/env.py` and `train_spi_ppo.py` implement the earlier 8-feature demonstration environment, not the final 18-feature PPO+PF experiment. Do not load either final policy into this environment. Original final `agents.evaluate` and trainer are still missing.

[Original simulator README](README_UPSTREAM.md) · [Research-only usage](../README.md)
