# Patient simulation / 환자 시뮬레이션

## Included source

`ART_Simulator/` mirrors the supplied ART + SPI continuous-fixed / joint BIS residual simulator: Eleveld-style BIS PK/PD, online particle filter assimilation, hemodynamics, residual replay, PPGA inference, SPI normalization, tests, and historical PPO example. The PPGA `checkpoint/B_drug/best.pt` and `spi_bundle/model.ts` are unchanged. Metadata server paths were replaced; donor IDs, patient-linked data and parity inputs were omitted. Original PPGA training notebook and full A1/A2 fitting pipeline are not supplied.

## Run the supplied simulator locally

From `research/`, with the original archive available and trusted:

```bash
python scripts/restore_simulator.py --archive "/path/to/ART_SPI_BIS_W_HANDOFF(2).zip"
cd private/ART_Simulator
python -m pip install -r requirements.spi.txt
python team_example.py
```

Use a separate Python 3.11/3.12 environment for this simulator (original torch 2.5.1); the final policy dependencies are in `research/requirements.txt` (torch 2.7.1). Quote archive paths containing spaces or parentheses. `private/` is ignored. The restore script checks the original archive hash and extracts the unmodified complete package, including its private data, parity fixture and manifests, into an ignored directory; never upload it. Only restore trusted archives because the simulator loads pickled states and TorchScript. Use `python verify_server.py` in the local runtime to run upstream checks. The published source mirror is for review; its files do not include required patient inputs.

## Compatibility

| | Supplied simulator example | Final PPO |
|---|---|---|
| Observation | 8 | 18 |
| Action | [0,1], 2 outputs | [-1,1] mapped to [0,1], 2 outputs |
| Cohort | 77/19/19 | 57/16/14 |
| Reward | earlier demonstration | final C-s0 / BIS10-s0 settings |

No final `agents.evaluate` implementation was supplied. Exact final-policy rollouts, original observation feature ordering and final reward implementation are not verified. The simulator source itself was tested separately using the original archive: case 3732, 1030 s initialized, 257 constant-handoff-rate control steps, 3600 s finished, finite BIS/MAP/HR/SPI throughout. Local test Python 3.13 / Torch 2.10 CPU, not the original pinned environment. This is a software smoke test, not clinical validation.

The supplied SPI runtime passes NaN for the unobserved rocuronium and remifentanil-50 channels (`art_spi/core.py::drug_rates`); the report describes these as model input channels, not controlled actions. This behavior has not been changed.

Original archive SHA-256: `d5e993c91b16e211b4cac53de37f9e2797a69417c3611e3967b8bf948d094cd3`.
