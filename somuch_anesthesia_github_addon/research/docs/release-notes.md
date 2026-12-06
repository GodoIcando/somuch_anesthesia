# Release preparation notes

## Included
- Exact original two SB3 model ZIPs (hashes in manifest); original final test paired aggregate report; original development aggregate CSVs; original developer analysis script and path-adapted test analysis; new archive-based Table 8 aggregation and integrity verification.
- Configuration JSONs copied from supplied archive with server output paths, timestamps, and case-ID lists omitted; actual final timestep count added from checkpoint metadata. `configs/test.json` uses repository-relative checkpoint paths.

## Not included
- Individual episode/patient CSVs, 168 individual simulation trajectory CSVs, patient-linked training logs and case-ID lists. Keep original archive locally; scripts read it directly. Although evaluation cases are from VitalDB, public redistribution permission was not checked.
- Original DOCX (contains student identifiers/contact details and private clinical-data figures), earlier experimental report and unavailable datasets.
- Added the supplied ART + SPI simulator source and original PPGA weights. Its 8-dimensional PPO example is not the final 18-dimensional environment. Final `agents.evaluate`, exact final training entry points and the complete A1/A2 fitting and PPGA training pipelines remain unavailable. Case lists, fitted inputs, residual banks, parity arrays and case-linked logs are omitted from the public mirror and can be restored from the original trusted archive locally.

## Publication review
- No license was assigned without authorization. Confirm code, checkpoint, dataset and third-party redistribution permissions before making repository public.
- SB3 ZIPs are unchanged and include optimizer and serialized training state (including last-observation fields). Review disclosure permissions for those fields as well. Load only trusted checkpoints.
- No clinical deployment, dosing recommendations or device integration. Research simulation only.
- `analysis/analyze_e2s45.py` is historical development analysis and needs original experiment files not included here; final analysis uses only `analyze_test_final.py` and `summarize_test.py`.
