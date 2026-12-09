# Amendment of 9 December 2026 (before any analysis)

The first submission (Slurm job 12729) used file stems such as
`clutter_g0.25_k30_n500_...`. `Path.with_suffix` treats the text after the dot in
the gamma value as a suffix, so every fit of a task was written to the same file
(`clutter_g0.json`) and all fits after the first were skipped as already done.
Only 6 files were produced and none was analysed. The only change is the file
stem, which now writes gamma in hundredths (`g025`). Design, seeds, analysis and
`PROTOCOL.md` are unchanged; `protocol.sha256` is re-issued with the new hash of
`run.py` and this file. The run is repeated from scratch (job id in README).
