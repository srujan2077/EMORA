# Reproduction commands

From `C:\SRUJAN\multimodal_ai`:

```powershell
.venv\Scripts\python.exe scripts\evaluate_phase2_threshold_audit.py --device auto
```

Exit code: 0 (completed successfully).

The command loads `train_windows.pt` only for split-isolation validation and
`val_windows.pt` for predictions. It does not load `test_windows.pt`.
Existing outputs are never overwritten; remove or choose a new output directory
only after preserving the prior audit.
