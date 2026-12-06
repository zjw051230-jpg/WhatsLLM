# N06 private-copy attempt

Evidence recorded at UTC: 2026-12-05T20:23:24Z. The push request was issued immediately beforehand; exact request time was not captured.

- Pre-check `kaggle kernels status zhangjiaweii/ntl-r01-n06-repro`: exit 1, `kernels.get` permission denied; existence was inconclusive.
- Push command: `kaggle kernels push -p reproduction/runs/NTL-R01/N06/deploy --accelerator NvidiaTeslaT4`
- Push output: `Kernel push error: Maximum batch GPU session count of 2 reached.` CLI exit code 0, but it provided no kernel version or run ID.
- Follow-up status: `kaggle kernels status zhangjiaweii/ntl-r01-n06-repro` returned 404 from `GetKernelSessionStatus`.
- Follow-up source pull: `kaggle kernels pull zhangjiaweii/ntl-r01-n06-repro -p reproduction/runs/NTL-R01/N06/evidence/post_push_pullcheck -m` returned 403 from `GetKernel`.

The coordinator later reported that both available Kaggle GPU sessions are queued. No further push was attempted.

Result: no run was confirmed, and a private remote copy could not be verified. No official competition submission was made.
