# configs/

The configuration files a reader may want to change, one folder per pipeline stage: `models/` (the three victim model configs and the pinned Hugging Face revisions), `optimization/` (the 108 Dolos recipes and the six optimizer-side attack scopes), `evaluation/` (the 18 per-victim, per-attack evaluation configs and the locked manifest of the 540 cells) and `deobfuscation/` (the settings of the two analyst instruments, of the judge and of their launchers). Each folder has a README with the keys and the commands; all paths inside the files are addressed from the repository root.
