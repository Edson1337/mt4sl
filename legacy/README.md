# Legacy: video seed generators (closed as negative results)

These are the two video generators evaluated in the feasibility study (November 2026). They are frozen exactly as
they were when they produced the reported numbers. Comments and identifiers are in Portuguese, the language of the
original code.

| Strategy | Files | Result |
|---|---|---|
| SynLibras with perturbed pose | `mt4sl_val/synlibras.py`, `setup/03_synlibras.sh` | I3D 12% valid seeds; its control loses the hands in 90% of the cases (C2) |
| SMPL-X fitted with DexAvatar, rendered in Blender | `mt4sl_val/smplx_pipeline.py`, `blender_render.py`, `hamer_completar.py`, `setup/04_dexavatar.sh`, `setup/05_blender.sh` | I3D 0% (control included); about 5,230 s per video |

Even the unperturbed control fails for the I3D, so the cause is the visual domain shift introduced by the generator,
not the identity.

**To run them,** check out the complete runnable snapshot: `git checkout 8d4e5d5` (main at the end of the feasibility
study). The files here import modules that were later renamed, so they do not run from the current tree. SMPL-X and
MANO require their own licenses and are never versioned.
