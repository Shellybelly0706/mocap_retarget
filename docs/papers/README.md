# Research papers

[Documentation index](../README.md)

## ARCTIC (CVPR 2023)

**ARCTIC: A Dataset for Dexterous Bimanual Hand-Object Manipulation**

Zicong Fan, Omid Taheri, Dimitrios Tzionas, Muhammed Kocabas, Manuel Kaufmann,
Michael J. Black and Otmar Hilliges. CVPR 2023, pp. 12943–12954.

- [Local paper PDF](Fan_2023_ARCTIC_Dexterous_Bimanual_Hand_Object_Manipulation.pdf) — the 12-page CVPR open-access version.
- [Official CVF source](https://openaccess.thecvf.com/content/CVPR2023/papers/Fan_ARCTIC_A_Dataset_for_Dexterous_Bimanual_Hand-Object_Manipulation_CVPR_2023_paper.pdf).
- [Official code and dataset tools](https://github.com/zc-alexfan/arctic).
- [BibTeX citation](references.bib).

This reference covers bimanual manipulation capture with hand/object meshes
and contact information. It is included for research; its capture and fitting
methods are not automatically implemented by this repository's GPU pipeline.

Downloaded from the official proceedings on 2026-12-01; the PDF is unchanged.
SHA-256: `af497e371c6f5e0323f649da4f2e69978ea939dc38f328f666e8239fed0bdbb9`.
The paper retains its original copyright and publication terms.

## OCDM (CoRL 2024; PMLR 2025)

**Object-Centric Dexterous Manipulation from Human Motion Data**

Yuanpei Chen, Chen Wang, Yaodong Yang and C. Karen Liu.
8th Conference on Robot Learning; PMLR 270:3828–3846, 2025.
The conference was CoRL 2024; the filename and BibTeX use the publisher's
2025 proceedings year.

- [Local paper PDF](Chen_2025_OCDM_Object_Centric_Dexterous_Manipulation_from_Human_Motion_Data.pdf) — the 19-page official proceedings version.
- [Official PMLR publication and citation](https://proceedings.mlr.press/v270/chen25f.html).
- [Publisher PDF source](https://raw.githubusercontent.com/mlresearch/v270/main/assets/chen25f/chen25f.pdf).
- [Authors' project page](https://cypypccpy.github.io/obj-dex.github.io/).
- [BibTeX citation](references.bib) — `pmlr-v270-chen25f`.

OCDM learns object-conditioned wrist trajectories from human motion and trains
a robot finger controller with reinforcement learning. It is a reference for
human-to-robot manipulation, separate from this project's marker-to-SMPL-X fitter.

Downloaded from the publisher's PDF source on 2026-12-01; the PDF is unchanged.
SHA-256: `979781ebcf34104e9e328883b8666bd4fee057174fbc064a8682fe97c3401071`.
The paper retains its original copyright and publication terms.

## Automatic gap filling (Applied Sciences 2021)

**A Fully-Automatic Gap Filling Approach for Motion Capture Trajectories**

Diana Gomes, Vânia Guimarães and Joana Silva. Applied Sciences 11(21):9847,
2021.

- [Official publication and open-access PDF](https://doi.org/10.3390/app11219847).
- [BibTeX citation](references.bib) — `Gomes_2021_GapFilling`.

The staged hand experiment adapts its automatic auxiliary-marker,
motion-dynamics and frame-wise optimization ideas for conservative short-gap
candidates. The repository implementation is not a claim of exact reproduction:
it uses bidirectional constant-acceleration Kalman initialization, refuses long
or boundary gaps and never recycles generated candidates as observations. The
paper validates full-body marker sets and explicitly leaves hand-scale threshold
validation open.

Name future PDFs as `FirstAuthor_Year_ShortTitle.pdf` and record their title,
authors, venue, official source and citation here.
