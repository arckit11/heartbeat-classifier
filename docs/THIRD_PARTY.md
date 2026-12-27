# Data sources

All three databases come from PhysioNet under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/),
read from each database page on 2026-12-27.

| Database | Page | Cite |
|---|---|---|
| MIT-BIH Arrhythmia (`mitdb`) | https://physionet.org/content/mitdb/1.0.0/ | Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50, 2001. |
| St Petersburg INCART (`incartdb`) | https://physionet.org/content/incartdb/1.0.0/ | St Petersburg INCART 12-lead Arrhythmia Database, version 1.0.0, PhysioNet. https://doi.org/10.13026/C2V88N |
| MIT-BIH Supraventricular (`svdb`) | https://physionet.org/content/svdb/1.0.0/ | Greenwald SD. Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information. Ph.D. thesis, Harvard-MIT Division of Health Sciences and Technology, 1990. |

PhysioNet asks for this citation too:

Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T.
PhysioNet as a global platform for biomedical research. Nature Health, 2026.
https://doi.org/10.1038/s44360-026-00096-z

The full recordings are not stored in this repository. `heartbeat download` fetches them.
`reports/data/beats_ds1.png` plots 80 short extracts from `mitdb`.

## The demo page

- `web/public/clips/` holds five half-minute extracts from `mitdb`, filtered and resampled, under the
  same licence. The page credits the source.
- The page includes [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.22.0 (MIT licence)
  and the [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk) typeface (SIL Open Font
  License 1.1, text in `web/public/schibsted-grotesk-LICENSE.txt`).
