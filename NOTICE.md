# Source provenance

This snapshot contains the author-supplied RSMTA-Net implementations for MI, MA, and WG. The three training files are byte-identical to the original source snapshot. The three model files include the subsequent RFB-to-SRFB naming update ([commit 6041390](https://github.com/Strong-liu/RSMTA-Net/commit/6041390fb6b4700e05c66a6afb2a37059a204716)) and are therefore not byte-identical to that snapshot. Absolute paths and subject-selection settings are retained.

| Release path | Local source directory |
| --- | --- |
| `RSMTA-MI/sta.py`, `RSMTA-MI/run_sta_net.py` | `RSMTA/RSMTA-MI/` |
| `RSMTA-MA/sta.py`, `RSMTA-MA/run_sta_net.py` | `RSMTA/RSMTA-MA/` |
| `RSMTA-WG/sta.py`, `RSMTA-WG/run_sta_net.py` | `RSMTA/RSMTA-WG/` |

`SOURCE_MANIFEST.json` records the exact source paths and the original snapshot and current release file sizes and SHA-256 checksums for the six listed Python files. The `copy_mode` field indicates whether the current release file is byte-identical to the recorded original or has been modified. The original snapshot metadata is retained. The root README, dependency lists, ignore rules, and this notice were added for this release.

Data-preprocessing sources and their dependency files are intentionally not distributed in this repository. They are available from the author on request.

Related alignment and preprocessing work includes:

Liu, M., Yang, B., Meng, L., Zhang, Y., Gao, S., Zan, P., and Xia, X. *STA-Net: Spatial–temporal alignment network for hybrid EEG-fNIRS decoding.* Information Fusion, article 103023 (2025). [Publisher record](https://www.sciencedirect.com/science/article/pii/S156625352500096X).

Dataset access and reuse remain subject to the original providers' terms. This notice records provenance and does not assign a new license to third-party material.
