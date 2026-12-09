# NSPrivacy

[![DP pipeline smoke test](https://github.com/Ayaatmimi/NSPrivacy/actions/workflows/dp-smoke-test.yml/badge.svg)](https://github.com/Ayaatmimi/NSPrivacy/actions/workflows/dp-smoke-test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation and experimental companion for:

**NSPrivacy: A Neuro-Symbolic Framework for Privacy-Preserving Data Classification**  
Zhi-Jie Wang and Mimuna Mimi

On CIC-IDS2017, NSPrivacy trains a student on synthetic records from privatized counts and applies a service-signature lookup at inference. On MIMIC-IV, training uses private gradient updates. For the held-out CIC-IDS2017 experiment, use the [test training and evaluation commands](NSPrivacy/experiments/cicids2017_service_signatures/TEST_REPRODUCTION.md).

## Verify the paper

From a clean checkout, run the following with Python 3.12:

```bash
git clone https://github.com/Ayaatmimi/NSPrivacy.git
cd NSPrivacy
python verify_results.py
```

The command reconstructs the CIC-IDS2017 results from aggregate fit records and checks the displayed values. It requires no datasets or third-party packages. Run `python verify_results.py --print` to see all rows.

| Reviewer task | Entry point |
|---|---|
| Inspect Tables III–IV, VI–IX and Figures 2–4 | [Reconstructed tables and figure values](NSPrivacy/experiments/cicids2017_service_signatures/evidence/MANUSCRIPT_RESULTS.md) |
| Train NSPrivacy and the baselines from the original flows | [Environment, data and commands](REPRODUCIBILITY.md) |
| Check how the classifier reached 97.44% | [Matched training runs and fresh-release comparison](NSPrivacy/experiments/cicids2017_service_signatures/TEST_RESULTS.md) |
| Inspect the MIMIC-IV results and available evidence | [Table V and replication status](NSPrivacy/reported_results/MIMIC_IV_RESULTS.md) |
| Locate the implementation for a manuscript section | [Paper-to-code map](MANUSCRIPT_ALIGNMENT.md) |

## Data availability

The repository does not redistribute CIC-IDS2017 or MIMIC-IV. Users should obtain each dataset from its official source and follow the applicable access and data-use requirements.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Until an archival publication record is available, cite the manuscript title and this repository URL.

## License

The code is released under the [MIT License](LICENSE). Dataset licenses and access conditions remain governed by their respective providers.
