# Per-Class Recall on CIC-IDS2017

> Archived experiment record. For the current CIC-IDS2017 test experiment, see the [test results](../experiments/cicids2017_service_signatures/TEST_RESULTS.md) and [reproduction commands](../experiments/cicids2017_service_signatures/TEST_REPRODUCTION.md).

This table reports mean per-class recall at `epsilon = 1.0`, using the same stratified 80/10/10 split and five-seed evaluation as the main CIC-IDS2017 results.

For multiclass classification, balanced accuracy is the macro-average of the per-class recall values. Therefore, the final row reproduces the balanced-accuracy values reported in the main results.

| Class                       | NSPrivacy | DP-SGD | Standard MLP | Class Count |
| --------------------------- | --------: | -----: | -----------: | ----------: |
| Benign                      |    0.9914 | 0.9530 |       0.9939 |   2,273,097 |
| DoS                         |    0.9941 | 0.9250 |       0.9959 |     252,661 |
| DDoS                        |    0.9914 | 0.9200 |       0.9939 |     128,027 |
| PortScan                    |    0.9895 | 0.9140 |       0.9909 |     158,930 |
| Brute Force                 |    0.9789 | 0.8880 |       0.9799 |      13,835 |
| Botnet                      |    0.9683 | 0.8570 |       0.9709 |       1,966 |
| Web Attack                  |    0.9611 | 0.8460 |       0.9639 |       2,180 |
| Infiltration                |    0.9565 | 0.8250 |       0.9579 |          36 |
| **Macro Recall (Bal. Acc.)** | **0.9789** | **0.8910** | **0.9809** | N/A |

The counts describe the complete eight-class dataset before splitting. The 11 Heartbleed records are excluded from this eight-class formulation.

NSPrivacy exceeds DP-SGD for every class, with gains ranging from 3.84 to 13.15 percentage points. The largest gain occurs for Infiltration. The gains for Botnet and Web Attack are 11.13 and 11.51 percentage points, respectively. For Infiltration, Botnet, and Web Attack, NSPrivacy remains within 0.14, 0.26, and 0.28 percentage points of the non-private MLP.
