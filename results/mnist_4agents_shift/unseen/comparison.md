# Unseen-class probes: MNIST vs FashionMNIST

Means over seeds 42/43/44, in %. MNIST: lambda .01, 4096 pilots, 7 of 10 digits per agent. FashionMNIST: lambda .1, 2048 pilots, 6 of 10 classes per agent. Caveats: state/FINDINGS.md.

| Measure | MNIST Non-coop | MNIST DiSheafFRL | FashionMNIST Non-coop | FashionMNIST DiSheafFRL |
| --- | --- | --- | --- | --- |
| Unseen k-NN, 1 label per class | 82.4 | 99.0 | 57.7 | 88.7 |
| Unseen k-NN, 10 labels per class | 93.8 | 99.3 | 73.0 | 92.4 |
| Unseen k-means NMI | 80.9 | 96.6 | 42.7 | 80.9 |
| Floor, unseen 1-label k-NN: untrained / pixels | 62.5 / 68.1 | 62.5 / 68.1 | 55.5 / 67.0 | 55.5 / 67.0 |
| Unseen minus seen, 1-label k-NN (pts) | -16.6 | +0.3 | -33.8 | -2.4 |
| Retrieval P@1, sender-unseen, mapped | 79.9 | 98.6 | 31.4 | 82.2 |
| Retrieval P@1, sender-unseen, native | 99.3 | 99.3 | 89.0 | 89.7 |
| Retrieval P@1, shared, mapped | 98.6 | 99.1 | 74.7 | 88.5 |
| Instance top-10, all queries | 23.8 | 66.2 | 3.6 | 15.2 |
| Decoded communication accuracy | 65.8 | 69.3 | 42.7 | 55.4 |
