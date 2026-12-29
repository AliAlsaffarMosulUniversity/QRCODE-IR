# Frozen protocol for the repeated training of networks G and S

Fixed on 30 December 2026, before any of these runs was started. The original networks and all test results obtained with them were already known.

- Networks G and S are trained three more times, with seeds 101, 102 and 103 for the initial weights and for the order of the training patches. The training patches, architecture, loss, batch size and learning-rate schedule are unchanged.
- The number of steps is fixed to that of the original runs (4,420 for G and 4,575 for S), so that the speed of the machine has no influence.
- Pairs are formed by seed (G101 with S101, and so on). The order of the first cascade is unchanged. No run is discarded and no seed is selected.
- Test sets: 1,350 synthetic images, 533 single-code BoofCV photographs, 179 ZXing photographs and 727 motion-blurred photographs. Decoder: jsQR.
- Reported: reading rate of the first cascade for every seed, mean, standard deviation and range over the four runs (original and three new), and the paired difference from the classical cascade for every seed.
- The main results of the paper remain those of the original networks. The new weights are published whatever the outcome.
