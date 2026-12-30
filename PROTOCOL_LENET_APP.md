# Frozen protocol: comparison with LENet, and test in the revised application

Fixed on 30 December 2026, before LENet was run on any test image and before the revised application was tested.
Both tests were added after the other results of the study were known.

## A. LENet

LENet (Li et al., arXiv:2510.12098; 0.29 million parameters) is the published network closest in size and purpose to G and S.

- **Published version:** the authors' architecture file and the weights they distribute (`LENet.pth`), unchanged. Grey images are given as three equal channels and the outputs are averaged.
- **Retrained version:** the same architecture with one input and one output channel, trained on the patches, loss (L1), batch size, augmentation, schedule shape and number of steps (4,420) of network G. Optimiser AdamW, gradient clipping at 1. The learning rate (0.001, 0.002 or 0.004) is chosen by the validation patches after 200 steps each.
- **Comparison:** the original image is decoded first; if this fails, the output of one network at full scale is decoded. The same rule is applied to network G. Hence one pass of one network is compared with one pass of another.
- Test sets: 1,350 synthetic images, 533 BoofCV photographs, 179 ZXing photographs, 727 motion-blurred photographs. Decoders: jsQR (main) and ZXing-C++.
- Reported: rates with intervals, paired differences from G, exact McNemar tests with Holm correction over the eight jsQR comparisons (two versions, four sets). On the motion set the published version is also compared with the module map of network M at full scale (descriptive).
- EG-Restormer is not run: 26 million parameters are impractical on the processor used.

## B. Revised application

- Application: QR-IRAQ, commit 9930524 (30 December 2026), scanning from a still image, without a native detector: ZXing-C++ (the WebAssembly file of the application, `tryHarder`) at 1000, 1800, 600 and 400 pixels with a white margin of 24 pixels, then 48 overlapping parts of the image.
- Images: the 533 single-code BoofCV photographs in colour. Resizing uses OpenCV area interpolation instead of the canvas of a browser.
- If the application finds nothing, the grey image (longer side at most 1000 pixels) is processed by G, by S at 1.5 and by S, and each output is decoded with the same decoder and settings. For comparison the same is done with Richardson-Lucy, Sauvola, CLAHE and unsharp masking.
- Reported: photographs read by the application, by the application followed by the networks and by the application followed by the classical operators, with a paired exact test between the last two.
- As in `PROTOCOL_BOOFCV.md`, only payloads in the published reference list count as read.

## Addition to part A (30 December 2026, after the results of the published version were seen)

The published weights read almost nothing beyond the original images. A check with the authors' own blur generator showed that the weights were loaded correctly and that they work on codes with modules of about 14 pixels, but not on small codes; the modules in the present test sets are smaller. In fairness to LENet, the published version is therefore also run on images enlarged by a factor of 2. This analysis was not planned and is reported as such; it does not enter the correction for multiple comparisons.
