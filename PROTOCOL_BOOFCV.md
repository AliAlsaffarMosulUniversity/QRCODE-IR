# Frozen protocol for the BoofCV test (real photographs, mixed degradations)

Fixed on 29 December 2026, before any image of this set was decoded by the author or processed by the networks.
Only the file structure, checksums, corner annotations and published answer lists had been inspected.

- Images: BoofCV QR codes v4 (`qrcodes_v4.zip`), 718 real photographs in 16 categories, checked by SHA-256.
- Reference payloads: published list of https://github.com/libscanner/qr-benchmark (MIT-0). For BoofCV it was built mainly from agreement between decoders, so a code that no decoder could read has no reference payload.
- Networks: G, S and M with the published weights. No retraining, no change of operators or order.
- **Main analysis:** the 533 photographs annotated with exactly one code. Whole photograph, grey, longer side reduced to 1000 pixels if larger, never enlarged.
- **Secondary analysis:** each annotated code of the 185 photographs with more than one code, cropped with a margin of 25% of its size, longer side at most 640 pixels. Networks G and S only. Intervals resample photographs, not codes.
- Cascades stop at the first payload returned. A code is read if that payload is in the reference list of the photograph.
- A payload that is not in the list counts as unread. All such payloads are counted, and inspected afterwards.
- A payload that differs from an accepted one only by surrounding white space is accepted.
- **Main comparison:** jsQR with the first cascade (original, G, S at 1.5, S) against jsQR alone.
- Other planned comparisons: first cascade against the classical cascade (original, Richardson-Lucy, Sauvola, CLAHE, unsharp), the application policy and the motion cascade, all with jsQR; first cascade against the original image for ZXing-C++, ZBar, OpenCV and WeChat. Holm correction over all eight comparisons.
- Rates are also given by category, without tests.
- The set is evaluated once and the results are reported whatever they are.
