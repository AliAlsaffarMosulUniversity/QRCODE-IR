# Frozen protocol for the real motion-blur test

Fixed on 27 December 2026, before any of the 727 test photographs was decoded.

- Benchmark: 955 photographs of Zeng et al. (CC BY 4.0).
- Design set: 228 photographs that were downloaded first and used to choose the operators and their order.
- Test set: the other 727 photographs, evaluated once.
- Network M weights, SHA-256: ac47adf26cbb4dacf63d5b3931f8a44c64579fdeafb859b42cdb57a4141f6833
- Input: longer side reduced to 1000 pixels, grey.
- Cascade: original image, M module map at scale 1.0, M grey output at scale 1.5, M module map at scale 1.5.
- Main outcome: jsQR reading rate of the cascade against jsQR alone, against the four-operator classical cascade, and against the earlier networks G and S.
- Wrong payloads are counted and listed.
