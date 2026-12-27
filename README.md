# Compact neural restoration for degraded QR codes

Code, trained weights and results for the paper "Compact Neural Restoration with Decode Verification for Reading Degraded QR Codes" (Ali A. Alsaffar).

## Main results

Reading rate on 1,350 synthetic test images (nine conditions):

| Method | Reading rate |
| --- | --- |
| jsQR alone | 65.9% |
| Four classical operators in a cascade + jsQR | 78.3% |
| WeChat detector alone | 79.3% |
| Proposed cascade + jsQR | 87.0% |

On 179 real photographs from the ZXing project, most of them easy, jsQR went from 153 to 158 images read. The large gains are so far shown on synthetic images only.

![Reading rate by condition](figures/fig3.png)

## Install

    pip install -r requirements.txt

Node.js is also needed, because jsQR runs in JavaScript.

## Reproduce the paper

1. `python gen.py` renders the training patches.
2. `python train.py gray 21`, `python train.py struct 21`, `python train.py srcnn 21` train the three networks. The number is the time budget in minutes, so step counts depend on the machine.
3. `python evalset.py test` then `node jsqr_run.cjs test` evaluates one image set. Use `val`, `test`, `sweep` or `real`.
4. `python casc.py` selects the cascade order on the validation set.
5. `python final.py` computes the tables and statistics from the folders `test` and `real`.

To recompute the published statistics without running the networks:

    cp -r results/val results/test results/real .
    python final.py

For `real`, clone https://github.com/zxing/zxing into this folder, or set `ZXING_DIR` to where it is.

## Run the 955-photo motion-blur benchmark

Download QR_DEB_TRL_DATASET (Zeng et al., CC BY 4.0; link in https://github.com/zengzhi2015/qr-deblur), then:

    python eval_motion.py path/to/QR_DEB_TRL_DATASET

## Third-party files

`jsqr.cjs` is jsQR (https://github.com/cozmo/jsQR). `detect.*` and `sr.*` are the WeChat QR models (https://github.com/WeChatCV/opencv_3rdparty). Each keeps its own licence.

The code was written and the experiments were run with the help of Claude (Anthropic).
