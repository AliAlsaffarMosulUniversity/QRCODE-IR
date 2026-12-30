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

On 179 real photographs from the ZXing project, most of them easy, jsQR went from 153 to 158 images read. On severe real motion blur the gains are smaller; see below.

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

## Real motion blur: 955-photo benchmark

Download QR_DEB_TRL_DATASET (Zeng et al., CC BY 4.0; link in https://github.com/zengzhi2015/qr-deblur). Then:

    python bench2.py path/to/QR_DEB_TRL_DATASET test.jsonl 600 test
    python analyse_motion.py test.jsonl

`dev_ids.txt` lists the 228 photographs used for design; the other 727 are the test set. `PROTOCOL.md` was committed before the test. One test photograph (s01_zoom_031) had been processed earlier with networks G and S to check the script; it was not read then or in the test.

| jsQR on 727 real photographs | Reading rate |
| --- | --- |
| Original photograph | 7.0% |
| Classical cascade | 15.1% |
| Networks G and S | 17.7% |
| Network M | 22.3% |

Dedicated deblurring methods report far higher rates on this benchmark. All results are in `results/motion_benchmark/summary.csv`.

Network M is trained with `gen_motion.py 5000` and `train_motion.py 100`.

## Third-party files

`jsqr.cjs` is jsQR (https://github.com/cozmo/jsQR). `detect.*` and `sr.*` are the WeChat QR models (https://github.com/WeChatCV/opencv_3rdparty). Each keeps its own licence.

The code was written and the experiments were run with the help of Claude (Anthropic).


## BoofCV test (real photographs, mixed degradations)

Protocol: `PROTOCOL_BOOFCV.md` (committed before any image was decoded). Results: `results/boofcv_summary.txt`.

    python boofcv_run.py qrcodes_v4.zip single boofcv/single.jsonl 120
    python boofcv_run.py qrcodes_v4.zip codes boofcv/codes.jsonl 120
    python boofcv_analyse.py boofcv/single.jsonl boofcv/codes.jsonl

The photographs come from boofcv.org and are not redistributed. The reference lists in `boofcv/` come from github.com/libscanner/qr-benchmark (MIT-0).

## Repeated training

`PROTOCOL_SEEDS.md` was committed before the runs. Weights are in `seeds/`, rates in `results/seeds_summary.csv`.

    python train_seed.py gray 101 4420
    python train_seed.py struct 101 4575
    python eval_seed.py 101 path/to/data qrcodes_v4.zip
    python analyse_seeds.py path/to/data path/to/motion_test_per_image.jsonl

`path/to/data` is the `data` folder of the `data` branch. `boofcv/single.jsonl` is written by `boofcv_run.py`.

## Comparison with LENet and test in the revised application

Protocol: `PROTOCOL_LENET_APP.md`. Results: `results/lenet_summary.csv`, `results/lenet_enlarged_summary.csv`, `results/app_test_summary.txt`.
The architecture file and the published weights of LENet come from https://github.com/leejianping/ADNet and are not copied here (set `ADNET` to a clone of it). `lenet/lenet_retrained.pth` holds the weights trained in this study.

    python lenet/train.py 0.004 4420 4420 lenet/lenet_retrained.pth
    python lenet/run.py lenet/lenet_retrained.pth 1 path/to/data qrcodes_v4.zip lenet/tmp_out_re.json
    python lenet/analyse.py path/to/data path/to/motion_test_per_image.jsonl lenet/tmp_out_pub.json lenet/tmp_out_re.json
    python app_test/run.py path/to/QR-IRAQ qrcodes_v4.zip app_test/out.jsonl
    python app_test/analyse.py app_test/out.jsonl

## Data

The images and per-image results are on the [`data` branch](https://github.com/AliAlsaffarMosulUniversity/QRCODE-IR/tree/data) (about 760 MB): the synthetic test, validation and severity sets, the 955 motion-blurred photographs (Zeng et al., CC BY 4.0, reduced to grey level at 1000 pixels) and the ZXing test images (Apache License 2.0). The BoofCV photographs must be downloaded from their author.

    git clone --single-branch --branch data https://github.com/AliAlsaffarMosulUniversity/QRCODE-IR.git QRCODE-IR-data

To fetch the code without the images, add `--single-branch` when cloning `main`.

## Licence

Code and trained weights: MIT, copyright 2026 Ali A. Alsaffar (`LICENSE`). Synthetic images on the `data` branch: CC BY 4.0. Third-party files keep their own licences; see `THIRD_PARTY_NOTICES.md`.
