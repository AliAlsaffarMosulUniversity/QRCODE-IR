# Compact neural restoration for degraded QR codes

Code, trained weights, protocols and results of the study "When Does Neural Restoration Help QR Code Reading? A Comparison with Classical Processing on Synthetic and Real Images" by Ali A. Alsaffar, University of Mosul.

The study compares neural restoration with classical processing. An image is always decoded in its original form first. A small network restores it only when that fails.

![Architecture of the networks](figures/figure1_architecture.png)

## Contents

| Folder | What it holds |
| --- | --- |
| `src/` | All scripts. Run them from the top folder of the repository |
| `src/lenet/` | Comparison with LENet |
| `src/app_test/` | Test in the revised QR-IRAQ application |
| `weights/` | Trained networks: `gray` (G), `struct` (S), `motion` (M), `srcnn`, retrained LENet |
| `weights/seeds/` | Networks G and S from three further training runs |
| `protocols/` | Test plans, committed before the tests they describe |
| `results/` | Summaries and per-image outputs |
| `figures/` | Figures 1 to 6 of the paper |
| `data_lists/` | Reference lists of the BoofCV set, and the photographs used for design in the motion test |
| `third_party/` | jsQR and the WeChat models, with their licences |

The images are on the [`data` branch](https://github.com/AliAlsaffarMosulUniversity/QRCODE-IR/tree/data) (about 760 MB).

## Main results

Reading rate with the jsQR decoder:

| Test set | Images | Original image | Classical operators | Networks G and S | Network M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic, nine conditions | 1,350 | 65.9% | 78.3% | **87.0%** | 84.4% |
| BoofCV photographs, mixed degradations | 533 | 41.3% | 51.4% | 52.9% | 50.1% |
| ZXing photographs, mostly easy | 179 | 85.5% | 87.7% | 88.3% | 88.3% |
| Photographs with severe motion blur | 727 | 7.0% | 15.1% | 17.7% | **22.3%** |

What the results do not show:

- On the BoofCV photographs the networks are not significantly better than the classical operators, and decoding at three image scales reads more (56.5%).
- Dedicated deblurring methods report far higher rates on the motion benchmark.
- LENet matches or exceeds network G once it is trained on the same synthetic data.

## Where each result of the paper comes from

| Paper | File | Script |
| --- | --- | --- |
| Tables 4 to 6 | `results/final.json` | `src/final.py` |
| Tables 7 and 8 | `results/boofcv_summary.txt` | `src/boofcv_analyse.py` |
| Table 9 | `results/motion_benchmark/summary.csv` | `src/analyse_motion.py` |
| Table 10 | `results/seeds_summary.csv` | `src/analyse_seeds.py` |
| Table 11 | `results/lenet_summary.csv`, `results/lenet_enlarged_summary.csv` | `src/lenet/analyse.py` |
| Revised application | `results/app_test_summary.txt` | `src/app_test/analyse.py` |
| Network M on synthetic images | `results/test_m0` to `results/test_m4` | `src/final_m.py` |
| Figures 1 and 2 | `figures/` | `src/fig_architecture.py` |
| Figures 3 and 4 | `results/final.json`, `results/sweep.json` | `src/fig_conditions_severity.py` |
| Figure 5 | `figures/` | `src/fig_examples.py` |
| Figure 6 | `results/motion_benchmark/summary.csv` | `src/fig_motion.py` |

## Install

    git clone --single-branch https://github.com/AliAlsaffarMosulUniversity/QRCODE-IR.git
    cd QRCODE-IR
    pip install -r requirements.txt

Node.js is also needed, because jsQR runs in JavaScript. The LENet comparison also needs PyTorch.

To fetch the images:

    git clone --single-branch --branch data https://github.com/AliAlsaffarMosulUniversity/QRCODE-IR.git QRCODE-IR-data

## Reproduce

Recompute the published tables without running any network:

    python src/final.py
    python src/final_m.py

Synthetic images and ZXing photographs (`val`, `test`, `sweep` or `real`; for `real`, set `ZXING_DIR` to a clone of https://github.com/zxing/zxing):

    python src/evalset.py test
    node src/jsqr_run.cjs test
    python src/final.py

Training. The number is the time budget in minutes, so step counts depend on the machine:

    python src/gen.py
    python src/train.py gray 21
    python src/train.py struct 21
    python src/train.py srcnn 21
    python src/casc.py
    python src/gen_motion.py 5000
    python src/train_motion.py 100

BoofCV. The photographs come from https://boofcv.org and are not redistributed:

    python src/boofcv_run.py qrcodes_v4.zip single data_lists/boofcv/single.jsonl 120
    python src/boofcv_run.py qrcodes_v4.zip codes data_lists/boofcv/codes.jsonl 120
    python src/boofcv_analyse.py data_lists/boofcv/single.jsonl data_lists/boofcv/codes.jsonl

Motion benchmark. Download QR_DEB_TRL_DATASET (Zeng et al., CC BY 4.0; link in https://github.com/zengzhi2015/qr-deblur):

    python src/bench2.py path/to/QR_DEB_TRL_DATASET motion_test.jsonl 600 test
    python src/analyse_motion.py motion_test.jsonl

Repeated training, where `path/to/data` is the `data` folder of the `data` branch:

    python src/train_seed.py gray 101 4420
    python src/train_seed.py struct 101 4575
    python src/eval_seed.py 101 path/to/data qrcodes_v4.zip
    python src/analyse_seeds.py path/to/data motion_test.jsonl

LENet. The architecture file and the published weights come from https://github.com/leejianping/ADNet; set `ADNET` to a clone of it:

    python src/lenet/train.py 0.004 4420 4420 weights/lenet_retrained.pth
    python src/lenet/run.py weights/lenet_retrained.pth 1 path/to/data qrcodes_v4.zip tmp/lenet_re.json
    python src/lenet/analyse.py path/to/data motion_test.jsonl tmp/lenet_pub.json tmp/lenet_re.json

Revised application:

    python src/app_test/run.py path/to/QR-IRAQ qrcodes_v4.zip app_test.jsonl
    python src/app_test/analyse.py app_test.jsonl

## Protocols

The plans were committed before the tests. The files were moved to `protocols/` on 31 December 2026 without changing their text, so the paths they mention are the older ones. The original commits are:

| Protocol | Commit |
| --- | --- |
| `PROTOCOL_MOTION.md` (first named `PROTOCOL.md`) | `ebdea97` |
| `PROTOCOL_BOOFCV.md` | `a8bbf64` |
| `PROTOCOL_SEEDS.md` | `8a53616` |
| `PROTOCOL_LENET_APP.md` | `8f1a42d`; the marked addition is `c1183d0` |

One motion test photograph (s01_zoom_031) had been processed earlier with networks G and S to check the script. It was not read then or in the test.

## Licence and citation

Code and trained weights: MIT (`LICENSE`). Synthetic images on the `data` branch: CC BY 4.0. Third-party files keep their own licences; see `THIRD_PARTY_NOTICES.md`. To cite this repository, use `CITATION.cff`.

The code was written and the experiments were run with the help of Claude (Anthropic).
