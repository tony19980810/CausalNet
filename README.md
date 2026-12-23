 # 🚀 Rethinking Key-frame-based Micro-expression Recognition: A Robust and Accurate Framework Against Key-frame Errors

[![license](https://img.shields.io/badge/LICENSE-MIT-green)](https://github.com/tony19980810/CausalNet/blob/main/LICENSE)

[![arXiv](https://img.shields.io/badge/arXiv-2508.06640-red)](https://arxiv.org/abs/2508.06640)


[ICCV 25] Official repository for the paper "Rethinking Key-frame-based Micro-expression Recognition: A Robust and Accurate Framework Against Key-frame Errors" 



## Abstract

Micro-expression recognition (MER) is a highly challenging task in affective computing. With the reduced-sized micro-expression (ME) input that contains key information based on key-frame indexes, key-frame-based methods have significantly improved the performance of MER. However, most of these methods focus on improving the performance with relatively accurate key-frame indexes, while ignoring the difficulty of obtaining accurate key-frame indexes and the objective existence of key-frame index errors, which impedes them from moving towards practical applications. In this paper, we propose CausalNet, a novel framework to achieve robust MER facing key-frame index errors while maintaining accurate recognition. To enhance robustness, CausalNet takes the representation of the entire ME sequence as the input. To address the information redundancy brought by the complete ME range input and maintain accurate recognition, first, the Causal Motion Position Learning Module (CMPLM) is proposed to help the model locate the muscle movement areas related to Action Units (AUs), thereby reducing the attention to other redundant areas. Second, the Causal Attention Block (CAB) is proposed to deeply learn the causal relationships between the muscle contraction and relaxation movements in MEs. Empirical experiments have demonstrated that on popular ME benchmarks, the CausalNet has achieved robust MER under different levels of key-frame index noise. Meanwhile, it has surpassed state‑of‑the‑art (SOTA) methods on several standard MER benchmarks when using the provided annotated key‑frames.


![image](image/Main.png)

## 🚨 **Erratum (12. 2026):**

During a recent self-review of our paper, we identified several errors and inconsistencies. We have corrected them in the updated arXiv version [link](https://arxiv.org/abs/2508.06640). These corrections do not affect the paper’s core contributions, qualitative findings, or main conclusions. We sincerely apologize for these errors and any confusion they may have caused. The details are provided below.

### 1. Correction of Calculation Errors

- **Composite dataset (Tables 1):** We identified a calculation error in the aggregation of evaluation results. Using the original per-run statistical records of CASME II, SMIC, and SAMM, we recalculated the composite evaluation metrics and their standard deviations.

| Metric | Original | Corrected |
|--------|----------|-----------|
| UF1 | 89.30 ± 0.72 | 89.34 ± 0.69 |
| UAR | 89.41 ± 0.84 | 89.44 ± 0.85 |
| ACC | 90.77 ± 0.65 | 90.81 ± 0.59 |

The pretrained model weights [link](https://pan.baidu.com/s/1GHcStkaPE7iEh1_oUs2Wmw?pwd=6666) and evaluation code (eval.py) have been publicly available since the initial release of this repository. The released weights achieve performance exceeding the corrected mean values reported above, which can be independently verified using the provided evaluation code.

- **SAMM (Table 1):** We corrected a typographical error in the standard deviation of UAR from 1.15 to 2.15. The mean value remains unchanged.
- **Five-class MMEW (Supplementary Material):** As the original experimental records could not be recovered, we reproduced the experiment and updated the reported accuracy from 82.32 ± 0.82% to 82.44% based on a single reproduction run.

### 2. Correction of Evaluation Metric Formulas

We corrected the mathematical definitions of UF1, UAR, and ACC in the supplementary material. These errors were confined to the written formulas. The experimental results were computed using the correct metric implementations, as can be verified in the initial version of our publicly released evaluation code.

### 3. Other Corrections

We also corrected several other minor errors and inconsistencies throughout the paper.



## ✨Video

10-minute quick understanding: [link](https://www.youtube.com/watch?v=MVudRJXM8iE&t=1s)

## 🛠️Setup


Install the environment:

```bash
pip install -r requirements.txt
```

## 🏋️‍♂Training

Please use the following code for training to find the optimal parameters:


```bash
python main_train_for_parameter_tuning.py
```

The prediction results and ground truth will be saved in text files, accompanied by a composite dataset result in XLSX format. All these files will be stored in a folder named after the parameter values within the ./results directory. Additionally, the overall results will be recorded in result_summary.txt for easy viewing.

---



## 🧩Evaluation

Following [MEGC 2019](https://facial-micro-expressiongc.github.io/MEGC2019/), we adopt leave-one-subject-out (LOSO) cross-validation with UF1 and UAR as evaluation metrics. Consistent with the epoch-selection practice in existing MER implementations, e.g. [HTNet](https://github.com/wangzhifengharrison/HTNet/blob/HEAD/main_HTNet.py#L282-L317), [FDP](https://github.com/CYF-cuber/FDP/blob/HEAD/train.py#L116-L121), [HLoRA](https://github.com/CYF-cuber/HLoRA_MER_dinov2/blob/HEAD/train.py#L87-L92), and [D-FACE](https://github.com/KinopioIsAllIn/D-FACE/blob/HEAD/train_casme3_4c.py#L365-L408), we select the epoch with the highest performance for each held-out test subject and aggregate the corresponding predictions across all folds. We explicitly disclose this evaluation strategy for transparency and reproducibility.


After training, the results will be saved in the txt files under the results directory. Please place all txt files in the ./results directory and use the following code to calculate the metrics:

```bash
python calculate_all_results.py
python calculate_all_results_CASMEII.py
python calculate_all_results_SAMM.py
python calculate_all_results_SMIC.py
```
We also provide one case of our trained weights [link](https://pan.baidu.com/s/1GHcStkaPE7iEh1_oUs2Wmw?pwd=6666), and the results are as follows:

| Method     | Pub        | CASME II UF1 | CASME II UAR | CASME II ACC | SMIC UF1 | SMIC UAR | SMIC ACC | SAMM UF1 | SAMM UAR | SAMM ACC | Composite UF1 | Composite UAR | Composite ACC |
|:------------|:-----------|-------------:|-------------:|-------------:|----------:|----------:|----------:|----------:|----------:|----------:|--------------:|--------------:|--------------:|
| CausalNet   | Proposed   | **98.11**    | **98.58**    | **98.62**    | **83.90** | **84.52** | **84.15** | **87.80** |   **85.82**   | **91.73** |     **89.76**    |     **90.20**    |     **91.18**     |

Pleas download the weights, and use the following code for evaluation:
```bash
python eval.py
```




##  🙏Acknowledgements


The framework of the code are based on the excellent work of [HTNet](https://github.com/wangzhifengharrison/HTNet). The experiments are built upon the excellent work of [OffTANet](https://github.com/ECNU-Cross-Innovation-Lab/PRICAI2021-Off-TANet), [MMNet](https://github.com/muse1998/MMNet), [SRMCL](https://github.com/pakchoi-php/SRMCL). The dataset is composed based on the excellent work of [CASME II](http://casme.psych.ac.cn/casme/c2), [SMIC](https://ieeexplore.ieee.org/document/6553717), [SAMM](https://ieeexplore.ieee.org/document/7492264), and [MMEW](https://github.com/benxianyeteam/MMEW-Dataset). We would like to express our gratitude for their open-source efforts.

## 🔮Citation

If you find this repo useful for your research, please cite the paper

```

@misc{zhang2025rethinkingkeyframebasedmicroexpressionrecognition,
      title={Rethinking Key-frame-based Micro-expression Recognition: A Robust and Accurate Framework Against Key-frame Errors}, 
      author={Zheyuan Zhang and Weihao Tang and Hong Chen},
      year={2025},
      eprint={2508.06640},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.06640}, 
}

@InProceedings{Zhang_2025_ICCV,
    author    = {Zhang, Zheyuan and Tang, Weihao and Chen, Hong},
    title     = {Rethinking Key-frame-based Micro-expression Recognition: A Robust and Accurate Framework Against Key-frame Errors},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {12274-12283}
}

```

