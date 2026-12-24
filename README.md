# robust-qa

Fine-tuning the QA performance of ELECTRA-small on SQuAD adversarial datasets (AddOneSent, AddSent).

## Overview

A model may achieve high performance on a dataset by exploiting spurious correlations, also known as dataset artifacts (e.g., lexical overlap or entity-type matching). Models that rely on such shortcuts are expected to fail when these artifacts are absent, especially in real-world or adversarial test settings.

In this project, I investigate the performance of the pre-trained ELECTRA-small model on the SQuAD 1.1 dataset (Rajpurkar et al., 2016) for extractive question answering (QA).

## Approach

1. I analyze the model's failures on the standard SQuAD 1.1 evaluation set.
2. I evaluate its robustness on two adversarial challenge sets, AddOneSent and AddSent (Jia and Liang, 2017), to measure the impact of distracting sentences on model predictions.
3. To reduce the impact of dataset artifacts, I adopt the debiasing method of Clark et al. (2019). In this ensemble-based approach, a lightweight lexical-overlap model (TF-IDF) learns to capture artifact-driven predictions, while the main QA model, ELECTRA-small, is trained on the remaining residual signal. Only the debiased main model is used at inference time.

## Results

The debiased model yields moderate performance gains on both AddOneSent and AddSent, and it maintains performance comparable to the base model on the original SQuAD 1.1 dataset.

## References

- Clark, C., Yatskar, M., and Zettlemoyer, L. (2019). Don't Take the Easy Way Out: Ensemble Based Methods for Avoiding Known Dataset Biases.
- Jia, R., and Liang, P. (2017). Adversarial Examples for Evaluating Reading Comprehension Systems.
- Rajpurkar, P., Zhang, J., Lopyrev, K., and Liang, P. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text.
