# Nucleotide-Arrangement-Encodes-Biophysical-Signatures-for-CRISPR-Cas-Classification
Classification of CRISPR-Cas systems using CNN
**Overview**

This repository contains MATLAB implementations of convolutional neural network (CNN)-based models for CRISPR-Cas subtype classification using nucleotide-arrangement-derived biophysical signatures.

The study investigates the discriminatory potential of nucleotide compositional asymmetry, particularly GC skew, RY skew, and AT skew, for distinguishing different CRISPR-Cas subtypes. Both individual and combined feature representations are explored using CNN architectures.

The repository includes CNN model development, hyperparameter optimization, comparative performance evaluation, and robustness assessment through repeated model training.

**MATLAB Codes**

**1. CNN Architecture and Classification Models**

**_CNN_GC_RY_IRnum_maxPooling_subtype.m_**

Implements CNN architectures for CRISPR-Cas subtype classification using both single-channel and two-channel input configurations. The models investigate individual nucleotide-skew features (RY, GC, and AT skew) as well as their combinations (RY-GC, RY-AT, and GC-AT). The script also evaluates and stores the corresponding classification results.

**2. Hyperparameter Optimization**

_**HO_CNN_RY_GC_IRseq_pos_subtype.m**_

Implements Bayesian hyperparameter optimization to identify suitable CNN architecture and training parameters for CRISPR-Cas subtype classification, with the objective of improving model performance.

**3. Individual Skew-Based CNN Performance Evaluation**

_**Individual_skew_CNN_model_metrics.m**_

Evaluates and compares the classification performance of individual single-channel CNN models trained using AT skew, GC skew, and RY skew separately. Generates performance comparisons and normalized confusion matrices.

**4. RY-GC-CNN Performance Evaluation**

_**RY_GC_performance_metrics.m**_

Processes and visualizes the MATLAB output data of the RY-GC-CNN model, including classification performance metrics and its normalized confusion matrix.

**5. Robustness and Reproducibility Assessment**

_**Robust_RY_GC_CNN_classification.m**_

Implements the RY-GC-CNN classification model over 50 independent runs using different random seeds and data partitions. The results are stored for statistical analysis of model performance, reproducibility, and robustness. Performance is summarized using mean and standard deviation across the repeated experiments.

**Methodological Workflow**

The overall computational framework consists of the following steps:

Extraction of nucleotide-arrangement-derived features and skew profiles.

Construction of single-channel and two-channel CNN input representations.

CNN architecture development and training for CRISPR-Cas subtype classification.

Bayesian optimization of CNN hyperparameters.

Comparative evaluation of individual and combined nucleotide-skew representations.

Performance assessment using multiple classification metrics and confusion matrices.

Robustness assessment through 50 independent RY-GC-CNN training runs.

**Performance Evaluation**

The classification models are evaluated using the following performance metrics:

Accuracy

Precision

Recall

F1-score

Balanced accuracy

Matthews correlation coefficient (MCC)

Area under the ROC curve (AUC)

Normalized confusion matrix

These metrics provide complementary assessments of overall classification performance and subtype-specific predictive ability.

**Software Requirements**
MATLAB

Deep Learning Toolbox

Statistics and Machine Learning Toolbox

Optimization Toolbox (for Bayesian hyperparameter optimization)

Parallel Computing Toolbox (where parallel execution is enabled)

The required MATLAB toolboxes may vary depending on the script being executed.
