# 🩺 Medical Imaging Detection Using YOLO

> A comparative research project evaluating pretrained YOLO models across multiple medical imaging datasets.

## Overview

This repository explores the performance of pretrained **YOLO object-detection models, from YOLOv5 through YOLO26**, on different medical imaging datasets.

The main objective is to build a consistent experimental pipeline and provide an in-depth comparison of how different YOLO generations perform when applied to medical image analysis.

The project currently includes datasets related to:

* 🫁 Tuberculosis detection from chest X-rays
* 🧠 MRI-based medical imaging tasks
* 🪨 Kidney stone detection from CT scans
* 🔬 Additional medical datasets planned for future experiments

## Research Goal

YOLO models are widely used for real-time object detection, but their performance can vary significantly depending on:

* Model architecture
* Model size
* Input image resolution
* Dataset quality
* Medical imaging modality
* Object size and visibility
* Training strategy
* Computational requirements

This project aims to evaluate these differences under a controlled and reproducible setup.

The final comparison will study:

| Evaluation Area           | Description                                                    |
| ------------------------- | -------------------------------------------------------------- |
| Detection accuracy        | Precision, recall, mAP@0.5, and mAP@0.5:0.95                   |
| Training behavior         | Loss curves, convergence, and training stability               |
| Inference performance     | Speed, latency, and throughput                                 |
| Computational cost        | GPU memory usage, model size, and parameter count              |
| Medical-image performance | Ability to detect small, subtle, or low-contrast abnormalities |
| Generalization            | Performance across different datasets and imaging modalities   |

## Models

The planned experiments cover multiple generations of pretrained YOLO models, beginning with **YOLOv5** and extending toward newer YOLO releases, including **YOLO26**, where supported implementations and pretrained weights are available.

Each model will be evaluated using comparable:

* Dataset splits
* Image sizes
* Training epochs
* Batch sizes
* Augmentation settings
* Evaluation metrics
* Hardware environments

This allows the results to focus on architectural and performance differences rather than inconsistent experimental conditions.

## Medical Datasets

### Tuberculosis

Chest X-ray images are used to investigate the ability of YOLO models to localize tuberculosis-related abnormalities.

### Kidney Stone

CT images with bounding-box annotations are used to evaluate kidney stone detection, particularly for small-object localization.

### MRI

MRI datasets are included to study YOLO performance on complex anatomical structures and modality-specific visual characteristics.

### Future Datasets

More medical imaging datasets may be added as the project progresses, including datasets from additional radiology and diagnostic imaging domains.

## Experimental Pipeline

The project follows a structured workflow:

```text
Raw Medical Dataset
        │
        ▼
Dataset Validation
        │
        ▼
Annotation Analysis
        │
        ▼
Preprocessing and Conversion
        │
        ▼
Train / Validation / Test Split Verification
        │
        ▼
YOLO Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Cross-Model Comparison
        │
        ▼
Research Findings and Visualizations
```

## Dataset Analysis

Before training, every dataset is analyzed to identify potential issues such as:

* Missing label files
* Empty annotations
* Invalid bounding boxes
* Corrupted images
* Orphan labels
* Class imbalance
* Bounding-box size distribution
* Image resolution differences
* Train, validation, and test split inconsistencies

This step is especially important for medical imaging, where annotation quality can strongly affect the reliability of the final results.

## Planned Outputs

The repository is expected to include:

* Dataset analysis reports
* Preprocessing scripts
* Training configurations
* Model checkpoints
* Evaluation results
* Confusion matrices
* Precision-recall curves
* Training and validation loss curves
* Detection visualizations
* Speed and memory comparisons
* Cross-model performance tables
* Research-paper-ready figures and findings

## Example Comparison Table

The final results will be organized in a format similar to the following:

| Model  | Dataset      | Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference Time |
| ------ | ------------ | ---------: | --------: | -----: | ------: | -----------: | -------------: |
| YOLOv5 | Tuberculosis |        TBD |       TBD |    TBD |     TBD |          TBD |            TBD |
| YOLOv6 | Kidney Stone |        TBD |       TBD |    TBD |     TBD |          TBD |            TBD |
| YOLOv8 | MRI          |        TBD |       TBD |    TBD |     TBD |          TBD |            TBD |
| YOLO26 | Multiple     |        TBD |       TBD |    TBD |     TBD |          TBD |            TBD |

> Results will be added after the corresponding experiments are completed and validated.

## Repository Structure

```text
medical-imaging-detection-using-yolo/
│
├── configs/            # Dataset and model configuration files
├── data/
│   ├── raw/            # Original datasets
│   └── processed/      # Preprocessed YOLO-format datasets
├── external/           # External YOLO implementations
├── scripts/            # Analysis, conversion, and utility scripts
├── experiments/        # Training runs and checkpoints
├── reports/            # Dataset analysis and evaluation reports
├── results/            # Final comparison tables and visualizations
└── README.md
```

> The repository structure may evolve as additional models and datasets are integrated.

## Current Status

> 🚧 **This project is currently in progress.**

At this stage, the repository is being actively developed. Current work includes:

* Preparing and validating medical datasets
* Converting annotations into YOLO-compatible formats
* Training baseline models
* Resolving implementation and dependency differences between YOLO versions
* Standardizing evaluation settings
* Collecting performance results
* Creating comparison tables and visualizations

Results should be considered preliminary until all planned experiments have been completed under consistent conditions.

## Reproducibility

A major focus of this project is reproducibility. Wherever possible, experiments will document:

* Model version
* Pretrained weights
* Dataset version
* Training command
* Hyperparameters
* Image resolution
* Batch size
* Number of epochs
* Hardware specifications
* Software dependencies
* Random seeds
* Evaluation procedure

## Why This Project Matters

Medical images often contain small, subtle, and low-contrast abnormalities. A model that performs well on general object-detection benchmarks may not necessarily perform equally well on X-rays, CT scans, or MRI images.

By comparing multiple YOLO generations on different medical datasets, this project aims to provide practical insight into:

* Which models offer the best accuracy
* Which models are most computationally efficient
* Which architectures are better suited for small medical targets
* How newer YOLO models compare with earlier versions
* Which model provides the best balance between accuracy and speed

## Disclaimer

This repository is intended for **research and educational purposes only**.

The models, predictions, and experimental results in this project are not designed or validated for direct clinical diagnosis, treatment decisions, or deployment in healthcare environments without appropriate medical, ethical, and regulatory review.

## Contributions

Suggestions, issue reports, dataset recommendations, and experimental improvements are welcome.

As the project is still under development, contributions that improve reproducibility, documentation, evaluation, or dataset quality are especially valuable.

## Project Status

![Status](https://img.shields.io/badge/status-in%20progress-orange)
![Research](https://img.shields.io/badge/type-medical%20AI-blue)
![Models](https://img.shields.io/badge/models-YOLOv5--YOLO26-green)

---

<p align="center">
  <strong>Building a reproducible comparison of YOLO models for medical image detection.</strong>
</p>

<p align="center">
  🚧 Research in progress — results and documentation will continue to be updated.
</p>
::: ​​
