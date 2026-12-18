# iGAT-Skin-Cancer-Prediction

## Overview

This repository contains the source code for an inductive Graph Attention Network (iGAT) framework developed to predict skin cancer types (melanoma, squamous cell carcinoma [SCC], and basal cell carcinoma [BCC]) using a biological interaction network integrating molecular and microbial factors.

The framework uses graph-based learning to classify risk factors into three cancer categories. Two experimental settings (Experiments A and B) were implemented to evaluate model performance under different graph information conditions. Model and dataset stability analyses were also performed.

## Repository Structure

```text
iGAT-Skin-Cancer-Prediction/
│
├── Grafo_sinerror_copy.py
├── GAT_layers.py
├── iGAT_training.py
├── iGAT_predict.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── splits/
│       └── (dataset partitions not included)
│
├── models/
│   └── (trained models not included)
│
└── results/
    └── (generated results not included)
```

## Source Code

The repository contains four Python scripts:

- **Grafo_sinerror_copy.py**: Constructs the multicancer biological interaction network from molecular and microbial factors and their associated interactions.
- **GAT_layers.py**: Defines the custom Graph Attention Network (GAT) layer. The attention computation is implemented using separate source and target attention contributions, avoiding the explicit construction of a concatenated feature tensor.
- **iGAT_training.py**: Implements model training, evaluation, and stability analyses for Experiments A and B.
- **iGAT_predict.py**: Performs predictions for input factors using the trained Experiment A model.

## Experimental Design

### Experiment A: Full Network Information

Experiment A retains the graph connections between validation/test factors and their corresponding cancer nodes during model training. This setting evaluates classification performance when the complete biological interaction network is available.

### Experiment B: Masked Cancer Associations

Experiment B removes direct connections between validation/test factors and cancer nodes while retaining their interactions with other biological nodes. This setting evaluates model performance when direct cancer associations for validation/test factors are unavailable.

### Model and Dataset Stability

Two stability analyses were conducted for each experimental setting:

- **Model stability:** Evaluates variability across 10 random initialization seeds while keeping the dataset partition fixed.
- **Dataset stability:** Evaluates variability across 10 different dataset partitions while keeping the model training seed fixed.

## Model Architecture

The iGAT model uses five node-category features:

- Cancer
- Gene/Protein
- Metabolite
- Microbiota
- miRNA

The architecture consists of two graph attention layers with 128 and 64 hidden units, respectively, followed by dropout (0.5) and a three-class softmax output layer.

The model was implemented using TensorFlow and optimized with the Adam optimizer and sparse categorical cross-entropy loss. Training was performed for a maximum of 500 epochs, with early stopping (patience = 30; minimum delta = 0.001).

## Model Evaluation

Model performance was evaluated using:

- Test accuracy
- Balanced accuracy
- Macro-F1 score
- Weighted F1 score
- Class-specific and macro ROC-AUC
- Confusion matrices
- Learning curves

## Requirements

The computational environment used for the project was Python 3.11.13.

Install the required packages using:

```bash
pip install -r requirements.txt
```

The package versions are specified in `requirements.txt`.

## Input Data

The input data files are not publicly included in this repository.

The scripts require the following files:

- `data/Factors_risks.xlsx`: Contains the biological factors associated with melanoma, SCC, and BCC, as well as their interaction information. The workbook includes factor sheets (`Melanoma`, `SCC`, and `BCC`) and interaction sheets (`Interaction_m`, `Interaction_scc`, and `Interaction_bcc`).
- `data/Factors.xlsx`: Contains factors used for prediction.
- `data/Factors_news.xlsx`: Contains additional factors and their associated information for prediction.
- `data/splits/GCN_Experiment_A_split.npz`: Dataset partition used for Experiment A and its model stability analysis.
- `data/splits/GCN_Experiment_B_split.npz`: Dataset partition used for Experiment B and its model stability analysis.
- `data/splits/Dataset_Split_Seed_40.npz` to `Dataset_Split_Seed_49.npz`: Ten dataset partitions required for dataset stability analyses.

These files must be placed in the specified directories before running the corresponding scripts.

## Running the Scripts

Run the scripts from the repository root directory.

### 1. Construct the biological interaction network

```bash
python Grafo_sinerror_copy.py
```

### 2. Train and evaluate the iGAT models

```bash
python iGAT_training.py
```

This script executes the six training and stability-analysis sections sequentially:

1. Experiment A main training.
2. Experiment A model stability.
3. Experiment A dataset stability.
4. Experiment B main training.
5. Experiment B model stability.
6. Experiment B dataset stability.

The required input partition files must be available before execution. Running the complete script may require substantial computational time.

### 3. Perform predictions

```bash
python iGAT_predict.py
```

The prediction script loads the trained model:

`models/iGAT_Experiment_A_train.keras`

It also requires the corresponding prediction input files described in the Input Data section.

## Output Files

Generated models and results are stored locally in the following directories:

- `models/`: Trained iGAT models and model weights.
- `results/`: Evaluation metrics, prediction reports, and generated figures.
- `data/splits/`: Dataset partition files.

These outputs are not included in the public repository.

## Reproducibility and Data Availability

The repository provides the Python source code and package requirements used to implement the iGAT framework.

The input Excel files, dataset partition files, trained models, and generated results are not included in the repository. Therefore, execution of the complete workflow requires access to the corresponding input data and partition files.

The code and experimental descriptions are provided to support methodological transparency and facilitate implementation of the proposed framework.