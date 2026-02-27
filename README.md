# Weak Supervision for YouTube Spam Detection (Cross-Channel Evaluation)

## Overview
This project demonstrates a data labeling pipeline using weak supervision with Snorkel.  
The goal is to classify YouTube comments as spam or non-spam (ham) without relying on fully labeled training data.

Instead of manually labeling large datasets, the system uses multiple heuristic labeling functions (LFs) and a Snorkel label model to generate probabilistic labels.  
These labels are then used to train a downstream classifier.

This lab is adapted and modified from the original course repository to include a cross-channel evaluation setting, making the experiment more realistic and reducing potential data leakage.

---

## What I Changed (Compared to the Original Lab)

The original lab trains and tests on comments sampled from the same YouTube video.  
In this version, I implemented a **cross-channel dataset split** to evaluate model generalization across different videos.

### Key Modification:
- **Training data:** merged comments from `Youtube01` to `Youtube04`
- **Test data:** all comments from `Youtube05`
- The model is evaluated on a completely unseen YouTube channel

This modification better reflects real-world deployment scenarios where spam patterns may vary between channels.  
All other Snorkel components remain unchanged to allow fair comparison.

---

## Dataset

The dataset consists of YouTube comment spam data collected from five different videos:

- `Youtube01-Psy.csv`
- `Youtube02-KatyPerry.csv`
- `Youtube03-LMFAO.csv`
- `Youtube04-Eminem.csv`
- `Youtube05-Shakira.csv`

Each file contains:
- `content`: comment text  
- `class`: ground truth label (0 = ham, 1 = spam)

During training, ground truth labels are hidden to simulate a weak supervision setting.

---

## Project Structure

```
Data_Labeling_Labs/
│
├── data/
│   ├── Youtube01-Psy.csv
│   ├── Youtube02-KatyPerry.csv
│   ├── Youtube03-LMFAO.csv
│   ├── Youtube04-Eminem.csv
│   └── Youtube05-Shakira.csv
│
├── utils.py
├── 01_weak_supervision_cross_channel.ipynb
├── 02_data_augmentation_cross_channel.ipynb
├── 03_data_slicing_cross_channel.ipynb
├── requirements.txt
└── README.md
```

---

## Environment Setup

Recommended Python version: **Python 3.8+**

Install dependencies:

```bash
pip install -r requirements.txt
```

If spaCy model is required:

```bash
python -m spacy download en_core_web_sm
```

---

## How to Re-run the Lab

### Step 1: Run the main weak supervision pipeline

Open and run:

```
01_weak_supervision_cross_channel.ipynb
```

Then select:

```
Kernel → Restart & Run All
```

This notebook will:

1. Load the cross-channel dataset split  
2. Define labeling functions (LFs)  
3. Generate noisy labels using Snorkel  
4. Train a label model  
5. Train a downstream classifier  
6. Evaluate performance on the held-out YouTube channel  

---

## Results

The model was evaluated using the cross-channel split:

- **Training data:** Youtube01–Youtube04  
- **Test data:** Youtube05 (held-out channel)  

### Overall Performance
- **Test Accuracy (Youtube05): 90.5%**
- **Overall F1 Score (Train): 0.919**

The cross-channel setup provides a more realistic evaluation compared to random splits within the same video.

---

## Data Slicing Analysis

To further analyze model behavior, data slicing was applied to evaluate performance across different comment subsets.

The lowest-performing slice was:

- **short_link_pred → F1 = 0.545**

This slice corresponds to comments containing short URLs.

Compared to the overall F1 score of 0.919, the significant drop indicates that spam messages with short links are harder to detect using the current labeling functions.

This suggests that additional URL-based labeling functions or feature engineering may improve performance on link-based spam.

---

## Notes

- The primary modification in this lab is the dataset splitting strategy.
- The slicing analysis highlights specific weaknesses of the model.
- The pipeline can be extended by adding more labeling functions or alternative classifiers.
- All experiments are fully reproducible using the provided notebooks.

---

## References

- Snorkel: https://snorkel.ai  
- Ratner et al., *Snorkel: Rapid Training Data Creation with Weak Supervision*