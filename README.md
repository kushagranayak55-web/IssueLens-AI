# IssueLens AI
### Fine-Tuned Small Language Model for Automated GitHub Issue Classification

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![LoRA](https://img.shields.io/badge/Fine--Tuning-LoRA-blue)
![PEFT](https://img.shields.io/badge/PEFT-Enabled-green)
![Qwen](https://img.shields.io/badge/Qwen3-0.6B-purple)

## Overview

IssueLens AI is a domain-specific small language model fine-tuned to automate GitHub issue classification.

The project adapts Qwen3-0.6B using Supervised Fine-Tuning (SFT) and Low-Rank Adaptation (LoRA) to classify software engineering issues into three categories:

- Bug
- Documentation
- Enhancement

The model generates structured JSON responses, making it suitable for integration into automated issue-triage workflows.

## Hugging Face Model

The fine-tuned model adapter is publicly available on Hugging Face.

[View IssueLens AI Model](https://huggingface.co/Kushagraaaaa05/IssueLens-Qwen3-0.6B)

## Key Features

- Domain-specific language model fine-tuning
- Parameter-Efficient Fine-Tuning (PEFT)
- Low-Rank Adaptation (LoRA)
- Supervised Fine-Tuning (SFT)
- Structured JSON output generation
- Baseline and fine-tuned model benchmarking
- Multiple fine-tuning experiments
- Confusion matrix and classification report analysis
- Public model adapter distribution through Hugging Face

## Training Pipeline

```mermaid
flowchart TD
    A[GitHub Issue Dataset] --> B[Data Cleaning and Preparation]
    B --> C[Train Validation Test Split]
    C --> D[Baseline Evaluation]
    D --> E[LoRA Fine-Tuning V1]
    D --> F[LoRA Fine-Tuning V2]
    E --> G[Model Evaluation]
    F --> G
    G --> H[Performance Comparison]
    H --> I[Final Model Selection]
    I --> J[Hugging Face Model Hub]
```

## Technology Stack

| Component | Technology |
|---|---|
| Base Model | Qwen3-0.6B |
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Framework | Hugging Face Transformers |
| Fine-Tuning | LoRA, PEFT, SFT |
| Training Framework | TRL |
| Data Processing | Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |
| Training Environment | Google Colab |
| Model Distribution | Hugging Face Hub |

## Model Evaluation

All three model variants were evaluated on 265 test samples.

| Metric | Baseline | Fine-Tuned V1 | Fine-Tuned V2 |
|---|---:|---:|---:|
| Accuracy | 66.79% | 66.04% | 63.40% |
| Macro Precision | 69.18% | 67.70% | 65.10% |
| Macro Recall | 54.12% | **69.67%** | 67.53% |
| Macro F1 | 52.08% | **65.99%** | 62.89% |
| Valid JSON Rate | 100% | 100% | 100% |

## Key Results

- Improved Macro F1 from 52.08% to 65.99%.
- Achieved approximately 26.7% relative improvement in Macro F1.
- Improved Macro Recall by 15.55 percentage points.
- Maintained a 100% valid JSON response rate on the test dataset.
- Compared two fine-tuning experiments against the original base model.

## Final Model Selection

Fine-Tuned V1 was selected because it achieved the highest Macro F1 and Macro Recall among the evaluated variants.

Although the baseline achieved slightly higher overall accuracy, V1 demonstrated better balanced classification performance across the three issue categories.

Macro F1 was prioritized because the test dataset contains unequal class distributions.

## Example

### Input

Title: Application crashes during login

Description: The application crashes whenever a user attempts to log in with valid credentials.

### Expected Output

```json
{
  "category": "bug"
}
```

## Repository Structure

```text
IssueLens-AI/
├── IssueLens_Fine_Tuning.ipynb
├── baseline_results.csv
├── fine_tuned_results.csv
├── v2_test_results.csv
├── final_model_comparison.csv
├── .gitignore
└── README.md
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/kushagranayak55-web/IssueLens-AI.git
cd IssueLens-AI
```

Open `IssueLens_Fine_Tuning.ipynb` in Google Colab to explore the training and evaluation pipeline.

Configure the required dependencies, dataset paths, and GPU runtime before reproducing training.

The published LoRA adapter can be downloaded from Hugging Face and loaded alongside its original Qwen3-0.6B base model using PEFT.

## Potential Applications

- Automated GitHub issue triage
- Developer productivity tools
- Software maintenance workflows
- Issue categorization and routing
- Open-source repository management

## Limitations

- Classification is restricted to three predefined categories.
- The model can misclassify ambiguous or overlapping issues.
- Bug recall remains a significant area for improvement.
- Fine-tuning improved Macro F1 but did not improve overall accuracy.
- Evaluation is limited to the available test dataset.
- Additional independent testing is required before production deployment.

## Future Improvements

- Expand and improve training data quality.
- Improve bug classification recall.
- Evaluate on unseen repositories.
- Integrate with GitHub APIs.
- Develop an automated issue-triage service.

## Author

**Kushagra Nayak**

[GitHub Profile](https://github.com/kushagranayak55-web)

---

Engineered by Kushagra Nayak
