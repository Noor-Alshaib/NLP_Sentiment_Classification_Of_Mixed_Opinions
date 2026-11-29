# Sentiment Classification of Mixed-Opinion Movie Reviews

NLP course project (ARTI 452) — Option 2: Review Sentiment Analysis

**Team:** Ghina Alshehri, Noor Alshaib, Zainab Alkhadrawi

## Overview
The notebook accepts a movie review and returns **Positive** or **Negative**. It compares two methods:

- **TF-IDF + Logistic Regression** (traditional machine learning)
- **DistilBERT** (fine-tuned pretrained language model)

**Experimental question:** Which method classifies mixed-opinion movie reviews (reviews containing both positive and negative opinions) more reliably?

Mixed-opinion reviews are detected automatically with contrast markers (*but, although, however, yet, despite*, ...) and VADER sentiment scores for each segment of the review.

## Results

| Test set | Model | Accuracy | Macro F1 |
|---|---|---|---|
| Full test set (1,066 reviews) | TF-IDF + Logistic Regression | 78.24% | 0.7823 |
| | DistilBERT | **85.18%** | **0.8517** |
| Mixed-opinion subset (45 reviews) | TF-IDF + Logistic Regression | 66.67% | 0.6640 |
| | DistilBERT | **82.22%** | **0.8200** |

DistilBERT is more reliable on mixed-opinion reviews: Logistic Regression drops 11.6 accuracy points on the mixed-opinion subset, while DistilBERT drops 3.0. The subset is small (45 reviews), and the detection rule was 61% precise in a manual check of 100 flagged reviews.

![Model comparison](figures/model_comparison.png)

## How to run
1. Open `Sentiment_Classification_Of_Mixed_Opinions_Code.ipynb` in **Google Colab**.
2. Select a GPU: *Runtime → Change runtime type → T4 GPU*.
3. Upload `mixed_opinion_verification_updated.csv` to the notebook's folder (the Files panel on the left).
4. Run *Runtime → Restart session and run all*.

The dataset downloads automatically from Kaggle with `kagglehub`. DistilBERT is fine-tuned inside the notebook (several minutes on a T4 GPU); the trained model is not stored in this repository because of its size (about 250 MB). Retraining may change the DistilBERT results slightly.

To classify your own review, type it into the text box in the **Try It** section and run that cell.

## Files
| File | Description |
|---|---|
| `Sentiment_Classification_Of_Mixed_Opinions_Code.ipynb` | Main notebook: data preparation, both models, mixed-opinion detection, evaluation and Try It |
| `mixed_opinion_verification_updated.csv` | 100 flagged reviews with manual labels (required by the notebook) || `figures/` | Model comparison chart and confusion matrices |
| `results/model_comparison.csv` | Accuracy and macro F1 for both models on each test set |

## Sources
- Dataset: "Movie Review Data Set from Rotten Tomatoes," Kaggle — https://www.kaggle.com/datasets/thedevastator/movie-review-data-set-from-rotten-tomatoes (originally from B. Pang and L. Lee, ACL 2005)
- V. Sanh et al., "DistilBERT, a distilled version of BERT," 2019 — https://arxiv.org/abs/1910.01108
- C. J. Hutto and E. Gilbert, "VADER," ICWSM 2014 — https://ojs.aaai.org/index.php/ICWSM/article/view/14550
- Libraries: scikit-learn, Hugging Face Transformers and Datasets, PyTorch, NLTK, pandas, NumPy, Matplotlib, seaborn
- AI assistance: ChatGPT (OpenAI) and Claude (Anthropic) were used to help write and debug parts of the code. All AI-assisted code was run, checked and reviewed by the team.
