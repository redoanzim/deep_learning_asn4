# Campus Waste Classification — Transfer Learning with ResNet50

## 1. Environment
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your computer from https://pytorch.org/get-started/locally/ if the default installation does not support your GPU.

## 2. Dataset
Put images into one folder per category:

```text
dataset/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  organic/
```

At least five categories are required. Use a reasonable number of varied images per class (ideally hundreds if available). Images should be real campus waste photographs and not repeated copies.

## 3. Run
From the project root:

```bash
python main.py
```

The script creates a stratified 70/15/15 train/validation/test split in `data_split/`, trains the model, evaluates both conditions, and saves results in `outputs/`.

If you change the source dataset, delete `data_split/` before rerunning so the split is regenerated. Keep the split unchanged for a valid before/after comparison.

## 4. Experiments
- Before fine-tuning: ImageNet ResNet50 average-pooling features; a logistic-regression linear probe is trained on training features and evaluated on the held-out test set.
- After fine-tuning: ResNet50 classification head is trained first, then `layer4` and the head are fine-tuned. The model's classifier is evaluated on the same test set.
- Embeddings: PCA, t-SNE and UMAP are computed from the same test images in each condition.
- Metrics: accuracy, weighted precision, weighted recall, weighted F1, per-class report, confusion matrix and a high-dimensional silhouette score.

## 5. Important experimental notes
1. Do not put images of the same physical object, burst-photo sequence, or near-duplicate image in both train and test. Prefer splitting by object/session/location before copying files. The included random image-level split is a starter implementation and cannot detect physical-object duplicates.
2. The test set must not be used to choose epochs, hyperparameters or preprocessing.
3. t-SNE/UMAP are exploratory visualizations. Their apparent cluster separation is not proof of good classification. Report test metrics and high-dimensional measures too.
4. Compare results from the same held-out test images. PCA preserves global linear variance; t-SNE emphasizes local neighborhoods and can distort global distances; UMAP balances local and some global structure.
5. This is a single-campus experiment. Test on a separate campus to assess domain generalization before claiming a reliable real-world system.
6. The baseline linear probe and fine-tuned end-to-end classifier are different evaluation protocols; explain this in the report. For a strictly matched classifier comparison, also train a linear probe on the fine-tuned train embeddings and evaluate it on fine-tuned test embeddings.

## 6. Main output files
- `before_after_comparison.csv`
- `before_finetuning_metrics.csv`, `after_finetuning_metrics.csv`
- per-condition classification reports and confusion matrices
- `before_pca.png`, `before_tsne.png`, `before_umap.png`
- `after_pca.png`, `after_tsne.png`, `after_umap.png`
- `training_loss.png`, `training_acc.png`, `training_history.csv`
- `best_finetuned_model.pth`

## 7. GitHub
Create a new GitHub repository, then from this folder run:

```bash
git init
git add .
git commit -m "Campus waste transfer learning experiment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Do not upload a large dataset unless your instructor requires it and repository size permits it. You can instead provide a dataset download link and document its source/licence.
