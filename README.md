# 🛡️ Adversarial Attack & Defense Lab

> Add noise you can't see, watch an image classifier change its mind — then train it to resist.

An interactive AI-security project: a ResNet-18 scene classifier is attacked with **FGSM** and **PGD**, defended with **PGD adversarial training**, and compared head-to-head in a Streamlit app with live attacks.

![Robustness curves](assets/robustness_curves.png)

## Key results

Dataset: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (6 scene classes, 3,000 test images, resized to 96×96).

| Model | Clean accuracy | PGD-10 @ 2/255 | PGD-10 @ 4/255 | PGD-10 @ 8/255 | Median fooling noise |
|---|---|---|---|---|---|
| Standard | **89.7%** | 33.2% | 4.2% | 0.0% | 2/255 |
| Adversarially trained | 86.4% | **79.5%** | **69.2%** | **42.5%** | 8/255 |

- Noise of **4/255** (about 1.6% of the pixel range, invisible to people) drops the standard model from 89.7% to **4.2%**.
- Adversarial training keeps **69.2%** under the same attack for a **3.3-point** loss in clean accuracy; the median fooling noise rises **4×**.
- Attacks crafted on the standard model barely fool the robust one (87.9% accuracy): robust models learn features that noise tailored to a brittle model does not break.
- FGSM is weaker than PGD on the robust model and accuracy falls smoothly with ε, which is what a genuine defence (not gradient masking) looks like.

## What's inside

- 🎯 **Attack Lab** – pick a sample or upload a photo, choose FGSM/PGD and ε, and watch both models react (original · adversarial · amplified noise · probabilities).
- 🔬 **Smallest fooling noise** – a live search for the minimum ε that flips an image, on both models.
- 📉 **Robustness curves** and trade-off table on the full test set.
- 🔬 **Fooling-radius** distribution, 🔁 **transferability** matrix, 🧠 maths and training curves.

## Project structure

```
adversarial-attack-defense-lab/
├── app.py                 # Streamlit app
├── lab/core.py            # model, FGSM / PGD, loaders
├── notebooks/adversarial_lab.ipynb   # Kaggle notebook (training + analysis)
├── artifacts/             # weights, config, results, samples from the notebook
├── assets/                # README images
├── requirements.txt
└── LICENSE
```

## Run it locally

```bash
git clone https://github.com/D0027/adversarial-attack-defense-lab.git
cd adversarial-attack-defense-lab
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the training

1. Open `notebooks/adversarial_lab.ipynb` on Kaggle, add the dataset above, enable a GPU (T4/P100) and *Run All* (about 20–25 min).
2. Download `adversarial_lab_artifacts.zip` from the notebook output and unzip it into `artifacts/`.

## Method

- **Model:** ResNet-18 from scratch, normalisation inside the network so ε is measured in true pixel space.
- **FGSM:** `x_adv = clip(x + ε · sign(∇ₓ L))`.
- **PGD-10:** random start, 10 steps of size `2.5·ε/10`, projected into the ε-ball each step.
- **Defence:** every batch is paired with a PGD-3 (ε = 4/255) adversarial copy and the model trains on both.
- **Extras:** per-image minimum fooling noise, cross-model transfer, input-gradient saliency.

## Limitations

- Evaluated with PGD-10 and FGSM only; stronger suites such as AutoAttack would likely lower the robust numbers somewhat.
- Small model, 96×96 images and a single dataset — compare trends, not exact figures, with published benchmarks.
- Adversarial training costs clean accuracy and roughly 3× training time.

## Ideas to extend

AutoAttack evaluation · TRADES loss · randomized smoothing for certified robustness · Grad-CAM comparison · black-box attacks.

## References

- Goodfellow, Shlens, Szegedy (2015). *Explaining and Harnessing Adversarial Examples* (FGSM).
- Madry et al. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks* (PGD, adversarial training).
- Intel Image Classification dataset, Kaggle (puneet6060).

## License

MIT
