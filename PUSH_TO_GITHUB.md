# Push to GitHub (user: D0027)

1. Create an empty repo named `adversarial-attack-defense-lab` on https://github.com/new
   (no README, no .gitignore, no license: they already exist here).
2. Copy the 11 files from your Kaggle zip into `artifacts/`.
3. In a terminal, inside this folder:

```bash
git init
git add .
git commit -m "Adversarial Attack & Defense Lab: FGSM/PGD attacks, adversarial training, Streamlit demo"
git branch -M main
git remote add origin https://github.com/D0027/adversarial-attack-defense-lab.git
git push -u origin main
```

Optional (GitHub CLI): `gh repo create D0027/adversarial-attack-defense-lab --public --source=. --push`
