# French Real Estate Price Analysis (DVF 2022)

Analysis of ~1.4 million French property transactions from the 2022 DVF dataset (Demandes de Valeurs Foncières), published by the French government on [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/).

The notebook covers data cleaning, exploratory analysis, KMeans clustering, and a comparison of five regression models to predict apartment prices in Paris.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook --notebook-dir .
```

Then open `notebooks/french_real_estate_analysis.ipynb`.

## Data

The dataset is not included in this repository. See `data/README.md` for download instructions.

## Project structure

```
notebooks/    cleaned analysis notebook
src/          reusable Python modules (data_loader, preprocessing, models)
data/         dataset download instructions and department boundary map
```
