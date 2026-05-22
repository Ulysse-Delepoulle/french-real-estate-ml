# Data

The dataset is **not included** in this repository because it is several hundred MB.

## Source

**DVF - Demandes de Valeurs Foncières 2022**
Published by the French government on [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/).

## Download

Download the 2022 file directly:

```
https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres/20230405-160733/valeursfoncieres-2022.txt
```

Save it as `data/Valeursfoncieres-2022.txt` (pipe-delimited, UTF-8, decimal comma).

## Department boundaries (for the choropleth map)

The file `data/france_departments.geojson` contains French department boundary polygons and is included in the repository. It is used by the choropleth map in Section 6.6.

## Format

| Field | Detail |
|-------|--------|
| Delimiter | `\|` (pipe) |
| Decimal separator | `,` (comma) |
| Encoding | UTF-8 |
| Rows | ~3.8 million property transactions |
| Columns | 43 (see notebook Section 2 for details) |
