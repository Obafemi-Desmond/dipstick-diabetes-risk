# Benchmark data (not included)

The modelling pipeline was checked on the Pima Indians Diabetes Dataset (PIDD): 768 records, 268 with diabetes and
eight inputs (Smith et al., 1988). It is not redistributed here. To rerun the benchmark, download the commonly used
copy without a header row and save it as `benchmark/pima-indians-diabetes.csv`, for example:

```bash
curl -L -o benchmark/pima-indians-diabetes.csv https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
```

The file must have nine columns in this order: pregnancies, glucose, blood pressure, skinfold thickness, insulin,
body mass index, diabetes pedigree function, age and outcome. Zero values in glucose, blood pressure, skinfold
thickness, insulin and body mass index are treated as missing by `code/train_models.py`.
