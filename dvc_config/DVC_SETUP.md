# Data Version Control (DVC) Setup

This project uses [DVC](https://dvc.org) to version datasets.

## Initialize DVC (first time only)

```bash
pip install dvc
dvc init
git add .dvc/ .gitignore
git commit -m "chore: initialise DVC"
```

## Track the dataset

```bash
# After downloading raw data via pipeline.py
dvc add data/raw_churn.csv
git add data/raw_churn.csv.dvc data/.gitignore
git commit -m "data: add raw Telco churn dataset v1"
git tag dataset-v1
```

## Remote storage (optional — e.g. Google Drive, S3)

```bash
# S3 example
dvc remote add -d myremote s3://your-bucket/churn-dvc
dvc push

# Google Drive example
dvc remote add -d gdrive gdrive://YOUR_FOLDER_ID
dvc push
```

## Reproduce pipeline stages

```bash
dvc repro   # runs pipeline stages defined in dvc.yaml
```

## Show data lineage

```bash
dvc dag
```

## Switch dataset versions

```bash
git checkout dataset-v1
dvc checkout    # restores the v1 data file
```
