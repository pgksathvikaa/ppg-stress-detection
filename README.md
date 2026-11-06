# PPG stress detection (prototype)

A small prototype that detects stress from wrist signals. It uses heart rate from wrist PPG and electrodermal activity (EDA), each compared with the person's own calm level, and it is tested only on people the model has never seen.

Built in October 2026 for discussions with Dr Kunal Gupta at the Auckland Bioengineering Institute.

## Results

Each model is trained on 14 people and tested on the 15th, for all 15 people. The test set is 2,027 good-quality 60-second windows, 38% of them stress.

| Model | Balanced accuracy (95% interval) | AUC |
|---|---|---|
| Simple rule: heart rate more than 10 bpm above calm | 0.763 | – |
| Model 1: heart rate above calm | 0.762 (0.69–0.84) | 0.827 |
| Model 2: heart rate + EDA as a percentage of calm | 0.928 (0.90–0.96) | 0.977 |
| Model 2 on a harder test: stress vs amusement only | 0.888 (0.81–0.95) | 0.947 |

Model 2 beats model 1 by 0.09 to 0.24 (95% interval).

## Notebooks

Run these in Google Colab, in this order. They read and write a Google Drive folder called `PPG_Stress`.

| Order | Notebook | What it does |
|---|---|---|
| 1 | `ppg_stress_part0.ipynb` | Downloads WESAD, saves each person's wrist signals and finds the heartbeats for all 15 |
| 2 | `ppg_stress_part1.ipynb` | Works through the method on one person, then builds 60-second windows, checks signal quality and sets each person's calm level |
| 3 | `ppg_stress_part2.ipynb` | Builds and tests the models, then saves them |

Parts 1 and 2 are saved with their outputs, so you can read the results here without running anything. Part 0 only prepares files.

## Saved models

`ppg_stress_models.pkl` holds both models, trained on all 15 people, and the 2,027-window table they were trained on (features only, no raw signals). It was made in Google Colab with Python 3.13, NumPy 2.4 and scikit-learn 1.6, and other versions may warn or fail to load it.

```python
import pickle
import pandas as pd

with open("ppg_stress_models.pkl", "rb") as f:
    bundle = pickle.load(f)

windows = pd.DataFrame(bundle["windows"])
features = bundle["features"]["model_2"]
windows["score"] = 100 * bundle["models"]["model_2"].predict_proba(windows[features])[:, 1]
```

A score of 50 or more counts as stress. To score new data, give the model one row per 60-second window, with `HR_above_calm` (bpm above the person's calm level) and `EDA_vs_calm` (mean EDA as a percentage of their calm level).

The models have already seen these windows, so scoring them gives a higher figure (balanced accuracy 0.946 for model 2) than the leave-one-person-out results above. Use the results above for any claim about accuracy.

## Data

This repository contains no raw data. The notebooks use WESAD, which is available for scientific, non-commercial use with credit to its owners:

Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). Introducing WESAD, a multimodal dataset for wearable stress and affect detection. *ICMI 2018*. https://doi.org/10.1145/3242969.3242985

## Limits

- The data come from 15 people, one lab protocol and one wrist device.
- Stress induced in a lab is not depression. This prototype makes no clinical claim.
- EDA recovers slowly after stress, which can cause false alarms in the calm periods that follow.
- The gain comes from adding EDA. Raw EDA has not been compared with EDA as a percentage of calm.

## Next step

Compare the beat detection and the EDA features with NeuroKit2.
