# Room Occupancy Estimation

Estimates how many people are in a room (0 to 3) from temperature, light, sound, CO2 and motion sensors, without using a camera.

I compared five machine learning models and chose a small neural network, which got the count right for 99.6% of the validation samples. Built for EEE4114F at the University of Cape Town, 2026.

## The problem

Knowing how many people are in a room is useful for controlling lighting, heating and ventilation. Cameras can do this but raise privacy concerns, so this project tests whether ordinary environmental sensors are enough.

## The data

The data comes from the [Room Occupancy Estimation dataset](https://www.kaggle.com/datasets/ananthr1/room-occupancy-estimation-data-set/data). Seven sensor nodes in a 6 m by 4.6 m room sent readings every 30 seconds.

I worked with a subset of 6,077 readings supplied by the course, with no missing values and 16 features:

| Sensor type | Features |
| --- | --- |
| Temperature | `S1_Temp` to `S4_Temp` |
| Light | `S1_Light` to `S4_Light` |
| Sound | `S1_Sound` to `S4_Sound` |
| CO2 | `S5_CO2`, `S5_CO2_Slope` |
| Motion | `S6_PIR`, `S7_PIR` |

The room was empty in 81% of the readings. A model that always guessed "empty" would therefore score 81%, so accuracy needs to be read against that figure.

![Number of readings for each occupancy count](images/class_distribution.png)

## Method

1. **Explore:** check ranges, missing values, class balance and correlations between sensors.
2. **Split:** keep 80% for training and 20% for validation, with the same mix of occupancy counts in each.
3. **Scale:** standardise every feature inside a scikit-learn pipeline, so the same scaling is applied when the model is used.
4. **Compare:** test five regression models with 5-fold cross-validation on the training data.
5. **Evaluate:** train the best model on all the training data, then test it on the validation data.

The models predict a continuous number, which is rounded to the nearest whole person.

## Results

### Choosing a model

Root mean squared error (RMSE) shows how far predictions are from the true count, so lower is better.

| Model | Cross-validation RMSE |
| --- | ---: |
| **Neural network (64 and 32 neurons)** | **0.123** |
| k-nearest neighbours (k = 7) | 0.162 |
| Ridge regression | 0.298 |
| SGD regression | 0.300 |
| Lasso regression | 0.304 |

The three linear models had more than twice the error of the neural network, which suggests the link between the sensors and the number of people is not a simple straight line.

### Final model on the validation data

| Metric | Value |
| --- | ---: |
| Accuracy after rounding | 99.6% |
| Weighted F1 score after rounding | 0.996 |
| RMSE | 0.089 |
| Mean absolute error | 0.031 |
| R² | 0.990 |

It got 5 of the 1,216 validation samples wrong, each by one person.

![Confusion matrix for the validation data](images/confusion_matrix.png)

### Which sensors matter

I shuffled one feature at a time and measured how much worse the model became. Temperature sensor 3 mattered most, followed by light sensor 1 and temperature sensor 4. The rate of change of CO2 was more useful than the CO2 level itself.

![Importance of each sensor to the model](images/feature_importance.png)

## Limitations

- **The scores may be optimistic.** Readings are 30 seconds apart and were split at random, so the validation data contains readings very similar to ones in the training data. Splitting by day would be a tougher test.
- **One room only.** The model learned this room's sensor positions and conditions, so it would need retraining for another room.
- **Few occupied samples.** Only 275 readings had exactly one person in the room.

## Use the saved model

`model.joblib` contains both the scaling and the trained network. It was saved with scikit-learn 1.8.0, which `requirements.txt` installs.

```bash
pip install -r requirements.txt
```

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("model.joblib")

reading = pd.DataFrame([{
    "S1_Temp": 26.19, "S2_Temp": 25.81, "S3_Temp": 25.63, "S4_Temp": 26.31,
    "S1_Light": 118, "S2_Light": 23, "S3_Light": 190, "S4_Light": 13,
    "S1_Sound": 1.20, "S2_Sound": 0.48, "S3_Sound": 1.85, "S4_Sound": 0.48,
    "S5_CO2": 655, "S5_CO2_Slope": 2.942308, "S6_PIR": 0, "S7_PIR": 1,
}])

people = np.clip(np.round(model.predict(reading)), 0, 3).astype(int)
print(people[0])  # 2
```

## Run the notebook

You can read `room_occupancy.ipynb` on GitHub with all its results. To run it again you need two files next to it:

- `X_student.csv`: the 16 feature columns listed above
- `y_student.csv`: one column, `Room_Occupancy_Count`

The course's subset is not included here. You can make both files from the full dataset, but the results will differ from the ones shown.

```bash
jupyter notebook room_occupancy.ipynb
```

## Files

| File | Contents |
| --- | --- |
| `room_occupancy.ipynb` | Full analysis, from exploring the data to testing the model |
| `model.joblib` | Trained model, ready to use |
| `requirements.txt` | Python packages needed |
| `images/` | Charts used in this README |

## Author

Mokhele Malepe
