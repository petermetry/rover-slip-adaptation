# Slip prediction that adapts while driving

How much will the wheels slip on the slope ahead, on soil the rover cannot see? This project compares five predictors that learn from (slope, slip) pairs while a simulated rover drives over changing soil.

The best one keeps a probability for each of 400 simulated soils and updates it with every measurement. After a few metres on gentle ground it predicts slip on steep ground.

![The filter while the rover drives](figures/traverse.gif)

## Results

RMS error of the predicted slip on slopes of 4 to 20 deg, 60 traverses of 300 m with a new soil every 30 to 100 m:

| predictor | same soil model | soils 25 % off the model | dig-ins missed | false alarms |
|---|---:|---:|---:|---:|
| average soil | 0.227 | 0.214 | 2.8 % | 60.2 % |
| Bayesian regression | 0.265 | 0.212 | 19.7 % | 18.2 % |
| regression with forgetting | 0.153 | 0.145 | 4.5 % | 19.6 % |
| regression with change detection | 0.102 | 0.107 | 1.5 % | 16.6 % |
| **soil-bank Bayes filter** | **0.070** | **0.102** | 2.6 % | **10.4 %** |

(The last two columns are for soils that deviate from the model.)

- A regression that learns from all data without forgetting is no better than not learning at all, and its 95 % interval holds in fewer than half of the cases.
- When the wheel model is wrong, the filter loses most of its lead over change detection.
- 100 soils in the bank are enough.

![Comparison](figures/comparison.png)

## How it works

A wheel has to slip to pull. The soil decides how much, and the curves are steep: on the soil drawn here a slope of 10 deg already needs 60 % slip.

![Stresses under the wheel](figures/wheel.png)

Every measurement removes soils that do not fit. After 12 measurements on slopes below 10 deg, 23 of the 400 soils are left, and they say what will happen at 15 deg:

![The soil bank](figures/filter.png)

![One traverse](figures/traverse.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt
cd src
python run.py       # builds the soil banks and runs all traverses; about 10 min
python figures.py
python explain.py   # wheel.png and filter.png
python animate.py   # traverse.gif; needs ffmpeg
```

| file | purpose |
|---|---|
| `src/terramechanics.py` | rigid-wheel model (Bekker, Janosi-Hanamoto, Wong-Reece) and slip curves |
| `src/predictors.py` | the five predictors |
| `src/run.py` | traverses, metrics and sensitivity tests |

## Limits

All data are simulated. Slip depends on slope and soil only; cross-slopes, turning, rocks and wheel wear are left out.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
