![Building Heating Load](docs/banner.svg)

# Building Heating Load Prediction

**Python · TensorFlow/Keras · scikit-learn · regression · model validation**

Can a building's heating load be estimated from basic design features, before anyone pays for a full energy simulation? And does the model still work on a building shape it has never seen?

**Answer:** on a normal random split the neural network looks almost perfect (R² 0.996). On unseen building shapes **its error is about nine times larger** (R² 0.69). It can fill gaps between designs it knows, but it should not be trusted on new shapes.

![Error on familiar and unfamiliar building shapes](reports/figures/generalisation.png)

## Results

Root mean squared error, in the dataset's own units. Heating load averages 22.3, with a standard deviation of 10.1.

| Model | Random split | Unseen shapes |
| --- | --- | --- |
| Mean baseline | 10.11 | 10.85 |
| Linear regression | 2.89 | 6.45 |
| Random forest | **0.51** | 6.28 |
| Neural network | 0.64 (average of 5 seeds) | **5.65** |

- **Why the scores differ so much:** the 768 rows are variations on just 12 building shapes. A random split puts versions of every shape in both training and test data.
- **A random forest beats the neural network** on the random split, with far less tuning. The two unseen-shape scores are too close, on 12 shapes, to call a winner.
- **Activation mattered most.** Switching from ReLU to tanh cut validation error from 2.79 to 0.56. The five network layouts scored within 0.07 of each other.

## What I did

Individual project. I diagnosed 528 empty rows in the supplied file as an export fault, encoded and scaled the features without leakage, built a linear baseline, compared five network layouts, tuned one setting at a time, and checked stability across seeds. I used an AI assistant for code review and debugging, and to challenge my reading of the optimiser results.

For this repository the notebook was refactored into a tested pipeline and re-run with a new random seed. The original reported a test RMSE of 0.57 for its best seed and 0.66 on average over three, which is consistent with the figure above. The random forest and the unseen-shape test were added at this stage, and they changed the conclusion. That work was also AI-assisted.

## Skills shown

| Skill | Where to see it |
| --- | --- |
| Questioning a result that looks too good | [`test_metrics_unseen_shapes.csv`](reports/test_metrics_unseen_shapes.csv), `grouped_folds` in [`src/pipeline.py`](src/pipeline.py) |
| Controlled neural network experiments | [`validation_experiments.csv`](reports/validation_experiments.csv) |
| Fair baselines | [`test_metrics_random_split.csv`](reports/test_metrics_random_split.csv) |
| Checking sensitivity to random seeds | [`seed_stability.csv`](reports/seed_stability.csv) |
| Leakage-safe preprocessing | [`tests/test_pipeline.py`](tests/test_pipeline.py) |

## Data

768 simulated residential designs with eight features. Included in [`data/`](data) under a Creative Commons Attribution 4.0 licence.

> Tsanas, A. and Xifara, A. (2012). *Energy Efficiency* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307

## Method

1. One-hot encode orientation and glazing distribution, and scale the rest using training rows only.
2. Split 56% training, 14% validation, 30% test.
3. Compare five layouts, then tune activation, optimiser, learning rate and dropout one at a time on validation error.
4. Score the chosen network and the baselines on the test set.
5. Repeat with whole shapes held out: six folds, two unseen shapes each.

## Validation

- No candidate network is scored on the test set, only the final choice.
- The final network is trained with five seeds. Test RMSE ranges from 0.60 to 0.69.
- Tests confirm that grouped folds never share a building shape.

## Limitations

- The data is simulated. No real building was measured.
- Twelve shapes is a small sample for judging performance on new ones.
- The network settings were chosen on the random split, then reused for the unseen-shape test.
- The baselines trained on 537 rows, while the network used 429 and kept 108 for early stopping.
- The source page does not state the unit for heating load, so none is claimed here.
- Validation ranking of the five layouts changed between the original run and this one, so no layout should be called best.

## Run it

```bash
git clone https://github.com/Yusuf047/building-heating-load-prediction.git
cd building-heating-load-prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python evaluate.py --quick            # checks the install in under a minute
python evaluate.py                    # full run, about 10 minutes on two CPU cores
```

Tested on Python 3.13. No API keys are needed. To run the checks:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

## Files

| Path | Purpose |
| --- | --- |
| `src/pipeline.py` | Loading, splits, models and metrics |
| `evaluate.py` | Regenerates every table in `reports/` |
| `data/energy_efficiency.csv` | Source data with readable column names |
| `docs/data_dictionary.md` | Column meanings |

## Licence

The code is released under the [MIT licence](LICENSE). The dataset is not mine and stays under CC BY 4.0, with the credit given above.

This is a postgraduate coursework project, not a certified energy assessment tool.
