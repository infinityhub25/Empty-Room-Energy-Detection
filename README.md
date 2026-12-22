# EMPTY ROOM ENERGY DETECTION

Predicting whether a room is occupied every 5 minutes from data a building already records, and flagging the electricity wasted while the room is empty. Includes an interactive Streamlit dashboard.

Developed for the **AIML Club** Applied Machine Learning problem statement, Buildings / Energy track, using the public ROBOD dataset.

## INTRODUCTION

In college buildings, lights, ceiling fans and air-conditioning usually follow fixed timetables or manual switching, not whether anyone is actually in the room. When a class ends early or a lab empties for lunch, the equipment keeps running. Cameras can detect people but raise privacy concerns, and timers cannot react to cancelled classes or holidays.

This project uses data the building already records (air quality, sound, Wi-Fi, energy meters and weather) to tell when a room is empty, with no new sensors or cameras, and then estimates how much electricity is wasted.

## OBJECTIVE

- Predict room occupancy (`occupant_presence`) for every 5-minute slot in five rooms
- Generalise across lecture rooms, offices and a library, and across a later period with different usage
- Stay reliable when lights or equipment are left on in an empty room
- Balance both classes using Macro-F1 as the primary metric
- Turn predictions into a waste flag and an estimate of wasted kWh
- Provide a live dashboard for exploring the results

## DATASET

[ROBOD](https://github.com/ideas-lab-nus/robod) (Room-level Occupancy and Building Operation Dataset), NUS SDE4 building, Singapore.

- 39,168 labelled training rows (7 Sep to 10 Dec 2021) and 12,960 test rows (13 to 23 Dec 2021)
- 5 rooms: 2 lecture rooms, 2 office spaces, 1 library
- Readings every 5 minutes, weekdays only; indoor environment, Wi-Fi, energy, HVAC and weather columns
- Time-based split: earlier dates train, later dates test

## APPROACH

**Step 1: Data foundation**

Timestamps are parsed in Singapore time, gaps between days are respected, and missing readings are filled using past values only, so no future information leaks in.

**Step 2: Feature engineering**

Time of day, rolling and lag features, per-room z-scores, Wi-Fi per seat, and comparison with the same day's 00:00 to 06:00 level, when rooms are normally empty. New weather features (dew point, indoor-outdoor temperature and humidity gaps, rain so far) help the model cope with different weather.

**Step 3: Model benchmarking**

Twelve models were compared under identical forward-chained validation (earlier weeks train, later weeks test, rows never shuffled):

- Random Forest baseline on 5 features
- Logistic Regression, Random Forest, Extra Trees
- HistGradientBoosting, XGBoost, LightGBM
- LightGBM with weather augmentation
- GRU and LSTM over the previous 2 hours of readings
- An equal-weight ensemble of Extra Trees, HistGradientBoosting, XGBoost, LightGBM and GRU (selected)

**Step 4: Robustness checks**

Ablation without lighting and illuminance features, scores by room type and weather, a temperature and humidity stress test, and a drift check between training and test periods.

**Step 5: Waste decision layer**

A slot is flagged as waste when the room is predicted empty and lighting, fan or plug-load energy is above 1.5 times its night-time standby level. Wasted kWh is summed per room per week.

**Step 6: Dashboard**

Results are explored in a Streamlit app with room and date filters, timelines, heatmaps and waste summaries.

## KEY RESULTS

Forward-validated on labelled rows from November to 10 December 2021.

| Model | Macro-F1 | Macro-F1 (tuned threshold) |
|---|---|---|
| **Ensemble (selected)** | **0.896** | **0.899** |
| HistGradientBoosting | 0.895 | 0.894 |
| XGBoost | 0.894 | 0.890 |
| Random Forest baseline (5 features) | 0.878 | 0.874 |
| GRU | 0.877 | 0.877 |
| LSTM | 0.872 | 0.873 |

- **Precision (occupied):** 0.880
- **Recall (occupied):** 0.911
- **MCC:** 0.792
- **ROC-AUC:** 0.951

The ensemble beat the 5-feature baseline by about 0.02 Macro-F1. GRU and LSTM did not beat the tree models here, so they are used as ensemble members rather than on their own. The full table is in `model_metrics.csv` and the plots are in `evaluation_plots.png`.

**Estimated waste, 13 to 23 Dec 2021:** about 1,730 slots flagged and about 159 kWh of waste (14.2% of the energy used), mostly in Rooms 1 and 4. These are estimates on predicted occupancy.

## FEATURES

- Occupancy probability for every 5-minute slot, using only current and earlier readings
- Waste flag with estimated wasted kWh per room and week
- Illustrative cost and CO2 figures with editable prices
- Model comparison with precision, recall, F1, MCC, ROC-AUC and calibration plots
- Interactive dashboard: overview, room timeline, heatmap, energy waste, models

## TECHNOLOGY STACK

**Modeling:** Scikit-Learn, XGBoost, LightGBM, TensorFlow (GRU and LSTM)

**Data:** Pandas, NumPy

**Visualisation and app:** Plotly, Matplotlib, Streamlit

**Deployment:** Streamlit Community Cloud

## PROJECT STRUCTURE

```
├── final_v2.ipynb              # Features, models, evaluation, waste layer, submission
├── app.py                      # Streamlit dashboard
├── train.csv                   # Labelled training data
├── test.csv                    # Test data (labels hidden)
├── submission.csv              # Predictions for the test period
├── test_waste_flags.csv        # Probability and waste flag per slot
├── waste_by_room_week.csv      # Estimated waste per room and week
├── model_metrics.csv           # Scores for every model
├── evaluation_plots.png        # Confusion matrix, ROC, PR and calibration curves
├── requirements.txt            # Dashboard dependencies
└── requirements-train.txt      # Notebook dependencies
```

## HOW TO RUN

```bash
git clone https://github.com/infinityhub25/Empty-Room-Energy-Detection.git
cd Empty-Room-Energy-Detection
python -m venv .venv
.venv\Scripts\activate

# run the dashboard
pip install -r requirements.txt
streamlit run app.py

# or run the notebook
pip install -r requirements-train.txt
```

Open `final_v2.ipynb` and run all cells. The first run trains every model and takes a while. Results are saved in `cache_v2/`, so later runs are fast. Delete that folder to retrain.

## LIMITATIONS

- The true answers for the test dates are hidden, so the dashboard shows predictions and cannot show accuracy for those days
- The data covers September to December in Singapore only; other seasons are stress-tested, not measured
- The final model was chosen using the same validation scores, so they are slightly optimistic
- Waste, cost and CO2 figures are estimates, and some occupied slots are wrongly predicted empty, so an automatic switch-off would need a delay and a manual override

## LIVE DEPLOYMENT

- **Dashboard:** [Open Live Demo](https://empty-room-energy-detection-spcjcbeiuaopx8vt7cmtue.streamlit.app/)
- **Code:** [GitHub Repository](https://github.com/infinityhub25/Empty-Room-Energy-Detection)

## DATA SOURCE

Tekler, Z. D., et al. (2022). ROBOD, room-level occupancy and building operation dataset. *Building Simulation*. https://doi.org/10.1007/s12273-022-0925-9

## TAGLINE

Knowing when a room is empty, so the power can go off too.
