# Road accident in France

Predicting the recorded injury severity of road users in French road accidents, 2019-2025.
Severe = killed or hospitalised. Four inputs: age group, road-user role, road category, road surface.

## Contents

- `France_road_accidents_combined.ipynb`: data preparation (Part 1) and modelling (Part 2) in one notebook
- `app/streamlit_road_accidents_france.py`: Streamlit app "Streamlit Road Accidents in France"
- `app/step3_outputs/`: saved results used by the app (tables, plots, trained model)
- `report/Final_Report_Road_Accidents_France.docx`: final report

## Data

The raw files are not included. Place these 15 files in the same folder as the notebook:
- `Database -https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025`
- `usagers-2019.csv` to `usagers-2025.csv`
- `lieux-2019.csv` to `lieux-2025.csv`
- `2024-data.csv` (audited only, not used in the model)

## Run the notebook

1. Install: `pip install pandas numpy matplotlib openpyxl scikit-learn==1.6.1 joblib`
2. Open the notebook in Jupyter, then choose Kernel > Restart and run all.
3. Run in order. The 2025 test cell works only after the freeze cell has run.
4. Part 1 saves a reference table (`modelling_handover.csv`). Part 2 reads the same table from memory.
5. Results are written to `step3_outputs/`.

## Run the app

    cd app
    pip install streamlit pandas scikit-learn==1.6.1 joblib
    streamlit run streamlit_road_accidents_france.py

The app shows saved results and does not retrain. It must be started from the folder that contains `step3_outputs`.

## Design

- Development 2019-2023, validation 2024 (model and cut-off choice), final evaluation 2025.
- Selected model: histogram gradient boosting, frozen cut-off about 0.10.
- 2025 results at the frozen cut-off: AP 0.316, ROC AUC 0.678, recall 0.848, precision 0.229.
- 2025 was explored descriptively beforehand, so it is held out from fitting and selection but is not an untouched test.

## Limitations

Modest discrimination, four features only, no stakeholder costs, and no causal claims.
These are recorded road users, not risk per journey. See the report and the app's Limitations page.

Environment: Python 3.13.5, scikit-learn 1.6.1, pandas 2.2.3, seed 42.
