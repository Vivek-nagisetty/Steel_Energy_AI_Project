# Steel Energy Intelligence
Educational reference implementation for 15-minute industrial energy forecasting. Verify course authorization before using generated material in assessed work.

Dataset: https://doi.org/10.24432/C52G8C (UCI, CC BY 4.0). Original data: https://doi.org/10.17632/vts7r3mx79.1. Historical 2018 readings; no live feed.

## Run locally
```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python train.py
python eda.py
python -m unittest discover -s tests
streamlit run app.py
```
## Design
CSV → validation → lag/calendar features → chronological validation → frozen model → test → dashboard. Train Jan–Aug; select Sep–Oct; refit Jan–Oct; test Nov–Dec. One-step forecasts assume previous actual readings are available. No target-period electrical measurements are used. The dashboard is a historical demonstration. Energy reduction scenarios are hypothetical; carbon units require clarification. Do not load untrusted joblib artifacts.

See outputs/ for metrics and graphs. Video: add your own recording link. Repository: https://github.com/Vivek-nagisetty/Steel_Energy_AI_Project
