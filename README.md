# Where can I go? (Streamlit)

Files: `app.py` (whole project), `data.json` (data), `requirements.txt`, `.streamlit/config.toml`, `make_data.py` (one-time data build from the team workbook).

Run locally:  `pip install -r requirements.txt` then `streamlit run app.py`
Self-test:    `python app.py --test`
Deploy:       put these files in a GitHub repo -> https://share.streamlit.io -> New app -> pick the repo, main file `app.py` -> Deploy.
New data:     `python make_data.py Pakistan_Budget_Travel_Selected_10_Datasets.xlsx data_v1.json data.json`
