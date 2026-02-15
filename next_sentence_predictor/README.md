# Next Word Predictor (LSTM)

A Streamlit app that predicts the next word (or multiple words) in a sentence using a pre‑trained LSTM language model.

## Features
- Single‑word prediction
- Multi‑word generation
- Clean UI with model stats (max sequence length, vocabulary size)
- Fast startup with cached model resources

## Tech Stack
- Python
- Streamlit
- TensorFlow/Keras
- NumPy

## Project Structure
- app.py — Streamlit UI and inference logic
- LSTM_model.h5 — Trained LSTM model
- tokenizer.pkl — Fitted tokenizer
- max_len.pkl — Max input sequence length
- data/qoute_dataset.csv — Training dataset (quotes)

## Setup
1. Create and activate a virtual environment (recommended).
2. Install dependencies:
   - `pip install streamlit tensorflow numpy`

> If you use the standalone Keras package, also install: `pip install keras`.

## Run
From the project root:
- `streamlit run app.py`

Then open the local URL shown in the terminal.

## Usage
1. Enter a phrase or sentence.
2. Choose **Single Word** or **Multiple Words** mode from the sidebar.
3. Click **Predict** to generate the next word(s).

## Model & Data Notes
- The model and tokenizer are pre‑built and loaded from local files.
- If you retrain the model, update `LSTM_model.h5`, `tokenizer.pkl`, and `max_len.pkl` together.
- The dataset is stored at `data/qoute_dataset.csv`.

## Troubleshooting
- **File not found**: Ensure `LSTM_model.h5`, `tokenizer.pkl`, and `max_len.pkl` are present in the project root.
- **Keras/TensorFlow errors**: Verify compatible versions are installed and reinstall dependencies if needed.
- **Streamlit cache issues**: Restart the app to clear cached resources.

## License
Not specified. Add a license file if you plan to publish or distribute this project.


