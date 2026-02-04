# Dataset Notes

This folder contains the training data used to build the tokenizer and LSTM language model.

## Files
- qoute_dataset.csv — Source text used for training.

## Expected Format
A CSV file containing text samples (quotes). Keep the format consistent with the data used to train the current model and tokenizer.

## Tips
- Use UTF‑8 encoding.
- If you change the dataset, retrain the model and regenerate `tokenizer.pkl` and `max_len.pkl`.
