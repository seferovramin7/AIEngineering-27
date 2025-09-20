
# Homework: Fine-Tuning a Model for Sentiment Analysis

## Objective

To gain hands-on experience in fine-tuning a pre-trained transformer model for a specific downstream task: sentiment analysis.

## Task Description

Your goal is to write a Python script that fine-tunes a pre-trained model to classify text as having positive or negative sentiment.

### Step 1: Choose a Dataset

Find a small, publicly available dataset for sentiment analysis. A great option is the `imdb` dataset, which is readily available through the Hugging Face `datasets` library.

-   You do not need the full dataset. For the purpose of this exercise, using a smaller subset (e.g., 1000 training samples, 200 validation samples, and 200 test samples) is sufficient to learn the process without requiring extensive training time.

### Step 2: Choose a Pre-trained Model

Select a pre-trained model that is well-suited for text classification. A good and efficient choice is `distilbert-base-uncased`.

### Step 3: Write the Fine-Tuning Script

Your Python script should perform the following actions:

1.  **Load Dependencies:** Import necessary libraries (`transformers`, `datasets`, `torch`, etc.).
2.  **Load Dataset:** Load the chosen sentiment analysis dataset. Select a subset of the data for training, validation, and testing.
3.  **Load Model and Tokenizer:** Load the `distilbert-base-uncased` model and its corresponding tokenizer.
4.  **Preprocess and Tokenize Data:** Write a function to tokenize the text data from the dataset, preparing it for the model.
5.  **Define Training Arguments:** Set up the `TrainingArguments` for the Hugging Face `Trainer`. This includes parameters like the output directory, number of epochs, batch size, and evaluation strategy.
6.  **Instantiate the Trainer:** Create an instance of the `Trainer`, providing it with your model, training arguments, training dataset, and validation dataset.
7.  **Fine-Tune the Model:** Call the `train()` method on your `Trainer` instance to start the fine-tuning process.
8.  **Evaluate the Model:** After training is complete, call the `evaluate()` method to measure the performance of your fine-tuned model on the test set.

### Step 4: Submission

1.  **Python Script:** Submit your final, commented Python script (e.g., `fine_tune_sentiment.py`).
2.  **Report:** Create a short `REPORT.md` file that includes:
    -   The name of the dataset and model you used.
    -   The final evaluation results (e.g., accuracy, loss) on the test set.
    -   A brief discussion of any challenges you faced and what you learned during the process.

## Hint

The Hugging Face `Trainer` API is designed to make this process straightforward. It abstracts away the manual training loop, allowing you to focus on the data and model configuration. Refer to the official Hugging Face documentation for guidance on using the `Trainer`.
