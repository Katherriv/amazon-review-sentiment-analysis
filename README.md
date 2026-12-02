# amazon-review-sentiment-analysis
Conducting sentiment analysis through creating a neural network model that can identify Amazon text reviews as either positive or negative


# Business Question
* Would a neural network model accurately classify Amazon product review statements as positive or negative based on the content of the reviews and using natural language processing methods?

# Primary Objective
The primary objective of this analysis is to create a neural network model that accurately identifies Amazon text reviews as either positive or negative sentiment. This analysis will do so by preprocessing the text data using methods such as tokenization, sequence encoding, and sequence padding.
A Long Short-Term Memory (LSTM) recurrent neural network is used for this analysis due to its ability to process sequential text data. An LSTM recurrent neural network learns patterns across word sequences, allowing for a more effective understanding of the context of words and aligns with the objective of the analysis.

# Sentiment Analysis (LSTM) Workflow
1. Exploratory data analysis: I conducted a quick inspection of the dataset to check the data structure, missing values, and duplicate rows. The dataset contained 1000 reviews with two columns (e.g., review, sentiment). The dataset contained no missing values but did contain some duplicate rows.
2. Inspection of unusual and non-text characters and punctuation symbols: I reviewed characters that were not letters, numbers, or whitespace, and then formatted them into a dataframe. Reviews that contained punctuation symbols from typical punctuation was also inspected.
