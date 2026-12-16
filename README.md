# Amazon Reviews: Sentiment Analysis
Conducting a sentiment analysis through creating a neural network model that can identify Amazon text reviews as either positive or negative


## Business Question
* Would a neural network model accurately classify Amazon product review statements as positive or negative based on the content of the reviews and using natural language processing methods?

## Primary Objective
The primary objective of this analysis is to create a neural network model that accurately identifies Amazon text reviews as either positive or negative sentiment. This analysis will do so by preprocessing the text data using methods such as tokenization, sequence encoding, and sequence padding.
A Long Short-Term Memory (LSTM) recurrent neural network is used for this analysis due to its ability to process sequential text data. An LSTM recurrent neural network learns patterns across word sequences, allowing for a more effective understanding of the context of words and aligns with the objective of the analysis.

## Sentiment Analysis (LSTM) Workflow
1. Exploratory data analysis: I conducted a quick inspection of the dataset to check the data structure, missing values, and duplicate rows. The dataset contained 1000 reviews with two columns (e.g., review, sentiment). The dataset contained no missing values but did contain some duplicate rows.
2. Inspection of unusual and non-text characters and punctuation symbols: I reviewed characters that were not letters, numbers, or whitespace, and then formatted them into a dataframe. Reviews that contained punctuation symbols from typical punctuation was also inspected.
3. Removing Noise & Tokenization Process: Text preprocessing was applied. Any duplicated rows were removed to minimize duplicate examples. All of the review text was then converted to lowercase text so that words can be treated as the same token. Any HTML entities were decoded and converted to normal text. Any non-ASCII characters were removed for standardization purposes. Numbers, punctuation, special characters, and extra spaces were removed to streamline the tokenization process. The preprocessed text was then tokenized into separate words. Stop words were also removed, excluding words of negative implication, such as "no", as they are essential for classifying sentiment of the review text. Lemmatization was also applied to reduce word to their base meaning while maintaining readability.
4. Data Tokenization: Data tokenization was applied to each clean review. The goal of this process was to ensure that word-level tokenization is performed to break the review text into smaller units that can later be converted into integer sequences for input to the neural network model.
5. Vectorization & Sequence Padding: Vectorization was implemented to convert the cleaned review text into integer sequences. Sequence padding was implemented to standardize the length of the vectorized reviews. This was done due to the neural networks needing input sequences of the same length.
6. Neural Network Model: The dataset was split into an 80/10/10 format (80% training set, 10% validation set, 10% test set). A stratified approach was implemented to promote balance among the sentiment classes across all of the sets. The model was then built and trained, and the summary indicates that there are 76,057 parameters. The embedding layer has an output shape of (None, 20, 50). The LSTM layer has an output shape of (None, 32), as does the dropout layer. The purpose of the neural network was to classify review text of Amazon's products as either positive or negative. Hence, the model is a binary text classification model.

## Findings and Recommendations
The model's performance was evaluated using unseen test data. The model yielded a test accuracy and test loss of 0.707 (70.7%) and 0.541 (54.1%), respectively, demonstrating its ability to distinguish between positive and negative customer reviews. The model offers a potential solution for organizations seeking to streamline customer feedback analysis. Through automating the initial classification of customers reviews, businesses can improve operational efficiency by reducing the manual effort to categorize customer feedback, enhance customer experience by prioritizing possible negative reviews for timely responses and support, and aid in product development by helping businesses identify recurring customer concerns and opportunities for improvement. 

Due to the model's performance on relatively short reviews, I recommend initially executing it as a decision-support tool in combination with human oversight. Further development can include expanding the training datasets that contain longer reviews, complex language, and mixed sentiments to increase generalizability tendencies. 

This analysis and model demonstrates compliance with AI ethical standards, including minimizing bias and promoting fairness, transparency, and accountability.

## Data Source
The original dataset was provided by Western Governors University for this analysis as part of its course material. Therefore, this repository does not contain the dataset file, but rather the .py file containing the Python code to document this analysis. 
