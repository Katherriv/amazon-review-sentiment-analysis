#!/usr/bin/env python
# coding: utf-8

# # Natural Language Processing: Sentiment Analysis

# In[1]:


#Importing necessary libraries
import pandas as pd
import re
from collections import Counter
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# In[2]:


#Loading dataset and inspecting first few rows
df = pd.read_csv('Amazon Dataset.txt', sep = '\t', header = None, names = ['review', 'sentiment'])

df.head(10)


# In[3]:


#Inspecting last 10 rows
df.tail(10)


# In[4]:


#Inspecting structure of dataset
df.info()


# In[5]:


df.shape


# In[6]:


#Inspecting for missing values
df.isnull().sum()


# In[7]:


#Inspecting for any duplicate rows
df.duplicated().sum()


# In[8]:


df[df.duplicated(subset = ['review', 'sentiment'], keep = False)].sort_values('review')


# In[9]:


#Inspecting class balance
df['sentiment'].value_counts()


# In[10]:


#Inspecting for unusual or non-text features
all_text = " ".join(df['review'].astype(str))
char_counts = Counter(all_text)
char_df = pd.DataFrame(char_counts.items(), columns = ['character', 'count'])

#Keeping characters that are not letters, numbers or whitespace
non_text = char_df[
    ~char_df['character'].str.match(r'[A-Za-z0-9\s]', na = False)].sort_values(by = 'count', ascending = False)

non_text                        


# In[11]:


#Checking reviews containing symbols that are not common punctuation
symbols = r"[^A-Za-z0-9\s.,!?'\-]"

symbols_rev = df[df["review"].str.contains(symbols, regex = True, na = False)]

symbols_rev[["review", "sentiment"]].head(20)


# In[12]:


#Repeated punctuation
repeat_pun = df[df['review'].str.contains(r'[!?\.]{2,}', regex = True, na = False)]

repeat_pun[['review', 'sentiment']].head(15)


# In[13]:


#Uppercase words
upper_rev = df[df['review'].str.contains(r'\b[A-Z]{2,}\b', regex = True, na = False)]

upper_rev[['review', 'sentiment']].head(15)


# In[14]:


#Non-English characters
non_eng = df[df['review'].str.contains(r'[^\x00-\x7F]', regex = True, na = False)]

non_eng[['review', 'sentiment']].head()


# In[15]:


#Vocabulary size
all_tokens = []

for review in df['review']:
    tokens = re.findall(r'\b\w+\b', review.lower())
    all_tokens.extend(tokens)

# Vocabulary and word counts
word_count = Counter(all_tokens)
vocab_df = pd.DataFrame(word_count.items(), columns = ['word', 'count'])
vocab_df = vocab_df.sort_values(by = 'count', ascending = False)

vocab_df.head(20)


# In[16]:


#Rare words
vocab_df.tail(20)


# In[17]:


print('Total tokens:', len(all_tokens))
print('Vocabulary size:', len(word_count))


# ## Preprocessing Text Data

# In[18]:


import sys
get_ipython().system('{sys.executable} -m pip install nltk')


# In[19]:


import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')


# In[20]:


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import WordNetLemmatizer
import html


# In[21]:


df_clean = df.copy()


# In[22]:


#Removing duplicate rows
df_clean = df.drop_duplicates(subset = ['review', 'sentiment'])


# In[23]:


#Verifying duplicate rows have been removed
df_clean.duplicated().sum()


# In[24]:


#text preprocessing
lemmatizer = WordNetLemmatizer()
stop_word = set(ENGLISH_STOP_WORDS)

#Keeping important words with negative sentiment
stop_word = stop_word - {'no', 'not', 'nor'}

def clean_text(text):
    text = str(text) #Converting to string
    text = html.unescape(text) #Converting html symbols to normal text
    text = text.lower() #Converting all text to lowercase
    text = text.encode('ascii', 'ignore').decode('ascii') #Removing non-ASCII characters and emojis
    text = re.sub(r'\d+', ' ', text) #removing numbers
    text = re.sub(r'[^a-z\s]', ' ' , text) #Removing punctuation and special characters
    text = re.sub(r'\s+', ' ' , text).strip() #Removing extra space

    #Tokenizing by splitting text into words
    tokens = text.split()

    tokens = [word for word in tokens if word not in stop_word]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    #Joining tokens into one sentence
    return ' '.join(tokens)

#Applying cleaning
df_clean['review_clean'] = df_clean['review'].apply(clean_text)
df_clean[['review', 'review_clean', 'sentiment']].head(15)


# In[25]:


#Inspecting for any empty rows and duplicate rows
empty_rows = df_clean[df_clean['review_clean'] == ""]
print('Count of empty rows:', len(empty_rows))
print('Count of duplicate rows:', df_clean.duplicated().sum())


# ## Data Tokenization

# In[26]:


#Creating tokenized version of cleaned reviews
df_clean['tokens'] = df_clean['review_clean'].apply(lambda x: x.split())

df_clean[['review_clean', 'tokens', 'sentiment']].head(15)


# In[27]:


#Example of tokenized review
ex_idx = 0

print('Original review:', df_clean.loc[ex_idx, "review"])
print('Cleaned review:', df_clean.loc[ex_idx, "review_clean"])
print('Tokenized review:', df_clean.loc[ex_idx, "tokens"])


# ## Data Vectorization

# In[28]:


#Splitting dataset
X = df_clean['review_clean']
y = df_clean['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.20, random_state = 42, stratify = y)

print('Training size:', X_train.shape)
print('Testing size:', X_test.shape)


# In[29]:


#Fitting the tokenizer on training data
tokenizer = Tokenizer(oov_token = '<OOV>')
tokenizer.fit_on_texts(X_train)


# In[30]:


#Converting text to integer sequences
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)


# In[31]:


#Example of vectorized sequence
ex_idnx = 1
print('Cleaned review:', X_train.iloc[ex_idnx])
print('Vector sequence:', X_train_seq[ex_idnx])


# In[32]:


#Checking vocabulary size
vocab_size = len(tokenizer.word_index) + 1
print('Vocabulary size:', vocab_size)


# In[33]:


#Choosing embedding length
embed_dim = 50


# In[34]:


#Sequence length
rev_length = X_train.apply(lambda x: len(x.split()))

print(rev_length.describe())


# ## Sequence Padding

# In[35]:


#Padding
max_len = 20

X_train_pad = pad_sequences(
    X_train_seq, maxlen = max_len, padding = 'post', truncating = 'post')

X_test_pad = pad_sequences(
    X_test_seq, maxlen = max_len, padding = 'post', truncating = 'post')


# In[36]:


#Example of padded sequence
ex_idx = 1
print('Original cleaned review:', X_train.iloc[ex_idx])
print('Vectorized Sequence:', X_train_seq[ex_idx])
print('Padded Sequence:', X_train_pad[ex_idx])


# ## Splitting the Dataset

# In[37]:


#Splitting 80/10/10
X = df_clean['review_clean']
y = df_clean['sentiment']

X_train_txt, X_tem_text, y_train_txt, y_tem = train_test_split(
    X, y, test_size = 0.20, random_state = 42, stratify = y)

#Second split
X_val_txt, X_test_txt, y_val_txt, y_test_txt = train_test_split(
    X_tem_text, y_tem, test_size = 0.50, random_state = 42, stratify = y_tem)

#Split counts and ratios
split_summary = pd.DataFrame({
    'Dataset': ['Training', 'Validation', 'Test'],
    'Count': [len(X_train_txt), len(X_val_txt), len(X_test_txt)],
    'Ratio': [len(X_train_txt) / len(df_clean),
              len(X_val_txt) / len(df_clean),
              len(X_test_txt) / len(df_clean)]})

split_summary


# In[38]:


#Vectorizing and Padding all sets
tokenizer.fit_on_texts(X_train_txt)

X_train_sq = tokenizer.texts_to_sequences(X_train_txt)
X_val_sq = tokenizer.texts_to_sequences(X_val_txt)
X_test_sq = tokenizer.texts_to_sequences(X_test_txt)

#Checking vocabulary size
print('Vocabulary size:', len(tokenizer.word_index) + 1)

max_len = 20

X_train_pad = pad_sequences(
    X_train_sq, maxlen = max_len, padding = 'post', truncating = 'post')
X_val_pad = pad_sequences(
    X_val_sq, maxlen = max_len, padding = 'post', truncating = 'post')
X_test_pad = pad_sequences(
    X_test_sq, maxlen = max_len, padding = 'post', truncating = 'post')

print('Training pad shape:', X_train_pad.shape)
print('Validation pad shape:', X_val_pad.shape)
print('Testing pad shape:', X_test_pad.shape)


# In[39]:


#Helper function to create and combine datasets to save processed dataset
def create_process_df(text_data, sequences, padded_sequences, labels, split_name):
    return pd.DataFrame({
        'review_clean': text_data.reset_index(drop = True),
        'tokens': text_data.reset_index(drop = True).apply(lambda x: x.split()),
        'vectorized_sequence': sequences,
        'padded_sequence': padded_sequences.tolist(),
        'sentiment': labels.reset_index(drop = True),
        'dataset_split': split_name})

processed_data = pd.concat([
    create_process_df(X_train_txt, X_train_sq, X_train_pad, y_train_txt, 'train'),
    create_process_df(X_val_txt, X_val_sq, X_val_pad, y_val_txt, 'validation'),
    create_process_df(X_test_txt, X_test_sq, X_test_pad, X_test_txt, 'test')], ignore_index = True)

processed_data.to_pickle('processed_amazon_dataset.pkl')


# In[40]:


#Ensuring that processed dataset loads successfully
load_processed_data = pd.read_pickle('processed_amazon_dataset.pkl')

load_processed_data.head(15)


# ## Building the Neural Network Model

# In[41]:


#Building Neural Network Model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dropout, Dense

model = Sequential([
    Input(shape = (max_len,)),
    Embedding(input_dim = vocab_size, output_dim = embed_dim),
    LSTM(32),
    Dropout(0.3),
    Dense(1, activation = 'sigmoid')])

model.compile(
    loss = 'binary_crossentropy',
    optimizer = 'adam',
    metrics = ['accuracy'])

model.summary()


# ## Hyperparameter Tuning during Training

# In[42]:


from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor = 'val_loss', patience = 3, restore_best_weights = True)

history = model.fit(
    X_train_pad,
    y_train_txt,
    validation_data = (X_val_pad, y_val_txt),
    epochs = 20,
    batch_size = 32,
    callbacks = [early_stop])


# In[43]:


#Plotting Training and Validation Accuracy
import matplotlib.pyplot as plt
history_df = pd.DataFrame(history.history)

plt.figure(figsize = (8, 3))
plt.plot(history_df["accuracy"], label = "Training Accuracy")
plt.plot(history_df["val_accuracy"], label = "Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.show()


# In[44]:


#Plotting Training and Validation Loss
plt.figure(figsize = (8, 5))
plt.plot(history_df["loss"], label = "Training Loss")
plt.plot(history_df["val_loss"], label = "Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.show()


# In[45]:


#Saving the model
model.save('amazon_review_model.keras')


# In[46]:


#Loading the model
from tensorflow.keras.models import load_model
load_model = load_model('amazon_review_model.keras')

#Verifying loading model was successful
loss, accuracy = load_model.evaluate(X_test_pad, y_test_txt)

print('Accuracy of loaded model:', accuracy)
print('Loss of loaded model:', loss)


# In[47]:


#Evaluating on test set
test_loss, test_accuracy = model.evaluate(X_test_pad, y_test_txt)

print('Test loss:', test_loss)
print('Test accuracy:', test_accuracy)


# In[48]:


#Predictions
y_pred_prob = model.predict(X_test_pad)
y_pred_class = (y_pred_prob >= 0.5).astype(int)

print('Predicted probabilities:', y_pred_prob[:10].flatten())
print('Predicted classes:', y_pred_class[:10].flatten())


# In[ ]:




