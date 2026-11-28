TruthLens: Hybrid Fake News Detector

A fake news detection system that looks at a news text in two independent ways:

Method 1 (ML model): TF-IDF + Logistic Regression / Naive Bayes trained on the Kaggle Fake and Real News Dataset. It judges writing style.
Method 2 (web verification): searches the web for the pasted claim, looks for fact-check articles and counts trusted news outlets that report it. It is free and needs no API key.

Results are shown side by side in a Streamlit web app.

Results (test set of 8,980 articles)
Model	Accuracy	Precision	Recall	F1
Logistic Regression	0.9813	0.9846	0.9796	0.9821
Naive Bayes	0.9372	0.9379	0.9423	0.9401

The (Reuters) - tag is removed during cleaning to avoid data leakage.

Project structure
train.py          trains and compares models, saves the best one
verify.py         web verification (fact-check sites + trusted outlets)
app.py            Streamlit web app
requirements.txt  dependencies
Setup
Install Python 3.10+.
Download the dataset from Kaggle: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset and place Fake.csv and True.csv in the project folder.
Install dependencies and train:
pip install -r requirements.txt
python train.py
Run the app:
python -m streamlit run app.py
Limitations
The model is trained on mostly US news from 2015-2018, so accuracy on other regions and recent events is lower.
Method 1 judges writing style, not facts.
Method 2 uses keyword rules and depends on web search being reachable. "Unverified" does not mean fake.
Future work
Larger, more varied dataset including Indian news
Language model to read retrieved sources instead of keyword matching
Hindi and Kannada support