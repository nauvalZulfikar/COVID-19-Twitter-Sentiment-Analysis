# COVID-19 Vaccine Tweet Sentiment (Pfizer/BioNTech)

Sentiment and engagement analysis of tweets about the Pfizer/BioNTech vaccine, plus a baseline classifier.

## Data
Pfizer vaccine tweets dataset (`vaccination_tweets.csv`, public on Kaggle), 9,128 tweets with user, engagement and hashtag fields.

## Pipeline
1. Light cleaning (links, brackets, digits). Punctuation and capitalisation kept on purpose because VADER uses them
2. VADER compound score to label each tweet Positive / Neutral / Negative
3. Lowercasing, stemming vs lemmatisation comparison (lemmatisation kept)
4. EDA
   - sentiment counts and ranking by count, favourites and retweets
   - verified vs non-verified accounts, top sources (apps), top hashtags
   - words and hashtags unique to each sentiment
   - sentiment by location and for the most-followed accounts
   - sentiment over time (positive dip around 22 to 25 Dec 2020, negative spike around 30 Dec 2020)
5. Baseline model: Keras tokenizer (500 words) + Random Forest, 80/20 split

## Results
Random Forest on 1,826 held-out tweets: accuracy 0.53, macro F1 0.43. Negative recall is only 0.08.

## Limitations
- The target labels are VADER's own output, so the classifier is learning to imitate VADER, not human judgement
- Token-index features with a Random Forest are a weak baseline; TF-IDF or a pretrained transformer would be the next step
- Class imbalance (few negative tweets) hurts the negative class

## Stack
Python, pandas, vaderSentiment, NLTK, wordcloud, seaborn, plotly, scikit-learn, Keras (tokenizer). Built as a group project in a data science bootcamp (DS10).
