# Sentiment Analysis with Naive Bayes

A simple implementation of Naive Bayes classifier for sentiment analysis using Twitter data. This project classifies tweets (or any text) as positive or negative sentiment.

## What's This About?

Ever wondered if a tweet sounds happy or sad? This project does exactly that. I built a machine learning model that reads text and tells you whether it's positive or negative. It's trained on 8,000 real tweets from Twitter.

## How It Works

The magic happens in three main steps:

### 1. **Data Preparation**
- I grabbed 10,000 tweets from NLTK's Twitter dataset (5,000 positive, 5,000 negative)
- Split them: 8,000 for training, 2,000 for testing
- Clean the tweets by removing URLs, hashtags, mentions, and other noise

### 2. **Building the Model**
- Count how often each word appears in positive vs negative tweets
- Apply Laplace smoothing (add +1 to avoid zero probabilities)
- Calculate probabilities using the classic Naive Bayes formula
- Store everything in a dictionary for quick lookups

### 3. **Making Predictions**
- Take a new sentence, clean it up the same way
- Look up each word's positive/negative probabilities
- Add up the log probabilities (math trick to avoid tiny numbers)
- If the sum is positive → positive sentiment, if negative → negative sentiment

## Files in This Project

```
├── Naive Bayes.py          # Main implementation - run this!
├── utils.py                # Text preprocessing functions
├── sentiment_analysis_NB.ipynb  # Jupyter notebook version (experimental)
└── README.md               # You're reading it
```

## Quick Start

```bash
# Install required packages
pip install nltk numpy

# Run the model
python "Naive Bayes.py"
```

The script will:
1. Train the model on Twitter data
2. Test it and show accuracy (should be ~99.5%)
3. Let you type sentences to classify

## Example Usage

```
Enter a sentence: I love this sunny day!
Prediction: Positive

Enter a sentence: This movie is terrible
Prediction: Negative
```

## The Math Behind It

Don't worry, it's simpler than it looks:

**Naive Bayes Formula:**
```
P(positive|text) = P(positive) × P(word1|positive) × P(word2|positive) × ...
```

**With Laplace Smoothing:**
```
P(word|class) = (count(word in class) + 1) / (total words in class + vocabulary size)
```

We use log probabilities to avoid multiplication of tiny numbers:
```
log P(positive|text) = log P(positive) + Σ log P(word|positive)
```

## Model Performance

- **Accuracy:** 99.55% on test data
- **Vocabulary:** ~9,000 unique words
- **Training Data:** 8,000 tweets
- **Test Data:** 2,000 tweets

## What Makes This Implementation Special?

1. **Two prediction methods:** One with log priors, one simplified for balanced data
2. **Interactive testing:** Type your own sentences and see results instantly
3. **Proper text preprocessing:** Handles real Twitter messiness
4. **Laplace smoothing:** Handles words not seen in training
5. **Clean code:** Easy to understand and modify

## Technical Details

### Text Preprocessing (`utils.py`)
- Removes stock tickers ($AAPL), retweet markers (RT), URLs
- Strips hashtags, handles, and reduces repeated characters
- Converts to lowercase, removes stopwords and punctuation
- Applies Porter stemming for word normalization

### Model Architecture
- **Algorithm:** Multinomial Naive Bayes
- **Smoothing:** Laplace (add-1) smoothing
- **Features:** Bag of words with stemming
- **Classes:** Binary (positive/negative)

## Limitations

- Assumes word independence (that's the "naive" part)
- Doesn't understand context or sarcasm well
- Performance depends on training data quality
- Simple bag-of-words approach (no word order)

## Want to Experiment?

Try modifying:
- Change the train/test split ratio
- Experiment with different smoothing values
- Add more preprocessing steps
- Test on different types of text (not just tweets)

## Results You Can Expect

The model works surprisingly well for such a simple approach:
- Clear positive/negative texts: ~95%+ accuracy
- Neutral or mixed sentiment: May struggle
- Sarcastic text: Often misclassified
- Short texts: Generally good performance

---

Built with Python, NLTK, and NumPy. No fancy deep learning needed - sometimes the classics work best! 🚀
