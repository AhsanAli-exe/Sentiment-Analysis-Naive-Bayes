import nltk
import numpy as np
from nltk.corpus import twitter_samples
from utils import process_tweet

def build_naive_bayes_model():
    pos_tweets = twitter_samples.strings('positive_tweets.json')
    neg_tweets = twitter_samples.strings('negative_tweets.json')
    test_pos = pos_tweets[4000:]
    train_pos = pos_tweets[:4000]
    test_neg = neg_tweets[4000:]
    train_neg = neg_tweets[:4000]
    print(f"Training set: {len(train_pos)} positive, {len(train_neg)} negative tweets")
    print(f"Test set: {len(test_pos)} positive, {len(test_neg)} negative tweets")
    count_dict = {}
    
    cleaned_pos = []
    for tweet in train_pos:
        cleaned_tweet = process_tweet(tweet)
        cleaned_pos.append(cleaned_tweet)
        
        for word in cleaned_tweet:
            if word not in count_dict:
                count_dict[word] = [0,0]
            count_dict[word][0] += 1
    
    cleaned_neg = []
    for tweet in train_neg:
        cleaned_tweet = process_tweet(tweet)
        cleaned_neg.append(cleaned_tweet)
        
        for word in cleaned_tweet:
            if word not in count_dict:
                count_dict[word] = [0,0]
            count_dict[word][1] += 1
    
    print(f"Vocabulary size: {len(count_dict)} unique words")
    
    total_pos = sum(count_dict[word][0] for word in count_dict)
    total_neg = sum(count_dict[word][1] for word in count_dict)
    
    print(f"Total positive words: {total_pos}")
    print(f"Total negative words: {total_neg}")
    total_tweets = len(train_pos) + len(train_neg)
    log_prior_pos = np.log(len(train_pos)/total_tweets)
    log_prior_neg = np.log(len(train_neg)/total_tweets)
    
    print(f"Log prior P(positive): {log_prior_pos:.4f}")
    print(f"Log prior P(negative): {log_prior_neg:.4f}")
    vocab_size = len(count_dict)
    
    for word in count_dict:
        pos_prob = (count_dict[word][0] + 1)/(total_pos + vocab_size)
        neg_prob = (count_dict[word][1] + 1)/(total_neg + vocab_size)
        lambda_word = np.log(pos_prob/neg_prob)
        count_dict[word] = [pos_prob,neg_prob,lambda_word]
    
    print("Applied Laplace smoothing and calculated log probabilities")
    
    return count_dict, log_prior_pos, log_prior_neg, test_pos, test_neg

def predict_sentiment(tweet, count_dict, log_prior_pos, log_prior_neg):
    cleaned_tweet = process_tweet(tweet)
    log_pos = log_prior_pos
    log_neg = log_prior_neg
    for word in cleaned_tweet:
        if word in count_dict:
            log_pos += np.log(count_dict[word][0])
            log_neg += np.log(count_dict[word][1]) 
    
    if log_pos > log_neg:
        return "Positive", log_pos - log_neg
    else:
        return "Negative", log_neg - log_pos

def predict_sentiment_simple(tweet, count_dict):
    cleaned_tweet = process_tweet(tweet)
    log_likelihood = 0
    
    for word in cleaned_tweet:
        if word in count_dict:
            log_likelihood += count_dict[word][2] 
    
    if log_likelihood > 0:
        return "Positive"
    elif log_likelihood == 0:
        return "Neutral"
    else:
        return "Negative"

def test_model(count_dict,log_prior_pos,log_prior_neg,test_pos,test_neg):
    correct = 0
    total = 0
    for tweet in test_pos:
        prediction, _ = predict_sentiment(tweet,count_dict,log_prior_pos,log_prior_neg)
        if prediction == "Positive":
            correct += 1
        total += 1
    
    for tweet in test_neg:
        prediction, _ = predict_sentiment(tweet,count_dict,log_prior_pos,log_prior_neg)
        if prediction == "Negative":
            correct += 1
        total += 1
    
    accuracy = correct/total
    print(f"\nModel Accuracy: {accuracy:.4f} ({correct}/{total})")
    return accuracy

def user_predict(count_dict,log_prior_pos,log_prior_neg):
    print("\n" + "="*50)
    print("SENTIMENT PREDICTION - Enter your text!")
    print("(Type 'quit' to exit)")
    print("="*50)
    
    while True:
        user_input = input("\nEnter a sentence: ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        
        if user_input:
            prediction1,confidence = predict_sentiment(user_input,count_dict,log_prior_pos,log_prior_neg)
            prediction2 = predict_sentiment_simple(user_input,count_dict)
            
            print(f"Text: '{user_input}'")
            print(f"Prediction (with priors): {prediction1} (confidence: {confidence:.4f})")
            print(f"Prediction (simple): {prediction2}")


print("Building Naive Bayes Model for Sentiment Analysis")
print("="*60)

count_dict,log_prior_pos,log_prior_neg,test_pos,test_neg = build_naive_bayes_model()

test_sentences = [
    "I love this amazing day!",
    "This is terrible and awful",
    "I am so excited and happy!",
    "I hate this boring movie",
    "What a wonderful surprise!"
]

print("\n" + "="*50)
print("Testing example sentences:")
for sentence in test_sentences:
    prediction1, confidence = predict_sentiment(sentence,count_dict,log_prior_pos,log_prior_neg)
    prediction2 = predict_sentiment_simple(sentence,count_dict)
    print(f"'{sentence}'")
    print(f"  -> With priors: {prediction1} (conf: {confidence:.3f})")
    print(f"  -> Simple: {prediction2}")


test_model(count_dict,log_prior_pos,log_prior_neg,test_pos,test_neg)
user_predict(count_dict,log_prior_pos,log_prior_neg)
