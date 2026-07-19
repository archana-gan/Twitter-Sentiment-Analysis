from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer

import re
import string
import numpy as np


def build_freqs(tweets, ys):
    """Build frequencies.
    Input:
        tweets: a list of tweets
        ys: an m x 1 array with the sentiment label of each tweet
            (either 0 or 1)
    Output:
        freqs: a dictionary mapping each (word, sentiment) pair to its
        frequency
    """
    # Convert np array to list since zip needs an iterable.
    # The squeeze is necessary or the list ends up with one element.
    # Also note that this is just a NOP if ys is already a list.
    yslist = np.squeeze(ys).tolist()

    #Flatten can also be used to convert the array into single dimension but squeeze is just used to  remove redundant single dimension


    # Start with an empty dictionary and populate it by looping over all tweets
    # and over all processed words in each tweet.


    #ZIP: 
    '''tweets = [
    "I love Python",
    "I hate bugs",
    "Python is awesome"
    ]

    yslist = [1, 0, 1]

    zip() pairs corresponding elements:

    list(zip(yslist, tweets))

    becomes

    [
        (1, "I love Python"),
        (0, "I hate bugs"),
        (1, "Python is awesome")
    ]'''

    freqs = {}
    for y, tweet in zip(yslist, tweets):
        for word in process_tweet(tweet):
            pair = (word, y)
            if pair in freqs:
                freqs[pair] += 1
            else:
                freqs[pair] = 1    
    return freqs

def process_tweet(tweet):
    stemmer=PorterStemmer()
    stopwords_english=stopwords.words('english')

    tweet=re.sub(r'^RT[\s]+','',tweet)
    tweet=re.sub(r'https?://[\s\r\n]+','',tweet)
    tweet=re.sub(r'#','',tweet)

    tokenizer=TweetTokenizer(preserve_case=False,reduce_len=True,strip_handles=True)
    tweet_token=tokenizer.tokenize(tweet)

    #remove stop words
    tweet_clean=[]
    for word in tweet_token:
        if word not in stopwords_english and word not in string.punctuation:
            stem_word=stemmer.stem(word)
            tweet_clean.append(stem_word)
            
    return tweet_clean
