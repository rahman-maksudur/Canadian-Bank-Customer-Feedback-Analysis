#!/usr/bin/env python3

#pip install pandas praw snscrape google-play-scraper requests beautifulsoup4 transformers torch tqdm

import os, certifi
os.environ['SSL_CERT_FILE'] = certifi.where()

import pandas as pd
from tqdm import tqdm
import snscrape.modules.twitter as sntwitter
import praw
from google_play_scraper import reviews, Sort
import requests
from bs4 import BeautifulSoup
from transformers import pipeline
import time



# -------------------------
# CONFIGURATION
# -------------------------
NUM_REDDIT = 500
NUM_TWITTER = 250
NUM_APPREVIEWS = 500
NUM_WEB = 500
AUTO_LABEL = True  # set to False if you only want raw text

BANK_KEYWORDS = ["RBC", "TD Bank", "Scotiabank", "BMO", "CIBC"]


# -------------------------
# REDDIT SCRAPING (PRAW)
# -------------------------
def scrape_reddit():
    print("Scraping Reddit...")
    reddit = praw.Reddit(
        client_id="fDHImp-R5ty2QOPQRyXIsg",
        client_secret="MUPf7v4xzyNghOobYn_Jg4Y25zAOcg",
        user_agent="scrap"
    )
    results = []
    for bank in BANK_KEYWORDS:
        for submission in reddit.subreddit("PersonalFinanceCanada").search(bank,
                                                                           limit=NUM_REDDIT // len(BANK_KEYWORDS)):
            results.append(submission.title + " " + submission.selftext)
    return results


# -------------------------
# TWITTER SCRAPING (snscrape)
# -------------------------
def scrape_twitter():
    print("Scraping Twitter...")
    tweets = []
    query = "(" + " OR ".join(BANK_KEYWORDS) + ") complaint since:2024-01-01 until:2025-10-23 lang:en"
    for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
        if i >= NUM_TWITTER:
            break
        tweets.append(tweet.content)
    return tweets


# -------------------------
# APP REVIEWS (Google Play)
# -------------------------
def scrape_app_reviews():
    print("Scraping Google Play app reviews...")
    app_ids = [
        "com.td",  # TD Bank app
        "com.rbc.mobile.android",  # RBC Mobile
        "com.bmo.mobile",  # BMO app
        "com.scotiabank.banking",  # Scotiabank app
        "com.cibc"  # CIBC app
    ]
    reviews_list = []
    for app in app_ids:
        result, _ = reviews(app, lang="en", count=NUM_APPREVIEWS // len(app_ids), sort=Sort.NEWEST)
        reviews_list.extend([r['content'] for r in result])
    return reviews_list


# -------------------------
# WEBPAGE SCRAPING (Trustpilot for all major banks)
# -------------------------
def scrape_webpages():
    print("Scraping Trustpilot reviews for major Canadian banks...")

    bank_urls = {
        "RBC": "https://ca.trustpilot.com/review/www.rbcroyalbank.com",
        "TD Bank": "https://ca.trustpilot.com/review/www.td.com",
        "Scotiabank": "https://ca.trustpilot.com/review/www.scotiabank.com",
        "BMO": "https://ca.trustpilot.com/review/www.bmo.com",
        "CIBC": "https://ca.trustpilot.com/review/www.cibc.com"
    }

    all_reviews = []

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for bank, url in bank_urls.items():
        try:
            print(f" ➜ {bank}")
            r = requests.get(url, headers=headers)
            soup = BeautifulSoup(r.text, "html.parser")

            # Extract Trustpilot review texts
            reviews = [rev.text.strip() for rev in soup.select("p.typography_body-l__KUYFJ")]

            # Limit the number of reviews per bank
            reviews = reviews[:NUM_WEB // len(bank_urls)]
            all_reviews.extend([f"[{bank}] {r}" for r in reviews])

            # Be polite to the server
            time.sleep(2)
        except Exception as e:
            print(f"Failed to scrape {bank}: {e}")
    return all_reviews


# -------------------------
# AUTO SENTIMENT LABELING
# -------------------------
def auto_label_sentiment(texts):
    print("Auto-labelling sentiments...")
    sentiment_model = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")
    sentiments = []
    label_map = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}

    for txt in tqdm(texts):
        try:
            result = sentiment_model(txt[:512])[0]
            label = label_map.get(result['label'], result['label'])
            sentiments.append(label)
        except Exception:
            sentiments.append("neutral")
    return sentiments


# -------------------------
# MAIN PIPELINE
# -------------------------
if __name__ == "__main__":
    scrapping_start = time.time()
    all_feedback = []

    # Reddit
    try:
        reddit_data = scrape_reddit()
        all_feedback.extend(reddit_data)
    except Exception as e:
        print("Reddit scraping failed:", e)

    # Twitter
    """try:
        twitter_data = scrape_twitter()
        all_feedback.extend(twitter_data)
    except Exception as e:
        print("Twitter scraping failed:", e)"""

    # App reviews
    try:
        app_data = scrape_app_reviews()
        all_feedback.extend(app_data)
    except Exception as e:
        print("App review scraping failed:", e)

    # Webpages
    try:
        web_data = scrape_webpages()
        all_feedback.extend(web_data)
    except Exception as e:
        print("Web scraping failed:", e)

    # Clean and save
    df = pd.DataFrame({"feedback": list(set(all_feedback))})
    df.dropna(inplace=True)
    df = df[df['feedback'].str.strip().astype(bool)]

    scrapping_end = time.time()
    print("Time needed for web scrapping: ", (scrapping_end - scrapping_start)/60, " mins")

    if AUTO_LABEL:
        label_start = time.time()
        df["sentiment"] = auto_label_sentiment(df["feedback"].tolist())
        label_end = time.time()
        print("Time needed for label auto-labelling: ", (label_end - label_start)/60, " minutes")

    df.to_csv("canadian_bank_feedback.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} feedback entries to canadian_bank_feedback.csv")
