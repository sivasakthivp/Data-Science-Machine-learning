import requests
from bs4 import BeautifulSoup as bs
import time
import random
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already downloaded
nltk.download('stopwords')
url = "https://www.amazon.in/dp/B0CWLJYYRB/ref=sspa_dk_detail_1?pd_rd_i=B0CWLJYYRB&pd_rd_w=XywS1&content-id=amzn1.sym.9f1cb690-f0b7-44de-b6ff-1bad1e37d3f0&pf_rd_p=9f1cb690-f0b7-44de-b6ff-1bad1e37d3f0&pf_rd_r=BNXAH6A08ZHPKGYCSX2Y&pd_rd_wg=lS4f2&pd_rd_r=2978125f-fc0d-4367-96f9-70f7452bec3f&sp_csd=d2lkZ2V0TmFtZT1zcF9kZXRhaWxfdGhlbWF0aWM&th=1"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
    'Referer': 'https://www.amazon.in/',
    'DNT': '1',
    'Connection': 'keep-alive'
}

review_response = requests.get(url, headers=headers)

if review_response:
    # Parse the page content with BeautifulSoup
    soup = bs(review_response.content, 'html.parser')
    
    # Find all elements with the class 'a-profile-name'
    names = soup.find_all('span', class_='a-profile-name')
    
    # Extract the text from the found elements
    cust_name = [name.get_text() for name in names]
    
    # Print the customer names
    print(cust_name)
else:
    print("Failed to retrieve the page after multiple attempts.")


import pandas as pd
df = pd.DataFrame()
df['Customer_Name']=cust_name
df
cust_name.pop(4)
cust_name

title = soup.find_all('a',class_='review-title')
review_title = []
for i in range(0,len(title)):
    review_title.append(title[i].get_text())
review_title




review_title = [titles.strip('\n') for titles in review_title]
review_title



rating = soup.find_all('span',class_='a-icon-alt')
rate = []
for i in range(0,len(rating)):
    rate.append(rating[i].get_text())
rate

rate.pop(0)

rate

review = soup.find_all("span",{"data-hook":"review-body"})
review_content = []
for i in range(0,len(review)):
    review_content.append(review[i].get_text())
review_content



review_content = [reviews.strip('\n') for reviews in review_content]
review_content



review_content[:] = [reviews.lstrip('\n') for reviews in review_content]
review_content
review_content[:] = [reviews.rstrip('\n') for reviews in review_content]
review_content
