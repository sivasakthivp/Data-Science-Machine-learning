import requests
from bs4 import BeautifulSoup
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already downloaded
nltk.download('stopwords')

# URL of the Amazon product page
url = "https://www.amazon.in/dp/B0CWLJYYRB/ref=sspa_dk_detail_1?pd_rd_i=B0CWLJYYRB&pd_rd_w=XywS1&content-id=amzn1.sym.9f1cb690-f0b7-44de-b6ff-1bad1e37d3f0&pf_rd_p=9f1cb690-f0b7-44de-b6ff-1bad1e37d3f0&pf_rd_r=BNXAH6A08ZHPKGYCSX2Y&pd_rd_wg=lS4f2&pd_rd_r=2978125f-fc0d-4367-96f9-70f7452bec3f&sp_csd=d2lkZ2V0TmFtZT1zcF9kZXRhaWxfdGhlbWF0aWM&th=1"

# Fake browser headers to avoid being blocked
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
    'Referer': 'https://www.amazon.in/',
    'DNT': '1',
    'Connection': 'keep-alive'
}

# Request the product page
response = requests.get(url, headers=headers)

if response.status_code == 200:
    soup = BeautifulSoup(response.content, "html.parser")

    # Extract product title
    title_tag = soup.find("span", {"id": "productTitle"})
    title = title_tag.get_text(strip=True) if title_tag else "N/A"

    # Save product title to file
    with open(r"D:/pyt.txt", "w", encoding="utf-8") as file:
        file.write(title)
    print(f"Product Title Saved: {title}")
else:
    print("Failed to load product page. Status code:", response.status_code)

# ------------------ Extracting Reviews ------------------
# Request the same URL to get reviews on the same page
review_response = requests.get(url, headers=headers)

if review_response.status_code == 200:
    review_soup = BeautifulSoup(review_response.content, "html.parser")
    review_tags = review_soup.find_all("span", {"data-hook": "review-body"})
    reviews = [tag.get_text(strip=False) for tag in review_tags]

    # Save reviews to file
    with open(r"D:/day.txt", "w", encoding="utf-8") as f:
        for review in reviews:
            f.write(review + "\n\n")

    print(f"{len(reviews)} reviews saved to D:/day.txt")
else:
    print("Failed to load reviews page. Status code:", review_response.status_code)

# ------------------ Word Cloud Generation ------------------

# Join all the reviews into a single string
ip_rev_string = " ".join(reviews)

# Clean the text
ip_rev_string = re.sub("[^A-Za-z]+", " ", ip_rev_string).lower()
ip_rev_string = re.sub("[0-9]+", " ", ip_rev_string)

# Tokenize and remove stopwords
ip_reviews_words = ip_rev_string.split()
stop_words = set(stopwords.words('english'))
ip_reviews_words = [w for w in ip_reviews_words if w not in stop_words]

# Create word cloud
cleaned_text = " ".join(ip_reviews_words)
wordcloud_ip = WordCloud(background_color='white', width=1920, height=1080).generate(cleaned_text)

# Display the word cloud
plt.figure(dpi=300)
plt.imshow(wordcloud_ip, interpolation='bilinear')
#plt.axis('off')
plt.show()