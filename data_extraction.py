from selenium import webdriver
from selenium.webdriver.common.by import By
import time
import pandas as pd


driver = webdriver.Chrome()
driver.get("https://arcelik.sharepoint.com/teams/ArtificialIntelligence/Lists/news%20template/AllItems.aspx")

time.sleep(60)


rows = driver.find_elements(By.CSS_SELECTOR, "div[role='row']")
links = []

for row in rows[:20]: 
    cells = row.find_elements(By.CSS_SELECTOR, "div[role='gridcell']")
    texts = [c.text for c in cells if c.text.strip()]
    
    if len(texts) >= 4:
        links.append({
            "title": texts[0],
            "summary": texts[1],
            "date": texts[2],
            "link": texts[3]
        })


data = []
for item in links:
    driver.get(item["link"])
    time.sleep(3)  


    paragraphs = driver.find_elements(By.TAG_NAME, "p")
    full_content = " ".join([p.text for p in paragraphs if p.text.strip()])

    item["full_content"] = full_content
    data.append(item)


df = pd.DataFrame(data)
print(df.head())

# JSON olarak kaydet
df.to_json("sharepoint_news.json", orient="records", force_ascii=False, indent=2)

# Tarayıcıyı kapat
driver.quit()
