# 🚀 Tech News Knowledge Graph Pipeline

Bu proje, teknoloji haberlerinden LLM (Large Language Model) kullanarak otomatik olarak bilgi grafı oluşturan ve Neo4j veritabanında yapısal sorgulama yapabilen bir pipeline'dır.

## 📋 Proje Özeti

Pipeline aşağıdaki adımları izler:

1. **Veri Çekme ve Kaydetme** (`data_extraction.py`)  
   - Tech news verilerini okur
   - Çıkan veriyi `data/sharepoint_news.json` dosyasına kaydeder

2. **Veri Ön İşleme** (`preprocess.py`)  
   - Metin temizleme, normalizasyon ve boş satırları kaldırma
   - Veri kalitesini artırma

3. **Ontoloji Çıkarma** (`ontology.py`)  
   - İşlenmiş veriden düğümler ve ilişkiler çıkarır
   - JSON formatında yapılandırılmış veri üretir

4. **Neo4j'e Veri Yükleme** (`neo4j_import.py`)  
   - Düğümler ve ilişkileri Neo4j veritabanına yükler
   - Gerekli indeks ve kısıtlamaları oluşturur

## 🏗️ Proje Yapısı

```
PythonApplication1/
├── data/
│ ├── dynamic_knowledge_graphs.json
│ ├── extracted_knowledge_graphs.json
│ ├── processed_tech_news_smart.json
│ └── sharepoint_news.json
├── data_extraction.py # Veri okuma ve JSON kaydetme
├── preprocess.py # Veri ön işleme
├── ontology.py # Ontoloji ve bilgi grafı çıkarma
├── neo4j_import.py # Neo4j veri yükleme
├── main.py # Pipeline'ı başlatma scripti
├── requirements.txt # Python bağımlılıkları
└── README.md # Bu dosya
```

## 🚀 Kurulum

### 1. Gereksinimler
- Python 3.8+
- Neo4j veritabanı (opsiyonel)
- Groq API anahtarı

### 2. Bağımlılıkları Yükle
```bash
pip install -r requirements.txt
```

### 3. Environment Variables Ayarla
`env_example.txt` dosyasını `.env` olarak kopyalayın ve değerleri güncelleyin:
```bash


### 4. OpenAI API Anahtarı
[OpenAI](https://groq.com/) sitesinden API anahtarı alın ve `.env` dosyasına ekleyin.

## 🔧 Kullanım
### Belirli Adımı Çalıştırma
```bash
# Sadece veri ön işleme
python preprocess.py --step 1

# Sadece LLM çıkarma
python ontolgy.py --step 2

# Sadece Neo4j yükleme
python neo4j_import.py --step 3
```


## 📊 Pipeline Adımları

### 1. Veri Ön İşleme (preprocess.py)
- HTML etiketlerini temizleme
- Boş satırları kaldırma
- Metin normalizasyonu
- Veri kalitesi kontrolü

### 2. LLM Bilgi Grafı Çıkarma (llm_extraction.py)
- Groq llama-3.3-70b-versatile kullanımı
- Her makaleden düğümler ve ilişkiler çıkarma
- JSON formatında yapısal veri oluşturma


### 3. Neo4j'e Yükleme (neo4j_import.py)
- Veritabanı temizleme
- Kısıtlamalar ve indeksler oluşturma
- Düğümleri ve ilişkileri yükleme
- Ek ilişkiler oluşturma

### 4. Doğal Dil Sorgulama (query_llm.py)
- LLM ile Cypher sorgu dönüştürme
- Neo4j'de sorgu çalıştırma
- Sonuçları formatlama ve kaydetme

## 🔍 Örnek Sorgular

Sistem şu tür doğal dil sorgularını destekler:

- "Apple şirketi hakkında hangi makaleler var?"
- "Hangi teknoloji kategorileri mevcut?"
- "AI ile ilgili makalelerde hangi şirketler geçiyor?"
- "2025 yılında yayınlanan makaleler neler?"
- "Blockchain teknolojisi ile ilgili hangi ilişkiler var?"

## 📈 Veri Modeli

### Düğümler (Nodes)
- **Node**: Teknoloji varlıkları (şirketler, teknolojiler, kişiler, yerler)
- **Article**: Haber makaleleri

### İlişkiler (Relationships)
- **RELATES_TO**: Düğümler arası ana ilişkiler
- **MENTIONED_IN**: Düğümün makalede geçtiğini belirten ilişki
- **SAME_CATEGORY**: Aynı kategorideki düğümler
- **SAME_TYPE**: Aynı türdeki düğümler

## 🛠️ Geliştirme

### Yeni Özellik Ekleme
1. İlgili script dosyasını düzenleyin
2. Test edin
3. README'yi güncelleyin

### Hata Ayıklama
- Log dosyalarını kontrol edin
- Environment variables'ları doğrulayın
- Neo4j bağlantısını test edin

## 📝 Notlar

- OpenAI API kullanımı ücretlidir
- Neo4j veritabanı kurulumu gerekebilir
- Büyük veri setleri için bellek optimizasyonu gerekebilir

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun
3. Değişikliklerinizi commit edin
4. Pull request gönderin


**🎯 Hedef**: Tech news verilerinden otomatik bilgi grafı oluşturma ve yapısal sorgulama
**🔑 Anahtar Teknoloji**: LLM + Neo4j + Python
**📊 Sonuç**: Yapılandırılmış bilgi grafı ve doğal dil sorgulama sistemi
