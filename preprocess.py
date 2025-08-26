import json
import os
import tempfile
import pandas as pd
import re
from typing import List, Dict, Any
import nltk
from nltk.tokenize import sent_tokenize
import tiktoken
# NLTK setup
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Docling hazır olma kontrolü
try:
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
    DOCLING_READY = True
except Exception:
    DOCLING_READY = False

class SmartTextProcessor:
    """Akıllı metin işleme ve chunklama sınıfı"""
    
    def __init__(self, max_tokens_per_chunk=512, overlap_ratio=0.1):
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.max_words_per_chunk = int(max_tokens_per_chunk * 0.75)
        self.overlap_tokens = int(max_tokens_per_chunk * overlap_ratio)
        
        # Tokenizer setup
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            self.tokenizer = None
    
    def estimate_tokens(self, text: str) -> int:
        """Metindeki token sayısını tahmin eder"""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Basit tahmin: 1 token ≈ 4 karakter
            return len(text) // 4
    
    def create_chunk(self, chunk_id: int, text: str, tokens: int, sentences: List[str]) -> Dict[str, Any]:
        """Chunk objesi oluşturur"""
        return {
            'chunk_id': chunk_id,
            'text': text,
            'token_count': tokens,
            'word_count': len(text.split()),
            'sentence_count': len(sentences),
            'keywords': self.extract_keywords(text)
        }
    
    def extract_keywords(self, text: str) -> str:
        """Basit anahtar kelime çıkarma"""
        words = text.lower().split()
        # Stop words'leri filtrele
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        keywords = [word for word in words if word not in stop_words and len(word) > 3]
        return ', '.join(keywords[:5])  # İlk 5 anahtar kelime
    
    def smart_chunking(self, text: str, title: str = "") -> List[Dict[str, Any]]:
        """Akıllı chunking işlemi"""
        if not text.strip():
            return []
        
        # Toplam token sayısını hesapla
        total_tokens = self.estimate_tokens(text)
        
        # Küçük metinler için chunking yapma
        if total_tokens <= self.max_tokens_per_chunk:
            return [self.create_chunk(1, text, total_tokens, sent_tokenize(text))]
        
        # Cümlelere böl
        sentences = sent_tokenize(text)
        chunks = []
        current_text = ""
        current_tokens = 0
        sentence_buffer = []
        chunk_id = 1
        
        # İlk chunk'a başlık ekle
        if title:
            current_text = title + "\n\n"
            current_tokens = self.estimate_tokens(current_text)
        
        for sentence in sentences:
            sentence_tokens = self.estimate_tokens(sentence)
            
            # Çok uzun cümleleri parçala
            if sentence_tokens > self.max_tokens_per_chunk * 0.8:
                parts = sentence.split('. ')
                for part in parts:
                    part_tokens = self.estimate_tokens(part)
                    
                    if current_tokens + part_tokens > self.max_tokens_per_chunk:
                        # Chunk'ı kaydet
                        chunks.append(self.create_chunk(chunk_id, current_text, current_tokens, sentence_buffer))
                        chunk_id += 1
                        
                        # Yeni chunk başlat
                        current_text = part + ". "
                        current_tokens = part_tokens
                        sentence_buffer = [part]
                    else:
                        current_text += part + ". "
                        current_tokens += part_tokens
                        sentence_buffer.append(part)
            else:
                # Normal cümle işleme
                if current_tokens + sentence_tokens > self.max_tokens_per_chunk:
                    # Mevcut chunk'ı kaydet
                    chunks.append(self.create_chunk(chunk_id, current_text, current_tokens, sentence_buffer))
                    chunk_id += 1
                    
                    # Overlap ile yeni chunk başlat
                    overlap_sentences = sentence_buffer[-2:] if len(sentence_buffer) >= 2 else sentence_buffer
                    overlap_text = " ".join(overlap_sentences) + " "
                    current_text = overlap_text + sentence + " "
                    current_tokens = self.estimate_tokens(current_text)
                    sentence_buffer = overlap_sentences + [sentence]
                else:
                    current_text += sentence + " "
                    current_tokens += sentence_tokens
                    sentence_buffer.append(sentence)
        
        # Son chunk
        if current_text.strip():
            chunks.append(self.create_chunk(chunk_id, current_text, current_tokens, sentence_buffer))
        
        return chunks


def docling_hybrid_chunking(text: str, title: str = "") -> List[Dict[str, Any]]:
    if not DOCLING_READY or not text.strip():
        return []

    # Geçici dosyaya yaz
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.md', mode='w', encoding='utf-8') as tmp:
            tmp_path = tmp.name
            if title:
                tmp.write(f"# {title}\n\n")
            tmp.write(text)

        # Docling dönüşümü ve chunking
        doc = DocumentConverter().convert(source=tmp_path).document
        chunker = HybridChunker()
        chunk_iter = chunker.chunk(dl_doc=doc)

        chunks: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunk_iter, start=1):
            enriched = chunker.contextualize(chunk=chunk) or (chunk.text or "")
            tokens = SmartTextProcessor().estimate_tokens(enriched)
            chunks.append({
                'chunk_id': idx,
                'text': enriched,
                'token_count': tokens,
                'word_count': len(enriched.split()),
                'sentence_count': len(enriched.split('.')),
                'keywords': ''
            })
        return chunks
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

def clean_text(text: str) -> str:
    if not text:
        return ""
    
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)]', '', text) # Özel karakterleri temizle
    
    return text.strip()

def preprocess_tech_news(input_file: str = "sharepoint_news.json", 
                        output_file: str = "processed_tech_news.json",
                        chunk_output_file: str = "processed_tech_news_chunks.csv",
                        chunk_mode: str = "docling") -> Dict[str, Any]:

    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Hata: {input_file} dosyası bulunamadı!")
        return {}
    
    # Girdi şemasını normalize et (SharePoint listesi veya eski format)
    if isinstance(data, dict) and 'articles' in data:
        source_articles = data['articles']
    elif isinstance(data, list):
        # SharePoint'ten gelen kayıt listesi
        source_articles = []
        for idx, item in enumerate(data, start=1):
            title = item.get('title', '')
            content = item.get('full_content') or item.get('summary') or ''
            source_articles.append({
                'id': item.get('id', idx),
                'title': title,
                'category': item.get('category', ''),
                'author': item.get('author', ''),
                'date': item.get('date', ''),
                'content': content,
            })
    else:
        print("❌ Hata: Desteklenmeyen girdi formatı. Beklenen: {'articles': [...]} veya liste")
        return {}

    print(f"📊 Toplam {len(source_articles)} makale bulundu")
    
    # Chunking modu: docling (varsayılan) veya smart
    use_docling = (chunk_mode.lower() == 'docling') and DOCLING_READY
    if use_docling:
        print("✂️  Chunking modu: Docling HybridChunker")
    else:
        print("✂️  Chunking modu: Smart (token/cümle odaklı)")
        if chunk_mode.lower() == 'docling' and not DOCLING_READY:
            print("⚠️  Docling yüklü değil, Smart chunking'e düşülüyor. 'pip install docling transformers' ile kurabilirsiniz.")
    processor = SmartTextProcessor()
    
    # Verileri temizle ve chunkla
    cleaned_articles = []
    all_chunks = []
    
    for article in source_articles:
        cleaned_article = {
            'id': article.get('id', ''),
            'title': clean_text(article.get('title', '')),
            'category': clean_text(article.get('category', '')),
            'author': clean_text(article.get('author', '')),
            'date': clean_text(article.get('date', '')),
            'content': clean_text(article.get('content', ''))
        }
        
        # Boş içerik kontrolü
        if cleaned_article['title'] and cleaned_article['content']:
            # Chunklama işlemi (Docling varsa onu kullan)
            if use_docling:
                chunks = docling_hybrid_chunking(cleaned_article['content'], cleaned_article['title'])
            else:
                chunks = processor.smart_chunking(cleaned_article['content'], cleaned_article['title'])
            
            # Chunk bilgilerini makaleye ekle
            cleaned_article['chunks'] = chunks
            cleaned_article['chunk_count'] = len(chunks)
            
            # Tüm chunkları topla
            for chunk in chunks:
                chunk_data = {
                    'article_id': cleaned_article['id'],
                    'title': cleaned_article['title'],
                    'category': cleaned_article['category'],
                    'chunk_id': chunk['chunk_id'],
                    'chunk_text': chunk['text'],
                    'token_count': chunk['token_count'],
                    'word_count': chunk['word_count'],
                    'sentence_count': chunk['sentence_count'],
                    'keywords': chunk['keywords'],
                    'total_chunks_in_article': len(chunks)
                }
                all_chunks.append(chunk_data)
            
            cleaned_articles.append(cleaned_article)
        else:
            print(f"⚠️  Makale {article['id']} boş içerik nedeniyle atlandı")
    
    # Temizlenmiş veriyi hazırla
    processed_data = {
        'total_articles': len(cleaned_articles),
        'categories': list(set([art['category'] for art in cleaned_articles])),
        'articles': cleaned_articles
    }
    
    # Sonucu kaydet
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)
    
    # Chunkları CSV olarak kaydet
    if all_chunks:
        chunks_df = pd.DataFrame(all_chunks)
        chunks_df.to_csv(chunk_output_file, index=False, encoding='utf-8')
        print(f"📄 Chunklar kaydedildi: {chunk_output_file}")
    
    return processed_data

def create_summary_dataframe(processed_data: Dict[str, Any]) -> pd.DataFrame:
    
    articles = processed_data['articles']
    
    # Her makale için özet bilgiler
    summary_data = []
    for article in articles:
        summary_data.append({
            'ID': article['id'],
            'Başlık': article['title'][:100] + '...' if len(article['title']) > 100 else article['title'],
            'Kategori': article['category'],
            'Yazar': article['author'],
            'Tarih': article['date'],
            'İçerik Uzunluğu': len(article['content']),
            'Kelime Sayısı': len(article['content'].split())
        })
    
    df = pd.DataFrame(summary_data)
    return df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Tech news preprocessing with optional chunkers')
    parser.add_argument('--input', default='sharepoint_news.json')
    parser.add_argument('--output', default='processed_tech_news.json')
    parser.add_argument('--chunks-csv', default='processed_tech_news_chunks.csv')
    parser.add_argument('--chunk-mode', choices=['smart', 'docling'], default='docling')
    args = parser.parse_args()

    processed_data = preprocess_tech_news(
        input_file=args.input,
        output_file=args.output,
        chunk_output_file=args.chunks_csv,
        chunk_mode=args.chunk_mode
    )
    
    if processed_data:
        summary_df = create_summary_dataframe(processed_data)
        print("\n📋 Veri Özeti:")
        print(summary_df.to_string(index=False))
        summary_df.to_csv("processed_tech_news_summary.csv", index=False, encoding='utf-8')
        print(f"\n📊 Özet CSV kaydedildi: processed_tech_news_summary.csv")
