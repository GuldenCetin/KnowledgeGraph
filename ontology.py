
"""
DİNAMİK ONTOLOJİ VE ENTİTY ÇIKARICI - İYİLEŞTİRİLMİŞ VERSİYON
Bu modül herhangi bir veri yapısından otomatik olarak:
1. Veri yapısını analiz eder
2. Ontoloji şeması çıkarır  
3. Entity'leri ve ilişkileri tespit eder
4. Knowledge graph oluşturur
"""

import json
import time
import requests
import os
import hashlib
import re
from typing import Dict, Any, List, Optional, Set, Tuple
from dotenv import load_dotenv
from dataclasses import dataclass
from collections import Counter, defaultdict

load_dotenv()

@dataclass
class EntitySchema:
    """Çıkarılan entity şeması"""
    name: str
    attributes: List[str]
    frequency: int
    examples: List[Dict[str, Any]]
    description: str = ""
    confidence: float = 0.5

@dataclass
class RelationSchema:
    """Çıkarılan ilişki şeması"""
    source_type: str
    target_type: str
    relation_type: str
    frequency: int
    examples: List[str]
    description: str = ""
    confidence: float = 0.5

@dataclass
class DynamicOntology:
    """Dinamik olarak öğrenilen ontoloji"""
    entities: Dict[str, EntitySchema]
    relations: Dict[str, RelationSchema]
    data_structure: Dict[str, str]
    domain_context: str
    confidence_score: float = 0.5

class DynamicOntologyExtractor:
    """Dinamik ontoloji çıkarım sistemi """
    
    def __init__(self):
        self.api_key = os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("❌ GROQ_API_KEY gerekli!")
        
        self.model = "llama-3.3-70b-versatile"
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.learned_ontology = None
        self.processing_history = []
        
        # ID takip sistemi
        self.node_id_mapping = {}  # label -> consistent_id
        self.used_ids = set()
    
    def generate_consistent_node_id(self, label: str, node_type: str = "") -> str:
        """Tutarlı ve benzersiz node ID oluştur"""
        # Label'ı normalize et
        clean_label = re.sub(r'[^\w\s-]', '', label.lower().strip())
        clean_label = re.sub(r'\s+', '_', clean_label)
        
        # Eğer daha önce bu label için ID oluşturulmuşsa, aynısını kullan
        if clean_label in self.node_id_mapping:
            return self.node_id_mapping[clean_label]
        
        # Yeni ID oluştur
        base_id = f"{clean_label}_{node_type.lower()}" if node_type else clean_label
        base_id = base_id[:30]  # Max 30 karakter
        
        # Benzersizlik kontrolü
        final_id = base_id
        counter = 1
        while final_id in self.used_ids:
            final_id = f"{base_id}_{counter}"
            counter += 1
        
        # Kaydet
        self.node_id_mapping[clean_label] = final_id
        self.used_ids.add(final_id)
        
        return final_id
    
    def analyze_data_structure(self, sample_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        ADIM 1: Veri yapısını otomatik analiz eder - GELİŞTİRİLMİŞ
        """
        print("🔍 Veri yapısı analiz ediliyor...")
        
        if not sample_data:
            return {}
        
        # Daha kapsamlı alan analizi
        all_fields = {}
        content_samples = {}
        field_stats = {}
        
        for item in sample_data:
            for key, value in item.items():
                if key not in all_fields:
                    all_fields[key] = []
                    content_samples[key] = []
                    field_stats[key] = {'null_count': 0, 'unique_values': set()}
                
                # Tip çeşitliliğini takip et
                value_type = type(value).__name__
                if value_type not in all_fields[key]:
                    all_fields[key].append(value_type)
                
                # İçerik analizi
                if value is not None:
                    if len(content_samples[key]) < 5:  # Daha fazla örnek
                        content_samples[key].append(str(value)[:300])
                    field_stats[key]['unique_values'].add(str(value)[:100])
                else:
                    field_stats[key]['null_count'] += 1
        
        # Alan türlerini temizle
        clean_fields = {}
        for key, types in all_fields.items():
            clean_fields[key] = types[0] if len(types) == 1 else 'mixed'
        
        # AI ile gelişmiş domain analizi
        domain_context = self._analyze_domain_context_enhanced(sample_data[:5], clean_fields, content_samples)
        
        structure_info = {
            'fields': clean_fields,
            'samples': content_samples,
            'field_stats': {k: {'null_count': v['null_count'], 'unique_count': len(v['unique_values'])} 
                           for k, v in field_stats.items()},
            'domain_context': domain_context,
            'data_count': len(sample_data)
        }
        
        print(f"✅ Veri yapısı analizi tamamlandı:")
        print(f"   📊 {len(clean_fields)} alan tespit edildi")
        print(f"   🎯 Domain: {domain_context}")
        print(f"   📝 Alanlar: {', '.join(clean_fields.keys())}")
        
        return structure_info
    
    def _analyze_domain_context_enhanced(self, sample_data: List[Dict[str, Any]], 
                                       fields: Dict[str, str], 
                                       content_samples: Dict[str, List[str]]) -> str:
        """Gelişmiş domain analizi"""
        
        # Daha detaylı veri özetimi
        field_summaries = []
        for field, samples in content_samples.items():
            field_type = fields.get(field, 'unknown')
            sample_preview = samples[:3] if samples else []
            field_summaries.append(f"- {field} ({field_type}): {sample_preview}")
        
        field_summary_text = "\n".join(field_summaries[:10])  # İlk 10 alan
        
        prompt = f"""
Analyze this data structure and determine the most likely domain/industry:

FIELD ANALYSIS:
{field_summary_text}

SAMPLE DATA:
{json.dumps(sample_data[:3], ensure_ascii=False, indent=1)}

Based on field names, data types, and content patterns, what domain is this?

Common domains: technology, finance, healthcare, ecommerce, news, social_media, 
real_estate, education, entertainment, sports, travel, automotive, food, 
startup, cryptocurrency, ai, marketing, hr, logistics

Respond with just the domain name (single word, lowercase, English):
"""
        
        try:
            response = self._call_groq_api(prompt, max_tokens=30)
            if response:
                domain = response.strip().lower()
                domain = re.sub(r'[^a-z_]', '', domain)
                return domain if domain and len(domain) > 2 else "general"
            return "general"
        except Exception as e:
            print(f"⚠️ Domain analizi hatası: {e}")
            return "general"
    
    def extract_dynamic_ontology(self, sample_data: List[Dict[str, Any]], 
                                structure_info: Dict[str, Any]) -> DynamicOntology:
        """
        ADIM 2: Geliştirilmiş dinamik ontoloji çıkarımı
        """
        print("🧠 Dinamik ontoloji çıkarılıyor...")
        
        # Daha fazla veri ile ontoloji öğren
        ontology_schema = self._learn_ontology_schema_enhanced(sample_data[:15], structure_info)
        
        # Ontoloji validasyonu
        validated_schema = self._validate_ontology_schema(ontology_schema, sample_data[:10])
        
        # Entity şemalarını oluştur
        entities = {}
        for entity_info in validated_schema.get('entities', []):
            entities[entity_info['type']] = EntitySchema(
                name=entity_info['type'],
                attributes=entity_info.get('attributes', []),
                frequency=0,
                examples=[],
                description=entity_info.get('description', ''),
                confidence=entity_info.get('confidence', 0.5)
            )
        
        # İlişki şemalarını oluştur  
        relations = {}
        for rel_info in validated_schema.get('relations', []):
            rel_key = f"{rel_info['source']}-{rel_info['relation']}-{rel_info['target']}"
            relations[rel_key] = RelationSchema(
                source_type=rel_info['source'],
                target_type=rel_info['target'],
                relation_type=rel_info['relation'],
                frequency=0,
                examples=[],
                description=rel_info.get('description', ''),
                confidence=rel_info.get('confidence', 0.5)
            )
        
        ontology = DynamicOntology(
            entities=entities,
            relations=relations,
            data_structure=structure_info['fields'],
            domain_context=structure_info['domain_context'],
            confidence_score=validated_schema.get('confidence', 0.5)
        )
        
        self.learned_ontology = ontology
        
        print(f"✅ Ontoloji çıkarımı tamamlandı:")
        print(f"   🏷️  {len(entities)} entity türü: {', '.join(entities.keys())}")
        print(f"   🔗 {len(relations)} ilişki türü")
        print(f"   🎯 Güven skoru: {validated_schema.get('confidence', 0.5):.2f}")
        
        return ontology
    
    def _learn_ontology_schema_enhanced(self, sample_data: List[Dict[str, Any]], 
                                      structure_info: Dict[str, Any]) -> Dict[str, Any]:
        """Geliştirilmiş ontoloji şema öğrenme"""
        
        domain = structure_info['domain_context']
        fields = list(structure_info['fields'].keys())
        field_samples = structure_info['samples']
        
        # Daha detaylı field analizi
        field_analysis = []
        for field, samples in field_samples.items():
            field_type = structure_info['fields'].get(field, 'unknown')
            stats = structure_info.get('field_stats', {}).get(field, {})
            unique_count = stats.get('unique_count', 0)
            
            field_analysis.append({
                'name': field,
                'type': field_type,
                'samples': samples[:3],
                'unique_count': unique_count
            })
        
        # Çok adımlı prompt yaklaşımı
        entity_prompt = f"""
You are an expert knowledge engineer. Analyze this {domain} domain data to identify ENTITY TYPES.

FIELD ANALYSIS:
{json.dumps(field_analysis, ensure_ascii=False, indent=2)}

SAMPLE DATA:
{json.dumps(sample_data[:8], ensure_ascii=False, indent=1)}

Instructions:
1. Look for recurring patterns that represent distinct entity types
2. Consider field names, content patterns, and domain context
3. Each entity should have clear attributes from the available fields
4. Focus on the most important entities for this domain

Return ONLY valid JSON:
{{
    "entities": [
        {{
            "type": "EntityName",
            "attributes": ["field1", "field2"],
            "description": "Clear description",
            "confidence": 0.8,
            "key_indicators": ["field patterns that suggest this entity"]
        }}
    ]
}}
"""
        
        try:
            # İlk entity'leri çıkar
            entity_response = self._call_groq_api(entity_prompt, max_tokens=1000)
            entities_data = json.loads(entity_response) if entity_response else {"entities": []}
            
            # İkinci adım: relations
            if entities_data.get('entities'):
                entity_types = [e['type'] for e in entities_data['entities']]
                
                relation_prompt = f"""
Given these entity types from {domain} domain: {', '.join(entity_types)}

And this sample data:
{json.dumps(sample_data[:5], ensure_ascii=False, indent=1)}

Identify meaningful RELATIONSHIPS between these entities based on the data structure and content.

Return ONLY valid JSON:
{{
    "relations": [
        {{
            "source": "SourceEntity",
            "target": "TargetEntity", 
            "relation": "RELATION_TYPE",
            "description": "Clear relationship description",
            "confidence": 0.7,
            "evidence": ["data patterns supporting this relation"]
        }}
    ]
}}
"""
                
                relation_response = self._call_groq_api(relation_prompt, max_tokens=800)
                relations_data = json.loads(relation_response) if relation_response else {"relations": []}
                
                # Combine results
                final_schema = {
                    "entities": entities_data.get("entities", []),
                    "relations": relations_data.get("relations", [])
                }
                
                return final_schema
            
            return {"entities": [], "relations": [], "confidence": 0.0}
            
        except Exception as e:
            print(f"⚠️ Ontoloji şeması çıkarımında hata: {e}")
            return {"entities": [], "relations": [], "confidence": 0.0}
    
    def _validate_ontology_schema(self, schema: Dict[str, Any], 
                                sample_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Çıkarılan ontoloji şemasını validate eder"""
        
        validated_entities = []
        available_fields = set()
        
        # Mevcut alanları topla
        for item in sample_data:
            available_fields.update(item.keys())
        
        # Entity validasyonu
        for entity in schema.get('entities', []):
            entity_attrs = entity.get('attributes', [])
            # Sadece mevcut alanlarda bulunan attribute'ları tut
            valid_attrs = [attr for attr in entity_attrs if attr in available_fields]
            
            if valid_attrs:  # En az bir valid attribute varsa entity'yi tut
                entity['attributes'] = valid_attrs
                validated_entities.append(entity)
        
        # Relation validasyonu
        validated_relations = []
        entity_types = [e['type'] for e in validated_entities]
        
        for relation in schema.get('relations', []):
            source = relation.get('source')
            target = relation.get('target')
            
            # Sadece valid entity'ler arasındaki ilişkileri tut
            if source in entity_types and target in entity_types:
                validated_relations.append(relation)
        
        validated_schema = {
            'entities': validated_entities,
            'relations': validated_relations,
            'confidence': schema.get('confidence', 0.5) * (len(validated_entities) / max(len(schema.get('entities', [1])), 1))
        }
        
        return validated_schema
    
    
    def extract_knowledge_graph_with_ontology(self, data_item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        ADIM 3: Öğrenilen ontoloji ile knowledge graph çıkarır
        Her yeni veri için ontoloji kullanarak entity ve ilişkileri tespit eder
        """
        
        if not self.learned_ontology:
            print("❌ Önce ontoloji öğrenilmeli!")
            return None
        
        # Ontoloji şemasını kullanarak AI'dan knowledge graph iste
        kg = self._extract_with_learned_ontology(data_item, self.learned_ontology)
        
        if kg:
            # Node ID'leri standardize et
            kg = self._standardize_node_ids(kg)
            
            # Ontoloji şemasını güncelle (öğrenmeye devam et)
            self._update_ontology_with_feedback(kg)
        
        return kg
    
    def _standardize_node_ids(self, kg_data: Dict[str, Any]) -> Dict[str, Any]:
        """Node ID'lerini standardize et ve tutarlılık sağla"""
        
        # Eski ID -> Yeni ID mapping
        id_mapping = {}
        
        # Node'ları işle
        standardized_nodes = []
        for node in kg_data.get('nodes', []):
            old_id = node.get('id', '')
            label = node.get('label', node.get('name', 'unknown'))
            node_type = node.get('type', 'Unknown')
            
            # Yeni tutarlı ID oluştur
            new_id = self.generate_consistent_node_id(label, node_type)
            id_mapping[old_id] = new_id
            
            # Node'u güncelle
            node['id'] = new_id
            node['name'] = label  # Name alanını garanti et
            
            # Type alanını kontrol et
            if not node_type or node_type == 'Unknown':
                node['type'] = 'Entity'  # Default type
            else:
                node['type'] = node_type
            
            standardized_nodes.append(node)
        
        # İlişkileri güncelle
        standardized_relationships = []
        for rel in kg_data.get('relationships', []):
            old_source = rel.get('source', '')
            old_target = rel.get('target', '')
            
            # Yeni ID'leri kullan
            new_source = id_mapping.get(old_source, old_source)
            new_target = id_mapping.get(old_target, old_target)
            
            # İlişkiyi güncelle
            rel['source'] = new_source
            rel['target'] = new_target
            
            # Relation type'ı kontrol et
            rel_type = rel.get('type', 'RELATED_TO')
            rel['type'] = rel_type.upper().replace(' ', '_').replace('-', '_')
            
            standardized_relationships.append(rel)
        
        # Güncellenmiş KG'yi döndür
        kg_data['nodes'] = standardized_nodes
        kg_data['relationships'] = standardized_relationships
        
        return kg_data
    
    def _extract_with_learned_ontology(self, data_item: Dict[str, Any], 
                                     ontology: DynamicOntology) -> Optional[Dict[str, Any]]:
        """Öğrenilen ontoloji ile entity extraction"""
        
        # Entity türlerini ve ilişki türlerini hazırla
        entity_types = list(ontology.entities.keys())
        relation_types = [rel.relation_type for rel in ontology.relations.values()]
        
        # Veri alanlarını analiz et
        content_fields = []
        for key, value in data_item.items():
            if isinstance(value, str) and len(value) > 50:  # Uzun metin alanları
                content_fields.append(f"{key}: {value[:300]}...")
            else:
                content_fields.append(f"{key}: {value}")
        
        data_text = "\n".join(content_fields)
        
        prompt = f"""
Analyze the following data and extract a knowledge graph using the learned ontology schema.
Respond in English only.

DATA:
{data_text}

SCHEMA TO USE:
- Entity types: {', '.join(entity_types)}
- Relation types: {', '.join(relation_types)}
- Domain: {ontology.domain_context}

Respond ONLY in the following JSON format:
{{
    "nodes": [
        {{
            "id": "unique_id",
            "label": "Entity Name",
            "type": "EntityTypeFromSchema",
            "properties": {{
                "name": "Entity Name",
                "category": "subcategory",
                "description": "Brief description in English"
            }}
        }}
    ],
    "relationships": [
        {{
            "source": "source_node_id",
            "target": "target_node_id", 
            "type": "RELATION_TYPE_FROM_SCHEMA",
            "properties": {{
                "description": "Relation description in English",
                "strength": "strong"
            }}
        }}
    ]
}}

STRICT RULES:
- Use ONLY entity types from schema: {', '.join(entity_types)}
- Use ONLY relation types from schema: {', '.join(relation_types)}
- Create unique ID for each node
- All text in English
- Relation types in UPPER_CASE
- Each node must have name, type, and description
- Build meaningful and accurate relationships
"""
        
        try:
            response = self._call_groq_api(prompt, max_tokens=2000)
            if response:
                kg_data = json.loads(response)
                
                # Metadata ekle
                kg_data['extraction_timestamp'] = time.time()
                kg_data['ontology_version'] = len(self.processing_history)
                kg_data['domain'] = ontology.domain_context
                
                return kg_data
            return None
            
        except Exception as e:
            print(f"❌ Knowledge graph çıkarım hatası: {e}")
            return None
    
    def _update_ontology_with_feedback(self, kg_data: Dict[str, Any]):
        """Çıkarılan verilerle ontoloji şemasını günceller (sürekli öğrenme)"""
        
        if not self.learned_ontology:
            return
        
        # Yeni entity türlerini öğren
        for node in kg_data.get('nodes', []):
            entity_type = node.get('type', '')
            if entity_type and entity_type in self.learned_ontology.entities:
                self.learned_ontology.entities[entity_type].frequency += 1
                if len(self.learned_ontology.entities[entity_type].examples) < 10:
                    self.learned_ontology.entities[entity_type].examples.append(node)
        
        # Yeni ilişki türlerini öğren
        for rel in kg_data.get('relationships', []):
            rel_type = rel.get('type', '')
            for rel_key, rel_schema in self.learned_ontology.relations.items():
                if rel_schema.relation_type == rel_type:
                    rel_schema.frequency += 1
                    if len(rel_schema.examples) < 10:
                        rel_schema.examples.append(rel.get('properties', {}).get('description', ''))
    
    def process_entire_dataset(self, json_file: str, output_file: str = "dynamic_knowledge_graphs.json") -> Dict[str, Any]:
        """
        ADIM 4: Tüm veri setini işler
        1. İlk örneklerden ontoloji öğrenir
        2. Tüm verilere ontoloji uygular
        3. Knowledge graph'ları oluşturur
        """
        print(f"🚀 Dinamik ontoloji ile veri seti işleniyor: {json_file}")
        
        # ID takip sistemini sıfırla
        self.node_id_mapping = {}
        self.used_ids = set()
        
        # Veri setini oku
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
        except Exception as e:
            print(f"❌ Dosya okuma hatası: {e}")
            return {}
        
        # Veri yapısını tespit et
        if isinstance(dataset, list):
            data_items = dataset
        elif isinstance(dataset, dict) and 'articles' in dataset:
            data_items = dataset['articles']
        else:
            print("❌ Veri yapısı tanınmadı!")
            return {}
        
        print(f"📊 {len(data_items)} veri öğesi bulundu")
        
        # 1. Veri yapısını analiz et (ilk 5 örnekle)
        structure_info = self.analyze_data_structure(data_items[:5])
        
        # 2. Dinamik ontoloji çıkar (ilk 3 örnekle)  
        ontology = self.extract_dynamic_ontology(data_items[:10], structure_info)  # Daha fazla örnek
        
        # 3. Tüm verilerden knowledge graph çıkar
        all_knowledge_graphs = []
        successful_extractions = 0
        
        for i, item in enumerate(data_items, 1):
            print(f"\n🔄 Veri {i}/{len(data_items)} işleniyor...")
            
            # Unique ID oluştur
            item_id = item.get('id', item.get('title', f"item_{i}"))[:50]
            item['id'] = item_id
            
            # Knowledge graph çıkar
            kg = self.extract_knowledge_graph_with_ontology(item)
            
            if kg and kg.get('nodes'):  # En az bir node olmalı
                kg['item_id'] = item_id
                kg['item_title'] = item.get('title', item.get('summary', 'Unknown'))[:100]
                all_knowledge_graphs.append(kg)
                successful_extractions += 1
                
                node_count = len(kg.get('nodes', []))
                rel_count = len(kg.get('relationships', []))
                print(f"   ✅ Başarılı: {node_count} node, {rel_count} relation")

                for n in kg.get('nodes', []):
                    print(f"      - {n.get('name','unknown')} ({n.get('type','Unknown')})") 

                for r in kg.get('relationships', []):
                    print(f"      - {r.get('source')} --[{r.get('type')}]--> {r.get('target')}")                
            else:
                print(f"   ❌ Başarısız")
            
            # Rate limiting
            time.sleep(0.5)
        
        # 4. Sonuçları kaydet
        result = {
            'ontology_schema': {
                'entities': {k: {
                    'name': v.name,
                    'attributes': v.attributes,
                    'frequency': v.frequency,
                    'description': v.description,
                    'confidence': v.confidence
                } for k, v in ontology.entities.items()},
                'relations': {k: {
                    'source': v.source_type,
                    'target': v.target_type,
                    'relation': v.relation_type,
                    'frequency': v.frequency,
                    'description': v.description,
                    'confidence': v.confidence
                } for k, v in ontology.relations.items()},
                'domain': ontology.domain_context,
                'confidence_score': ontology.confidence_score
            },
            'data_structure': structure_info,
            'total_items': len(data_items),
            'successful_extractions': successful_extractions,
            'extraction_rate': f"{(successful_extractions/len(data_items)*100):.1f}%",
            'knowledge_graphs': all_knowledge_graphs,
            'extraction_method': 'dynamic_ontology_improved'
        }
        
        # Dosyaya kaydet
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    
        
        return result  
    def save_learned_ontology(self, filename: str = "learned_ontology.json"):
        """Öğrenilen ontoloji şemasını kaydet"""
        if not self.learned_ontology:
            print("❌ Kaydedilecek ontoloji bulunamadı!")
            return
        
        ontology_data = {
            'entities': {k: {
                'name': v.name,
                'attributes': v.attributes,
                'frequency': v.frequency,
                'examples': v.examples[:5]  # İlk 5 örneği kaydet
            } for k, v in self.learned_ontology.entities.items()},
            'relations': {k: {
                'source_type': v.source_type,
                'target_type': v.target_type,
                'relation_type': v.relation_type,
                'frequency': v.frequency,
                'examples': v.examples[:5]
            } for k, v in self.learned_ontology.relations.items()},
            'domain_context': self.learned_ontology.domain_context,
            'data_structure': self.learned_ontology.data_structure,
            'node_id_mapping': self.node_id_mapping  # ID mapping'i kaydet
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(ontology_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 Ontoloji kaydedildi: {filename}")
    
    def load_learned_ontology(self, filename: str = "learned_ontology.json") -> bool:
        """Önceden öğrenilmiş ontoloji şemasını yükle"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                ontology_data = json.load(f)
            
            # EntitySchema'ları oluştur
            entities = {}
            for k, v in ontology_data['entities'].items():
                entities[k] = EntitySchema(
                    name=v['name'],
                    attributes=v['attributes'],
                    frequency=v['frequency'],
                    examples=v['examples']
                )
            
            # RelationSchema'ları oluştur
            relations = {}
            for k, v in ontology_data['relations'].items():
                relations[k] = RelationSchema(
                    source_type=v['source_type'],
                    target_type=v['target_type'],
                    relation_type=v['relation_type'],
                    frequency=v['frequency'],
                    examples=v['examples']
                )
            
            self.learned_ontology = DynamicOntology(
                entities=entities,
                relations=relations,
                data_structure=ontology_data['data_structure'],
                domain_context=ontology_data['domain_context']
            )
            
            # ID mapping'i yükle
            self.node_id_mapping = ontology_data.get('node_id_mapping', {})
            self.used_ids = set(self.node_id_mapping.values())
            
            print(f"✅ Ontoloji yüklendi: {filename}")
            print(f"   Domain: {self.learned_ontology.domain_context}")
            print(f"   Entity türleri: {len(entities)}")
            print(f"   İlişki türleri: {len(relations)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ontoloji yükleme hatası: {e}")
            return False
    
    def _call_groq_api(self, prompt: str, max_tokens: int = 1500) -> Optional[str]:
        """Groq API çağrısı yapar"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.1  # Daha tutarlı sonuçlar için düşük temperature
            }
            
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            
            if response.status_code == 200:
                content = response.json()['choices'][0]['message']['content']
                # JSON bloğunu çıkar
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx != -1:
                    return content[start_idx:end_idx]
                return content
            else:
                print(f"❌ API hatası: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"❌ API çağrı hatası: {e}")
            return None


def main():
    """Test fonksiyonu"""
    print("🚀 İYİLEŞTİRİLMİŞ DİNAMİK ONTOLOJİ SİSTEMİ")
    print("=" * 60)
    
    try:
        # Extractor'ı başlat
        extractor = DynamicOntologyExtractor()
        
        # Örnek veri dosyası
        json_file = "sharepoint_news.json"  # Senin dosya adın
        
        # Tüm sistemi çalıştır
        result = extractor.process_entire_dataset(json_file)
        
        if result:
            # Öğrenilen ontoloji şemasını kaydet
            extractor.save_learned_ontology()
            
            print(f"\n📈 ÖZET RAPOR:")
            print(f"   📊 İşlenen veri: {result['total_items']}")
            print(f"   ✅ Başarılı: {result['successful_extractions']}")  
            print(f"   📈 Başarı oranı: {result['extraction_rate']}")
            
            # Neo4j'e yükleme önerisi
            print(f"\n💡 Sonraki adım: Neo4j'e yükleme")
            print(f"   python neo4j_import.py dynamic_knowledge_graphs.json")
        
    except Exception as e:
        print(f"❌ Sistem hatası: {e}")


if __name__ == "__main__":
    main()