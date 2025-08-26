"""
NEO4J KNOWLEDGE GRAPH İMPORTER
Dinamik ontoloji ile çıkarılan knowledge graph verilerini Neo4j'e yükler
"""

import json
import time
from typing import Dict, Any, List, Optional
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv
from collections import Counter

load_dotenv()

class Neo4jKnowledgeGraphImporter:
    """Knowledge Graph'ları Neo4j'e import eden sınıf"""
    
    def __init__(self):
        # Neo4j bağlantı bilgileri
        self.uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
        self.username = os.getenv('NEO4J_USERNAME', 'neo4j')
        self.password = os.getenv('NEO4J_PASSWORD', 'password')
        
        print(f"🔌 Neo4j bağlantısı kuruluyor: {self.uri}")
        
        try:
            self.driver = GraphDatabase.driver(
                self.uri, 
                auth=(self.username, self.password),
                max_connection_lifetime=30 * 60,  # 30 dakika
                max_connection_pool_size=50,
                connection_acquisition_timeout=2 * 60,  # 2 dakika
            )
            
            # Bağlantı testi
            self.driver.verify_connectivity()
            print("✅ Neo4j bağlantısı başarılı!")
            
        except Exception as e:
            print(f"❌ Neo4j bağlantı hatası: {e}")
            print("\n📋 Kontrol listesi:")
            print("   1. Neo4j Desktop çalışıyor mu?")
            print("   2. Veritabanı başlatıldı mı?")
            print("   3. .env dosyasındaki bilgiler doğru mu?")
            print("   4. Port 7687 açık mı?")
            raise
    
    def clear_database(self):
        """Veritabanını temizle (opsiyonel)"""
        print("🗑️  Veritabanı temizleniyor...")
        
        with self.driver.session() as session:
            # Tüm ilişkileri sil
            session.run("MATCH ()-[r]-() DELETE r")
            # Tüm node'ları sil
            session.run("MATCH (n) DELETE n")
            
        print("✅ Veritabanı temizlendi")
    
    def create_indexes(self, entity_types: List[str]):
        """Performans için indexler oluştur"""
        print("📊 İndexler oluşturuluyor...")
        
        with self.driver.session() as session:
            # Her entity türü için index
            for entity_type in entity_types:
                try:
                    # Name index'i
                    session.run(f"CREATE INDEX {entity_type.lower()}_name_idx IF NOT EXISTS FOR (n:{entity_type}) ON (n.name)")
                    # ID index'i
                    session.run(f"CREATE INDEX {entity_type.lower()}_id_idx IF NOT EXISTS FOR (n:{entity_type}) ON (n.id)")
                    print(f"   ✅ {entity_type} index'leri oluşturuldu")
                except Exception as e:
                    print(f"   ⚠️  {entity_type} index hatası: {e}")
        
        print("✅ İndexler hazırlandı")
    
    def import_knowledge_graphs(self, json_file: str) -> Dict[str, Any]:
        """Ana import fonksiyonu"""
        print(f"📥 Knowledge Graph import işlemi başlıyor: {json_file}")
        print("=" * 60)
        
        # JSON verisini oku
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ Dosya okuma hatası: {e}")
            return {}
        
        # Veri yapısını kontrol et
        knowledge_graphs = data.get('knowledge_graphs', [])
        ontology_schema = data.get('ontology_schema', {})
        
        print(f"📊 İmport edilecek veriler:")
        print(f"   📈 Knowledge Graph sayısı: {len(knowledge_graphs)}")
        print(f"   🏷️  Entity türleri: {len(ontology_schema.get('entities', {}))}")
        print(f"   🔗 İlişki türleri: {len(ontology_schema.get('relations', {}))}")
        print(f"   🎯 Domain: {ontology_schema.get('domain', 'unknown')}")
        
        # İstatistikleri hesapla
        stats = self._calculate_stats(knowledge_graphs)
        
        # Indexleri oluştur
        entity_types = list(ontology_schema.get('entities', {}).keys())
        if entity_types:
            self.create_indexes(entity_types)
        
        # Knowledge Graph'ları import et
        import_results = self._import_all_graphs(knowledge_graphs, ontology_schema)
        
        # Sonuç raporu
        final_stats = self._get_final_database_stats()
        
        result = {
            'import_summary': import_results,
            'pre_import_stats': stats,
            'post_import_stats': final_stats,
            'ontology_schema': ontology_schema
        }
        
        self._print_final_report(result)
        
        return result
    
    def _calculate_stats(self, knowledge_graphs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """İmport öncesi istatistikleri hesapla"""
        total_nodes = 0
        total_relationships = 0
        entity_types = Counter()
        relationship_types = Counter()
        
        for kg in knowledge_graphs:
            nodes = kg.get('nodes', [])
            relationships = kg.get('relationships', [])
            
            total_nodes += len(nodes)
            total_relationships += len(relationships)
            
            # Entity türlerini say
            for node in nodes:
                entity_types[node.get('type', 'Unknown')] += 1
            
            # İlişki türlerini say
            for rel in relationships:
                relationship_types[rel.get('type', 'Unknown')] += 1
        
        return {
            'total_knowledge_graphs': len(knowledge_graphs),
            'total_nodes': total_nodes,
            'total_relationships': total_relationships,
            'entity_type_distribution': dict(entity_types),
            'relationship_type_distribution': dict(relationship_types)
        }
    
    def _import_all_graphs(self, knowledge_graphs: List[Dict[str, Any]], 
                          ontology_schema: Dict[str, Any]) -> Dict[str, Any]:
        """Tüm knowledge graph'ları import et"""
        print("\n🚀 Knowledge Graph import işlemi başlıyor...")
        
        successful_imports = 0
        failed_imports = 0
        total_nodes_created = 0
        total_relationships_created = 0
        
        for i, kg in enumerate(knowledge_graphs, 1):
            print(f"\n📋 Graph {i}/{len(knowledge_graphs)} işleniyor...")
            
            item_id = kg.get('item_id', f'graph_{i}')
            item_title = kg.get('item_title', 'Unknown Title')
            
            try:
                # Node'ları import et
                nodes_created = self._import_nodes(kg.get('nodes', []), item_id)
                
                # İlişkileri import et
                relationships_created = self._import_relationships(kg.get('relationships', []), item_id)
                
                total_nodes_created += nodes_created
                total_relationships_created += relationships_created
                successful_imports += 1
                
                print(f"   ✅ Başarılı: {nodes_created} node, {relationships_created} relation")
                
            except Exception as e:
                print(f"   ❌ Hata: {e}")
                failed_imports += 1
            
            # Rate limiting
            time.sleep(0.1)
        
        return {
            'successful_imports': successful_imports,
            'failed_imports': failed_imports,
            'total_nodes_created': total_nodes_created,
            'total_relationships_created': total_relationships_created,
            'success_rate': f"{(successful_imports/len(knowledge_graphs)*100):.1f}%" if knowledge_graphs else "0%"
        }
    
    def _import_nodes(self, nodes: List[Dict[str, Any]], source_graph: str) -> int:
        """Node'ları Neo4j'e import et"""
        if not nodes:
            return 0
        
        nodes_created = 0
        
        with self.driver.session() as session:
            for node in nodes:
                try:
                    node_id = node.get('id', 'unknown')
                    label = node.get('label', 'Unknown')
                    node_type = node.get('type', 'Unknown')
                    properties = node.get('properties', {})
                    
                    # Node'un tüm özelliklerini birleştir
                    all_properties = {
                        'id': node_id,
                        'name': label,
                        'label': label,
                        'source_graph': source_graph,
                        **properties
                    }
                    
                    # Cypher query
                    cypher = f"""
                    MERGE (n:{node_type} {{id: $id}})
                    SET n += $properties
                    RETURN n
                    """
                    
                    result = session.run(cypher, id=node_id, properties=all_properties)
                    
                    if result.single():
                        nodes_created += 1
                    
                except Exception as e:
                    print(f"     ⚠️  Node import hatası ({node.get('id', 'unknown')}): {e}")
        
        return nodes_created
    
    def _import_relationships(self, relationships: List[Dict[str, Any]], source_graph: str) -> int:
        """İlişkileri Neo4j'e import et"""
        if not relationships:
            return 0
        
        relationships_created = 0
        
        with self.driver.session() as session:
            for rel in relationships:
                try:
                    source_id = rel.get('source', '')
                    target_id = rel.get('target', '')
                    rel_type = rel.get('type', 'RELATED_TO').upper().replace(' ', '_')
                    properties = rel.get('properties', {})
                    
                    # İlişki özelliklerini hazırla
                    rel_properties = {
                        'source_graph': source_graph,
                        **properties
                    }
                    
                    # Cypher query
                    cypher = f"""
                    MATCH (source {{id: $source_id}})
                    MATCH (target {{id: $target_id}})
                    MERGE (source)-[r:{rel_type}]->(target)
                    SET r += $properties
                    RETURN r
                    """
                    
                    result = session.run(
                        cypher, 
                        source_id=source_id, 
                        target_id=target_id, 
                        properties=rel_properties
                    )
                    
                    if result.single():
                        relationships_created += 1
                    
                except Exception as e:
                    print(f"     ⚠️  Relationship import hatası: {e}")
        
        return relationships_created
    
    def _get_final_database_stats(self) -> Dict[str, Any]:
        """Import sonrası veritabanı istatistikleri"""
        print("\n📊 Veritabanı istatistikleri hesaplanıyor...")
        
        with self.driver.session() as session:
            # Toplam node sayısı
            node_count = session.run("MATCH (n) RETURN count(n) as count").single()['count']
            
            # Toplam ilişki sayısı
            rel_count = session.run("MATCH ()-[r]-() RETURN count(r) as count").single()['count']
            
            # Entity türü dağılımı
            entity_distribution = {}
            labels_result = session.run("CALL db.labels()")
            for record in labels_result:
                label = record['label']
                count = session.run(f"MATCH (n:{label}) RETURN count(n) as count").single()['count']
                entity_distribution[label] = count
            
            # İlişki türü dağılımı
            relationship_distribution = {}
            types_result = session.run("CALL db.relationshipTypes()")
            for record in types_result:
                rel_type = record['relationshipType']
                count = session.run(f"MATCH ()-[r:{rel_type}]-() RETURN count(r) as count").single()['count']
                relationship_distribution[rel_type] = count
        
        return {
            'total_nodes': node_count,
            'total_relationships': rel_count,
            'entity_types': entity_distribution,
            'relationship_types': relationship_distribution
        }
    
    def _print_final_report(self, result: Dict[str, Any]):
        """Final raporu yazdır"""
        print("\n🎉 NEO4J İMPORT İŞLEMİ TAMAMLANDI!")
        print("=" * 60)
        
        import_summary = result['import_summary']
        post_stats = result['post_import_stats']
        
        print(f"📈 İMPORT SONUÇLARI:")
        print(f"   ✅ Başarılı import: {import_summary['successful_imports']}")
        print(f"   ❌ Başarısız import: {import_summary['failed_imports']}")
        print(f"   📊 Başarı oranı: {import_summary['success_rate']}")
        
        print(f"\n🗄️  VERİTABANI İSTATİSTİKLERİ:")
        print(f"   📦 Toplam Node: {post_stats['total_nodes']}")
        print(f"   🔗 Toplam İlişki: {post_stats['total_relationships']}")
        
        print(f"\n🏷️  ENTİTY TÜRÜ DAĞILIMI:")
        for entity_type, count in post_stats['entity_types'].items():
            print(f"   • {entity_type}: {count}")
        
        print(f"\n🔗 İLİŞKİ TÜRÜ DAĞILIMI:")
        for rel_type, count in post_stats['relationship_types'].items():
            print(f"   • {rel_type}: {count}")
        
        print(f"\n💡 SONRAKİ ADIMLAR:")
        print(f"   1. Neo4j Browser'ı aç: http://localhost:7474")
        print(f"   2. Cypher sorgularıyla veriyi keşfet:")
        print(f"      MATCH (n) RETURN n LIMIT 10")
        print(f"      MATCH (n)-[r]-(m) RETURN n,r,m LIMIT 25")
        print(f"   3. Graph algoritmaları uygula")
        print(f"   4. Görselleştirme araçları kullan")
    
    def run_sample_queries(self):
        """Örnek sorgular çalıştır"""
        print("\n🔍 ÖRNEK SORGULAR ÇALIŞTIRILIYOR:")
        print("-" * 40)
        
        queries = [
            ("Toplam Node Sayısı", "MATCH (n) RETURN count(n) as node_count"),
            ("Toplam İlişki Sayısı", "MATCH ()-[r]-() RETURN count(r) as relationship_count"),
            ("En Çok Bağlantılı Node'lar", """
                MATCH (n)-[r]-()
                RETURN n.name as name, n.type as type, count(r) as connections
                ORDER BY connections DESC
                LIMIT 5
            """),
            ("Entity Türü Dağılımı", """
                MATCH (n)
                RETURN labels(n)[0] as entity_type, count(n) as count
                ORDER BY count DESC
            """)
        ]
        
        with self.driver.session() as session:
            for query_name, query in queries:
                try:
                    print(f"\n📊 {query_name}:")
                    result = session.run(query)
                    
                    for record in result:
                        print(f"   {dict(record)}")
                    
                except Exception as e:
                    print(f"   ❌ Sorgu hatası: {e}")
    
    def close(self):
        """Bağlantıyı kapat"""
        if hasattr(self, 'driver'):
            self.driver.close()
            print("🔌 Neo4j bağlantısı kapatıldı")


def main():
    """Ana çalıştırma fonksiyonu"""
    print("🚀 NEO4J KNOWLEDGE GRAPH IMPORTER")
    print("=" * 60)
    
    importer = None
    
    try:
        # İmporter'ı başlat
        importer = Neo4jKnowledgeGraphImporter()
        
        # JSON dosyasını kontrol et
        json_file = "dynamic_knowledge_graphs.json"
        if not os.path.exists(json_file):
            print(f"❌ Dosya bulunamadı: {json_file}")
            print("   Önce dinamik ontoloji extractor'ını çalıştırın!")
            return
        
        # Kullanıcıdan onay al
        print(f"\n⚠️  VERİTABANI TEMİZLEME UYARISI")
        print(f"   Mevcut Neo4j veritabanı temizlenecek!")
        confirm = input("   Devam etmek istiyorsunuz? (y/n): ").lower()
        
        if confirm == 'y':
            # Veritabanını temizle
            importer.clear_database()
            
            # Knowledge Graph'ları import et
            result = importer.import_knowledge_graphs(json_file)
            
            # Örnek sorguları çalıştır
            importer.run_sample_queries()
            
            # Sonuç dosyasına kaydet
            with open("neo4j_import_report.json", 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            print(f"\n📁 İmport raporu kaydedildi: neo4j_import_report.json")
            
        else:
            print("❌ İşlem iptal edildi")
    
    except Exception as e:
        print(f"❌ Ana hata: {e}")
        
    finally:
        # Bağlantıyı kapat
        if importer:
            importer.close()


if __name__ == "__main__":
    main()