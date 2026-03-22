#!/usr/bin/env python3
# ============================================================
# 语义搜索优化器 - 测试脚本
# ============================================================
# 功能：测试优化后的搜索算法
# 作者：小码 3 🟡
# 日期：2026-03-23
# ============================================================

import asyncio
import sys
import os

# 添加项目路径
sys.path.insert(0, '/home/wen/projects/memory-hub/backend')
sys.path.insert(0, '/tmp/phase3-search-algo')

from app.database import db
from app.services.embedding_service import embedding_service
from semantic_search_optimizer import (
    SemanticSearchOptimizer,
    SearchConfig,
    optimized_search
)


async def test_basic_search():
    """测试基本搜索功能"""
    print("\n" + "="*60)
    print("测试 1: 基本搜索功能")
    print("="*60)
    
    config = SearchConfig(
        vector_weight=0.6,
        keyword_weight=0.4,
        match_threshold=0.25,
        max_results=5,
        use_query_expansion=True,
        use_reranking=True
    )
    
    optimizer = SemanticSearchOptimizer(config)
    
    # 测试查询
    test_queries = [
        "Python 教程",
        "数据库优化",
        "API 开发",
        "Docker 部署"
    ]
    
    for query in test_queries:
        print(f"\n搜索查询：{query}")
        try:
            results = await optimizer.search(
                query=query,
                embedding_service=embedding_service,
                db_service=db
            )
            print(f"  找到 {len(results)} 条结果")
            
            for i, result in enumerate(results[:3], 1):
                print(f"  {i}. {result.title[:50]}")
                print(f"     向量分数：{result.vector_score:.4f}")
                print(f"     关键词分数：{result.keyword_score:.4f}")
                print(f"     最终分数：{result.final_score:.4f}")
        
        except Exception as e:
            print(f"  搜索失败：{e}")
    
    print("\n✅ 基本搜索测试完成")


async def test_query_expansion():
    """测试查询扩展功能"""
    print("\n" + "="*60)
    print("测试 2: 查询扩展功能")
    print("="*60)
    
    from semantic_search_optimizer import QueryExpander
    
    expander = QueryExpander()
    
    test_cases = [
        "Python 编程",
        "数据库部署",
        "API 接口测试"
    ]
    
    for query in test_cases:
        expanded = expander.expand(query)
        print(f"\n原始查询：{query}")
        print(f"扩展查询：{expanded}")
    
    print("\n✅ 查询扩展测试完成")


async def test_keyword_matching():
    """测试关键词匹配"""
    print("\n" + "="*60)
    print("测试 3: 关键词匹配")
    print("="*60)
    
    from semantic_search_optimizer import KeywordMatcher
    
    matcher = KeywordMatcher()
    
    test_cases = [
        {
            "query": "Python 教程",
            "title": "Python 编程入门教程",
            "content": "这是一个详细的 Python 编程教程，适合初学者学习 Python 语言",
            "tags": ["python", "编程", "教程"]
        },
        {
            "query": "数据库优化",
            "title": "MySQL 性能优化指南",
            "content": "数据库性能优化技巧，包括索引优化、查询优化等",
            "tags": ["数据库", "mysql", "优化"]
        }
    ]
    
    for case in test_cases:
        score = matcher.calculate_score(
            case["query"],
            case["title"],
            case["content"],
            case["tags"]
        )
        print(f"\n查询：{case['query']}")
        print(f"标题：{case['title']}")
        print(f"匹配分数：{score:.4f}")
    
    print("\n✅ 关键词匹配测试完成")


async def test_reranking():
    """测试结果重排序"""
    print("\n" + "="*60)
    print("测试 4: 结果重排序")
    print("="*60)
    
    from semantic_search_optimizer import ResultReranker, SearchResult, SearchConfig
    from datetime import datetime, timedelta
    
    config = SearchConfig(
        vector_weight=0.6,
        keyword_weight=0.4,
        recency_boost=True
    )
    
    reranker = ResultReranker(config)
    
    # 创建模拟结果
    now = datetime.now()
    results = [
        SearchResult(
            id="1",
            title="旧文档",
            content="这是一个旧文档",
            source="小搜",
            category="doc",
            tags=[],
            metadata={"importance": 0.5, "access_count": 10},
            vector_score=0.8,
            keyword_score=0.6,
            final_score=0.0,
            created_at=now - timedelta(days=100)
        ),
        SearchResult(
            id="2",
            title="新文档",
            content="这是一个新文档",
            source="小搜",
            category="doc",
            tags=[],
            metadata={"importance": 0.7, "access_count": 5},
            vector_score=0.75,
            keyword_score=0.65,
            final_score=0.0,
            created_at=now - timedelta(days=5)
        ),
        SearchResult(
            id="3",
            title="最新文档",
            content="这是最新文档",
            source="小搜",
            category="doc",
            tags=[],
            metadata={"importance": 0.6, "access_count": 20},
            vector_score=0.7,
            keyword_score=0.7,
            final_score=0.0,
            created_at=now - timedelta(days=1)
        )
    ]
    
    print("\n重排序前:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r.title} - 向量:{r.vector_score:.2f}, 关键词:{r.keyword_score:.2f}")
    
    reranked = reranker.rerank(results)
    
    print("\n重排序后:")
    for i, r in enumerate(reranked, 1):
        print(f"  {i}. {r.title} - 最终分数:{r.final_score:.4f}")
        print(f"     (向量:{r.vector_score:.2f} + 关键词:{r.keyword_score:.2f} + 时效性 + 重要性 + 访问频次)")
    
    print("\n✅ 重排序测试完成")


async def test_cache():
    """测试缓存功能"""
    print("\n" + "="*60)
    print("测试 5: 缓存功能")
    print("="*60)
    
    from semantic_search_optimizer import LRUCache
    
    cache = LRUCache(capacity=3)
    
    # 测试基本操作
    await cache.put("key1", "value1")
    await cache.put("key2", "value2")
    await cache.put("key3", "value3")
    
    print("\n缓存内容:")
    print(f"  key1: {await cache.get('key1')}")
    print(f"  key2: {await cache.get('key2')}")
    print(f"  key3: {await cache.get('key3')}")
    
    # 测试 LRU 淘汰
    await cache.put("key4", "value4")  # 应该淘汰 key1
    print(f"\n添加 key4 后，key1: {await cache.get('key1')}")  # 应该为 None
    print(f"key4: {await cache.get('key4')}")
    
    # 测试访问更新
    await cache.get("key2")  # 访问 key2
    await cache.put("key5", "value5")  # 应该淘汰 key3
    print(f"\n访问 key2 后添加 key5，key3: {await cache.get('key3')}")  # 应该为 None
    print(f"key2: {await cache.get('key2')}")  # 应该还在
    
    print("\n✅ 缓存测试完成")


async def main():
    """运行所有测试"""
    print("\n" + "="*60)
    print("语义搜索优化器 - 测试套件")
    print("="*60)
    
    try:
        # 初始化数据库
        await db.connect()
        print("✅ 数据库连接成功")
        
        # 运行测试
        await test_query_expansion()
        await test_keyword_matching()
        await test_reranking()
        await test_cache()
        await test_basic_search()
        
        print("\n" + "="*60)
        print("✅ 所有测试完成!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ 测试失败：{e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
