#!/usr/bin/env python3
# ============================================================
# 语义搜索算法优化器 - Semantic Search Optimizer
# ============================================================
# 功能：提供高性能、高精度的语义搜索算法
# 优化点：
#   1. 混合搜索（向量相似性 + 关键词匹配）
#   2. 结果重排序（多因素评分）
#   3. 查询扩展（同义词/相关词）
#   4. 缓存机制
# 作者：小码 3 🟡
# 日期：2026-03-23
# ============================================================

import logging
import re
import hashlib
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import OrderedDict
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果数据类"""
    id: str
    title: str
    content: str
    source: str
    category: str
    tags: List[str]
    metadata: Dict[str, Any]
    vector_score: float  # 向量相似度分数
    keyword_score: float  # 关键词匹配分数
    final_score: float  # 最终综合分数
    created_at: Optional[datetime] = None


@dataclass
class SearchConfig:
    """搜索配置"""
    vector_weight: float = 0.6  # 向量搜索权重
    keyword_weight: float = 0.4  # 关键词搜索权重
    match_threshold: float = 0.3  # 最低匹配阈值
    max_results: int = 10  # 最大返回结果数
    use_query_expansion: bool = True  # 是否使用查询扩展
    use_reranking: bool = True  # 是否使用重排序
    recency_boost: bool = True  # 是否提升近期内容
    diversity_boost: bool = True  # 是否提升结果多样性


class LRUCache:
    """LRU 缓存实现（用于向量缓存）"""
    
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache = OrderedDict()
        self._lock = asyncio.Lock()
    
    async def get(self, key: str) -> Optional[Any]:
        async with self._lock:
            if key in self.cache:
                # 移动到末尾（最近使用）
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
    
    async def put(self, key: str, value: Any):
        async with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                if len(self.cache) >= self.capacity:
                    # 移除最旧的
                    self.cache.popitem(last=False)
            self.cache[key] = value
    
    async def clear(self):
        async with self._lock:
            self.cache.clear()


class QueryExpander:
    """查询扩展器 - 扩展查询词以提高召回率"""
    
    # 简单的同义词映射（实际项目中可以使用更复杂的词向量或知识图谱）
    SYNONYMS = {
        "python": ["py", "python3", "python编程"],
        "javascript": ["js", "node", "nodejs", "前端"],
        "database": ["db", "数据库", "sql", "存储"],
        "api": ["接口", "endpoint", "rest", "graphql"],
        "deploy": ["部署", "发布", "上线", "release"],
        "test": ["测试", "unittest", "pytest", "测试用例"],
        "bug": ["错误", "缺陷", "issue", "问题"],
        "optimize": ["优化", "性能", "提速", "改进"],
        "config": ["配置", "设置", "setup", "settings"],
        "docker": ["容器", "container", "镜像", "image"],
    }
    
    def __init__(self):
        self.expansion_cache = {}
    
    def expand(self, query: str) -> List[str]:
        """
        扩展查询词
        
        Args:
            query: 原始查询
        
        Returns:
            扩展后的查询词列表（包含原始查询）
        """
        if not query:
            return []
        
        # 检查缓存
        cache_key = hashlib.md5(query.lower().encode()).hexdigest()
        if cache_key in self.expansion_cache:
            return self.expansion_cache[cache_key]
        
        expanded = [query]  # 原始查询
        query_lower = query.lower()
        words = re.findall(r'\b\w+\b', query_lower)
        
        # 为每个词查找同义词
        for word in words:
            if word in self.SYNONYMS:
                for synonym in self.SYNONYMS[word]:
                    expanded_query = query_lower.replace(word, synonym)
                    if expanded_query not in expanded:
                        expanded.append(expanded_query)
        
        # 缓存结果
        self.expansion_cache[cache_key] = expanded
        return expanded


class KeywordMatcher:
    """关键词匹配器 - 计算关键词匹配分数"""
    
    def __init__(self):
        self.stopwords = set([
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
            "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
            "你", "会", "着", "没有", "看", "好", "自己", "这", "那"
        ])
    
    def tokenize(self, text: str) -> List[str]:
        """分词（简化版，实际项目可以使用 jieba 等分词工具）"""
        # 移除标点符号，转换为小写
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        # 过滤停用词和短词
        return [w for w in words if w not in self.stopwords and len(w) > 1]
    
    def calculate_score(
        self,
        query: str,
        title: str,
        content: str,
        tags: List[str]
    ) -> float:
        """
        计算关键词匹配分数
        
        评分因素：
        - 标题匹配（权重 0.5）
        - 内容匹配（权重 0.3）
        - 标签匹配（权重 0.2）
        """
        query_tokens = set(self.tokenize(query))
        if not query_tokens:
            return 0.0
        
        # 标题匹配
        title_tokens = set(self.tokenize(title))
        title_match = len(query_tokens & title_tokens) / len(query_tokens)
        
        # 内容匹配（只取前500字符以提高性能）
        content_tokens = set(self.tokenize(content[:500]))
        content_match = len(query_tokens & content_tokens) / len(query_tokens)
        
        # 标签匹配
        tag_tokens = set()
        for tag in tags:
            tag_tokens.update(self.tokenize(tag))
        tag_match = len(query_tokens & tag_tokens) / len(query_tokens) if tag_tokens else 0
        
        # 加权计算
        score = title_match * 0.5 + content_match * 0.3 + tag_match * 0.2
        
        # 精确匹配加分
        query_lower = query.lower()
        if query_lower in title.lower():
            score += 0.3  # 标题包含完整查询
        if query_lower in content.lower()[:500]:
            score += 0.1  # 内容包含完整查询
        
        return min(score, 1.0)  # 最高 1.0


class ResultReranker:
    """结果重排序器 - 基于多因素对结果进行重排序"""
    
    def __init__(self, config: SearchConfig):
        self.config = config
    
    def rerank(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        重排序搜索结果
        
        排序因素：
        1. 综合相似度分数（向量 + 关键词）
        2. 时效性（近期内容加分）
        3. 重要性（importance 字段）
        4. 访问频次（access_count）
        """
        if not results:
            return []
        
        # 计算时效性权重
        now = datetime.now()
        max_age_days = 365  # 一年前的内容不再获得时效性加分
        
        for result in results:
            # 基础分数：向量 + 关键词加权
            base_score = (
                result.vector_score * self.config.vector_weight +
                result.keyword_score * self.config.keyword_weight
            )
            
            # 时效性加分
            recency_boost = 0.0
            if self.config.recency_boost and result.created_at:
                age_days = (now - result.created_at).days
                if age_days < max_age_days:
                    # 越新的内容加分越多（指数衰减）
                    recency_boost = 0.1 * np.exp(-age_days / 30)
            
            # 重要性加分
            importance_boost = 0.0
            if result.metadata and 'importance' in result.metadata:
                importance = result.metadata.get('importance', 0.5)
                importance_boost = importance * 0.1
            
            # 访问频次加分
            access_boost = 0.0
            if result.metadata and 'access_count' in result.metadata:
                access_count = result.metadata.get('access_count', 0)
                # 访问次数越多，加分越多（但有上限）
                access_boost = min(access_count / 100, 0.1)
            
            # 计算最终分数
            result.final_score = base_score + recency_boost + importance_boost + access_boost
        
        # 按最终分数排序
        results.sort(key=lambda x: x.final_score, reverse=True)
        
        # 多样性提升（可选）
        if self.config.diversity_boost and len(results) > 5:
            results = self._apply_diversity(results)
        
        return results
    
    def _apply_diversity(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        应用多样性提升算法
        
        避免同一来源/类别的结果过多
        """
        diversified = []
        source_count = {}
        category_count = {}
        
        for result in results:
            source = result.source
            category = result.category
            
            # 检查是否过多
            source_penalty = min(source_count.get(source, 0) * 0.05, 0.2)
            category_penalty = min(category_count.get(category, 0) * 0.03, 0.15)
            
            # 应用惩罚
            result.final_score -= (source_penalty + category_penalty)
            
            # 记录
            source_count[source] = source_count.get(source, 0) + 1
            category_count[category] = category_count.get(category, 0) + 1
            
            diversified.append(result)
        
        # 重新排序
        diversified.sort(key=lambda x: x.final_score, reverse=True)
        return diversified


class SemanticSearchOptimizer:
    """
    语义搜索优化器
    
    提供优化的语义搜索功能，包括：
    - 混合搜索（向量 + 关键词）
    - 查询扩展
    - 结果重排序
    - 缓存机制
    """
    
    def __init__(self, config: Optional[SearchConfig] = None):
        self.config = config or SearchConfig()
        self.query_expander = QueryExpander()
        self.keyword_matcher = KeywordMatcher()
        self.reranker = ResultReranker(self.config)
        self.embedding_cache = LRUCache(capacity=1000)
        self.search_cache = LRUCache(capacity=500)
    
    async def get_embedding_with_cache(
        self,
        text: str,
        embedding_service
    ) -> List[float]:
        """带缓存的向量生成"""
        cache_key = hashlib.md5(text.encode()).hexdigest()
        
        cached = await self.embedding_cache.get(cache_key)
        if cached:
            return cached
        
        # 生成向量
        embedding = await embedding_service.get_embedding(text)
        await self.embedding_cache.put(cache_key, embedding)
        return embedding
    
    async def search(
        self,
        query: str,
        embedding_service,
        db_service,
        agent_id: Optional[str] = None,
        category: Optional[str] = None,
        source: Optional[str] = None
    ) -> List[SearchResult]:
        """
        执行优化的语义搜索
        
        Args:
            query: 搜索查询
            embedding_service: 向量服务
            db_service: 数据库服务
            agent_id: 智能体 ID（可选）
            category: 分类过滤（可选）
            source: 来源过滤（可选）
        
        Returns:
            排序后的搜索结果列表
        """
        if not query or not query.strip():
            return []
        
        logger.info(f"开始语义搜索: query={query[:50]}")
        
        # 检查搜索缓存
        cache_key = hashlib.md5(
            f"{query}:{agent_id}:{category}:{source}".encode()
        ).hexdigest()
        cached_result = await self.search_cache.get(cache_key)
        if cached_result:
            logger.info("命中搜索缓存")
            return cached_result
        
        # 步骤 1: 查询扩展
        queries = [query]
        if self.config.use_query_expansion:
            queries = self.query_expander.expand(query)
            logger.info(f"查询扩展: {len(queries)} 个变体")
        
        # 步骤 2: 向量搜索
        vector_results = await self._vector_search(
            queries, embedding_service, db_service, agent_id, category, source
        )
        
        # 步骤 3: 关键词匹配
        keyword_results = await self._keyword_search(
            query, db_service, agent_id, category, source
        )
        
        # 步骤 4: 合并结果
        merged_results = self._merge_results(vector_results, keyword_results)
        
        # 步骤 5: 重排序
        if self.config.use_reranking:
            merged_results = self.reranker.rerank(merged_results)
        
        # 过滤低分结果
        merged_results = [
            r for r in merged_results
            if r.final_score >= self.config.match_threshold
        ]
        
        # 限制结果数量
        merged_results = merged_results[:self.config.max_results]
        
        # 缓存结果
        await self.search_cache.put(cache_key, merged_results)
        
        logger.info(f"搜索完成: {len(merged_results)} 条结果")
        return merged_results
    
    async def _vector_search(
        self,
        queries: List[str],
        embedding_service,
        db_service,
        agent_id: Optional[str],
        category: Optional[str],
        source: Optional[str]
    ) -> Dict[str, SearchResult]:
        """执行向量搜索"""
        results = {}
        
        for query_text in queries:
            try:
                # 生成查询向量
                embedding = await self.get_embedding_with_cache(
                    query_text, embedding_service
                )
                
                # 构建向量搜索 SQL
                embedding_str = f"[{','.join(map(str, embedding))}]"
                
                # 这里假设 db_service 有相应的搜索方法
                # 实际实现需要根据具体的数据库服务调整
                rows = await self._execute_vector_search(
                    db_service, embedding_str, agent_id, category, source
                )
                
                for row in rows:
                    result_id = str(row.get('id'))
                    similarity = row.get('similarity', 0)
                    
                    if result_id not in results:
                        results[result_id] = SearchResult(
                            id=result_id,
                            title=row.get('title', ''),
                            content=row.get('content', '')[:500],
                            source=row.get('source', ''),
                            category=row.get('category', ''),
                            tags=row.get('tags', []),
                            metadata=row.get('metadata', {}),
                            vector_score=similarity,
                            keyword_score=0.0,
                            final_score=0.0,
                            created_at=row.get('created_at')
                        )
                    else:
                        # 保留最高相似度
                        results[result_id].vector_score = max(
                            results[result_id].vector_score, similarity
                        )
            
            except Exception as e:
                logger.error(f"向量搜索失败: {e}")
                continue
        
        return results
    
    async def _execute_vector_search(
        self,
        db_service,
        embedding_str: str,
        agent_id: Optional[str],
        category: Optional[str],
        source: Optional[str]
    ) -> List[Dict]:
        """执行向量搜索 SQL"""
        # 构建 WHERE 条件
        conditions = ["1 - (embedding <=> $1::vector) >= 0.3"]
        params = [embedding_str]
        param_idx = 2
        
        if category:
            conditions.append(f"category = ${param_idx}")
            params.append(category)
            param_idx += 1
        
        if source:
            conditions.append(f"source = ${param_idx}")
            params.append(source)
            param_idx += 1
        
        where_clause = " AND ".join(conditions)
        
        query = f"""
            SELECT 
                id, title, content, category, tags, source,
                metadata, created_at,
                1 - (embedding <=> $1::vector) AS similarity
            FROM knowledge
            WHERE {where_clause}
            ORDER BY similarity DESC
            LIMIT 50
        """
        
        rows = await db_service.fetch(query, *params)
        return [dict(row) for row in rows]
    
    async def _keyword_search(
        self,
        query: str,
        db_service,
        agent_id: Optional[str],
        category: Optional[str],
        source: Optional[str]
    ) -> Dict[str, SearchResult]:
        """执行关键词搜索"""
        results = {}
        
        try:
            # 构建 WHERE 条件
            conditions = []
            params = []
            param_idx = 1
            
            # 全文搜索条件
            search_pattern = f"%{query}%"
            conditions.append(f"(title ILIKE ${param_idx} OR content ILIKE ${param_idx})")
            params.append(search_pattern)
            param_idx += 1
            
            if category:
                conditions.append(f"category = ${param_idx}")
                params.append(category)
                param_idx += 1
            
            if source:
                conditions.append(f"source = ${param_idx}")
                params.append(source)
                param_idx += 1
            
            where_clause = " AND ".join(conditions) if conditions else "TRUE"
            
            query_sql = f"""
                SELECT 
                    id, title, content, category, tags, source,
                    metadata, created_at
                FROM knowledge
                WHERE {where_clause}
                LIMIT 50
            """
            
            rows = await db_service.fetch(query_sql, *params)
            
            for row in rows:
                result_id = str(row.get('id'))
                
                # 计算关键词匹配分数
                keyword_score = self.keyword_matcher.calculate_score(
                    query,
                    row.get('title', ''),
                    row.get('content', ''),
                    row.get('tags', [])
                )
                
                if result_id not in results:
                    results[result_id] = SearchResult(
                        id=result_id,
                        title=row.get('title', ''),
                        content=row.get('content', '')[:500],
                        source=row.get('source', ''),
                        category=row.get('category', ''),
                        tags=row.get('tags', []),
                        metadata=row.get('metadata', {}),
                        vector_score=0.0,
                        keyword_score=keyword_score,
                        final_score=0.0,
                        created_at=row.get('created_at')
                    )
                else:
                    results[result_id].keyword_score = max(
                        results[result_id].keyword_score, keyword_score
                    )
        
        except Exception as e:
            logger.error(f"关键词搜索失败: {e}")
        
        return results
    
    def _merge_results(
        self,
        vector_results: Dict[str, SearchResult],
        keyword_results: Dict[str, SearchResult]
    ) -> List[SearchResult]:
        """合并向量搜索和关键词搜索结果"""
        merged = {}
        
        # 合并向量结果
        for result_id, result in vector_results.items():
            merged[result_id] = result
        
        # 合并关键词结果
        for result_id, result in keyword_results.items():
            if result_id in merged:
                # 更新关键词分数
                merged[result_id].keyword_score = max(
                    merged[result_id].keyword_score,
                    result.keyword_score
                )
            else:
                merged[result_id] = result
        
        return list(merged.values())
    
    async def clear_cache(self):
        """清除缓存"""
        await self.embedding_cache.clear()
        await self.search_cache.clear()
        logger.info("缓存已清除")


# ============================================================
# 便捷函数
# ============================================================

async def optimized_search(
    query: str,
    embedding_service,
    db_service,
    agent_id: Optional[str] = None,
    category: Optional[str] = None,
    source: Optional[str] = None,
    config: Optional[SearchConfig] = None
) -> List[SearchResult]:
    """
    便捷的优化搜索函数
    
    示例：
        results = await optimized_search(
            query="Python 教程",
            embedding_service=embedding_service,
            db_service=db,
            category="documentation",
            max_results=10
        )
    """
    optimizer = SemanticSearchOptimizer(config)
    return await optimizer.search(
        query=query,
        embedding_service=embedding_service,
        db_service=db_service,
        agent_id=agent_id,
        category=category,
        source=source
    )


# 全局优化器实例
search_optimizer = SemanticSearchOptimizer()


if __name__ == "__main__":
    # 简单测试
    print("语义搜索优化器已加载")
    print("主要功能：")
    print("  1. 混合搜索（向量 + 关键词）")
    print("  2. 查询扩展")
    print("  3. 结果重排序")
    print("  4. 缓存机制")
