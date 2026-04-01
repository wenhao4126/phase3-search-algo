#!/usr/bin/env python3
# ============================================================
# 优化版知识库服务 - Optimized Knowledge Service
# ============================================================
# 功能：集成语义搜索优化器的知识库服务
# 优化点：
#   1. 使用混合搜索算法
#   2. 智能查询扩展
#   3. 多因素结果重排序
#   4. 高性能缓存
# 作者：小码 3 🟡
# 日期：2026-03-23
# ============================================================

import json
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid
import sys
import os
from pathlib import Path


def _resolve_backend_path() -> str | None:
    """优先使用可注入路径，必要时回退到历史默认路径。"""
    env_path = os.getenv("MEMORY_HUB_BACKEND_PATH")
    if env_path and Path(env_path).exists():
        return env_path

    legacy_path = "/home/wen/projects/memory-hub/backend"
    if Path(legacy_path).exists():
        return legacy_path

    return None


_BACKEND_PATH = _resolve_backend_path()
if _BACKEND_PATH and _BACKEND_PATH not in sys.path:
    sys.path.insert(0, _BACKEND_PATH)

from app.database import db
from app.services.embedding_service import embedding_service
from app.config import settings

# 导入优化器
from semantic_search_optimizer import (
    SemanticSearchOptimizer,
    SearchConfig,
    SearchResult,
    optimized_search
)

logger = logging.getLogger(__name__)


class OptimizedKnowledgeService:
    """
    优化版知识库服务
    
    基于原有的 KnowledgeService，集成语义搜索优化器
    提供更精准、更高效的搜索体验
    """
    
    DEFAULT_AGENT_ID = None
    
    def __init__(self):
        # 初始化搜索优化器
        self.config = SearchConfig(
            vector_weight=0.6,
            keyword_weight=0.4,
            match_threshold=0.25,  # 降低阈值以提高召回率
            max_results=10,
            use_query_expansion=True,
            use_reranking=True,
            recency_boost=True,
            diversity_boost=True
        )
        self.optimizer = SemanticSearchOptimizer(self.config)
        logger.info("OptimizedKnowledgeService 初始化完成")
    
    async def _get_knowledge_agent_id(self) -> uuid.UUID:
        """获取知识库智能体 ID"""
        if self.DEFAULT_AGENT_ID:
            return self.DEFAULT_AGENT_ID
        
        query = "SELECT id FROM agents WHERE name = '知识' LIMIT 1"
        result = await db.fetchrow(query)
        
        if result:
            self.DEFAULT_AGENT_ID = result['id']
        else:
            create_query = """
                INSERT INTO agents (name, description, capabilities, metadata)
                VALUES (
                    '知识',
                    '知识库 agent，存储所有知识文件',
                    ARRAY['knowledge_management', 'question_answering'],
                    '{"role": "knowledge_base"}'
                )
                RETURNING id
            """
            result = await db.fetchrow(create_query)
            self.DEFAULT_AGENT_ID = result['id']
            logger.info(f"创建知识库 agent: {self.DEFAULT_AGENT_ID}")
        
        return self.DEFAULT_AGENT_ID
    
    async def create(
        self,
        title: str,
        content: str,
        source: str,
        url: str = None,
        category: str = None,
        tags: List[str] = None,
        metadata: dict = None,
        file_path: str = None
    ) -> uuid.UUID:
        """创建知识记录（保持与原接口兼容）"""
        if not title or not title.strip():
            raise ValueError("标题不能为空")
        
        if not content or not content.strip():
            raise ValueError("内容不能为空")
        
        if not source or not source.strip():
            raise ValueError("来源不能为空")
        
        logger.info(f"创建知识记录: title={title[:50]}, source={source}")
        
        try:
            agent_id = await self._get_knowledge_agent_id()
            
            # 生成向量嵌入
            text_for_embedding = f"{title}\n{content[:1000]}"
            embedding = await embedding_service.get_embedding(text_for_embedding)
            embedding_str = f"[{','.join(map(str, embedding))}]"
            
            logger.info(f"生成向量成功，维度: {len(embedding)}")
            
            # 准备元数据
            full_metadata = metadata or {}
            full_metadata.update({
                "source": source,
                "url": url,
                "created_by": source,
                "created_at": datetime.now().isoformat()
            })
            
            if url:
                full_metadata["url"] = url
            
            metadata_json = json.dumps(full_metadata)
            
            # 插入数据库
            query = """
                INSERT INTO knowledge (
                    agent_id, title, content, category, tags, source, 
                    embedding, metadata, file_path
                ) VALUES ($1, $2, $3, $4, $5, $6, $7::vector, $8::jsonb, $9)
                RETURNING id
            """
            
            knowledge_id = await db.fetchval(
                query,
                agent_id,
                title,
                content,
                category or "documentation",
                tags or [],
                source,
                embedding_str,
                metadata_json,
                file_path
            )
            
            logger.info(f"知识记录创建成功: knowledge_id={knowledge_id}")
            
            # 清除相关缓存
            await self.optimizer.clear_cache()
            
            return knowledge_id
        
        except Exception as e:
            logger.error(f"创建知识记录失败: {e}", exc_info=True)
            raise
    
    async def optimized_search(
        self,
        query: str = None,
        category: str = None,
        source: str = None,
        limit: int = 10,
        match_threshold: float = 0.25,
        agent_id: str = None
    ) -> List[Dict[str, Any]]:
        """
        优化的语义搜索
        
        使用混合搜索算法（向量 + 关键词），提供更精准的搜索结果
        
        Args:
            query: 搜索文本
            category: 分类过滤
            source: 来源过滤
            limit: 返回数量限制
            match_threshold: 相似度阈值
            agent_id: 智能体 ID（可选）
        
        Returns:
            搜索结果列表，包含增强的评分信息
        """
        if not query:
            return await self.list_by_source(source or "", limit)
        
        logger.info(f"执行优化搜索: query={query[:50]}")
        
        try:
            # 更新配置
            self.config.max_results = limit
            self.config.match_threshold = match_threshold
            
            # 执行优化搜索
            results = await self.optimizer.search(
                query=query,
                embedding_service=embedding_service,
                db_service=db,
                agent_id=agent_id,
                category=category,
                source=source
            )
            
            # 转换为字典格式（保持与原接口兼容）
            formatted_results = []
            for result in results:
                formatted_results.append({
                    'id': result.id,
                    'title': result.title,
                    'content': result.content,
                    'category': result.category,
                    'tags': result.tags,
                    'source': result.source,
                    'metadata': result.metadata,
                    'created_at': result.created_at,
                    'similarity': round(result.final_score, 4),
                    'vector_score': round(result.vector_score, 4),
                    'keyword_score': round(result.keyword_score, 4),
                    'search_method': self._determine_search_method(result)
                })
            
            logger.info(f"优化搜索完成: {len(formatted_results)} 条结果")
            return formatted_results
        
        except Exception as e:
            logger.error(f"优化搜索失败: {e}", exc_info=True)
            # 降级到简单搜索
            return await self.search(
                query=query,
                category=category,
                source=source,
                limit=limit,
                match_threshold=match_threshold
            )
    
    def _determine_search_method(self, result: SearchResult) -> str:
        """确定搜索方法"""
        if result.vector_score > 0.3 and result.keyword_score > 0.3:
            return "hybrid"
        elif result.vector_score > 0.3:
            return "vector"
        elif result.keyword_score > 0.3:
            return "keyword"
        else:
            return "fallback"
    
    async def search(
        self,
        query: str = None,
        category: str = None,
        source: str = None,
        limit: int = 10,
        match_threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        标准向量搜索（保持与原接口兼容）
        
        使用纯向量相似性搜索
        """
        if not query:
            return await self.list_by_source(source or "", limit)
        
        logger.info(f"标准搜索: query={query[:50]}")
        
        try:
            embedding = await embedding_service.get_embedding(query)
            embedding_str = f"[{','.join(map(str, embedding))}]"
            
            conditions = []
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
            
            where_clause = " AND ".join(conditions) if conditions else "TRUE"
            
            search_query = f"""
                SELECT 
                    id, agent_id, title, content, category, 
                    tags, source, importance, metadata,
                    created_at,
                    1 - (embedding <=> $1::vector) AS similarity
                FROM knowledge
                WHERE {where_clause}
                  AND 1 - (embedding <=> $1::vector) >= ${param_idx}
                ORDER BY similarity DESC
                LIMIT ${param_idx + 1}
            """
            
            params.extend([match_threshold, limit])
            
            rows = await db.fetch(search_query, *params)
            
            results = []
            for row in rows:
                result = dict(row)
                if isinstance(result.get('metadata'), str):
                    try:
                        result['metadata'] = json.loads(result['metadata'])
                    except json.JSONDecodeError:
                        result['metadata'] = {}
                if 'similarity' in result:
                    result['similarity'] = round(result['similarity'], 4)
                results.append(result)
            
            return results
        
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            raise
    
    async def get(self, knowledge_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        """获取知识详情"""
        try:
            query = """
                SELECT 
                    id, agent_id, title, content, category, 
                    tags, source, importance, metadata, 
                    created_at, updated_at
                FROM knowledge
                WHERE id = $1
            """
            
            row = await db.fetchrow(query, knowledge_id)
            
            if not row:
                return None
            
            result = dict(row)
            if isinstance(result.get('metadata'), str):
                try:
                    result['metadata'] = json.loads(result['metadata'])
                except json.JSONDecodeError:
                    result['metadata'] = {}
            
            return result
        
        except Exception as e:
            logger.error(f"获取知识详情失败: {e}")
            raise
    
    async def list_by_source(
        self,
        source: str = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """按来源列出知识"""
        try:
            if source:
                query = """
                    SELECT 
                        id, agent_id, title, content, category, 
                        tags, source, importance, metadata, created_at
                    FROM knowledge
                    WHERE source = $1
                    ORDER BY created_at DESC
                    LIMIT $2 OFFSET $3
                """
                rows = await db.fetch(query, source, limit, offset)
            else:
                query = """
                    SELECT 
                        id, agent_id, title, content, category, 
                        tags, source, importance, metadata, created_at
                    FROM knowledge
                    ORDER BY created_at DESC
                    LIMIT $1 OFFSET $2
                """
                rows = await db.fetch(query, limit, offset)
            
            results = []
            for row in rows:
                result = dict(row)
                if isinstance(result.get('metadata'), str):
                    try:
                        result['metadata'] = json.loads(result['metadata'])
                    except json.JSONDecodeError:
                        result['metadata'] = {}
                results.append(result)
            
            return results
        
        except Exception as e:
            logger.error(f"列出知识失败: {e}")
            raise
    
    async def delete(self, knowledge_id: uuid.UUID) -> bool:
        """删除知识记录"""
        try:
            query = "DELETE FROM knowledge WHERE id = $1"
            result = await db.execute(query, knowledge_id)
            success = result == "DELETE 1"
            
            if success:
                await self.optimizer.clear_cache()
            
            return success
        
        except Exception as e:
            logger.error(f"删除知识失败: {e}")
            raise
    
    async def get_statistics(self) -> Dict[str, Any]:
        """获取知识统计信息"""
        try:
            query = """
                SELECT 
                    COUNT(*) as total,
                    COUNT(DISTINCT category) as categories,
                    COUNT(DISTINCT source) as sources
                FROM knowledge
            """
            row = await db.fetchrow(query)
            return dict(row)
        
        except Exception as e:
            logger.error(f"获取统计失败: {e}")
            raise


# 全局服务实例
optimized_knowledge_service = OptimizedKnowledgeService()


if __name__ == "__main__":
    print("优化版知识库服务已加载")
    print("主要改进：")
    print("  1. 混合搜索算法（向量 + 关键词）")
    print("  2. 智能查询扩展")
    print("  3. 多因素结果重排序")
    print("  4. 高性能缓存机制")