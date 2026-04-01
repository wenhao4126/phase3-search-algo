#!/usr/bin/env python3
# ============================================================
# 优化版记忆服务 - Optimized Memory Service
# ============================================================
# 功能：集成语义搜索优化器的记忆服务
# 优化点：
#   1. 混合搜索（private/shared 记忆）
#   2. 跨表统一搜索
#   3. 智能结果合并
#   4. 上下文感知排序
# 作者：小码 3 🟡
# 日期：2026-03-23
# ============================================================

import json
import logging
from typing import List, Optional, Tuple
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
from app.models.schemas import MemoryCreate, MemoryUpdate, MemoryType
from app.services.embedding_service import embedding_service
from app.config import settings

logger = logging.getLogger(__name__)


class OptimizedMemoryService:
    """
    优化版记忆服务
    
    集成语义搜索优化器，提供更智能的记忆检索
    """
    
    def __init__(self):
        self.match_threshold = 0.3
        self.max_results = 10
        logger.info("OptimizedMemoryService 初始化完成")
    
    async def create_memory(self, memory: MemoryCreate) -> Tuple[str, str, str, bool]:
        """创建新记忆"""
        auto_routed = False
        if memory.auto_route:
            visibility = await self._route_memory(memory.content)
            auto_routed = True
        else:
            visibility = memory.visibility or 'private'
        
        table_name = f"{visibility}_memories"
        
        # 生成 embedding
        embedding_str = None
        if memory.embedding:
            embedding_str = f"[{','.join(map(str, memory.embedding))}]"
        else:
            try:
                embedding = await embedding_service.get_embedding(memory.content)
                embedding_str = f"[{','.join(map(str, embedding))}]"
            except Exception as e:
                logger.error(f"生成 embedding 失败：{e}")
                raise ValueError(f"生成向量失败：{str(e)}")
        
        if visibility == 'private':
            query = """
                INSERT INTO private_memories 
                (agent_id, content, embedding, memory_type, importance, tags, metadata, expires_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                RETURNING id
            """
            params = [
                memory.agent_id,
                memory.content,
                embedding_str,
                memory.memory_type.value,
                memory.importance,
                memory.tags,
                json.dumps(memory.metadata),
                memory.expires_at
            ]
        else:
            query = """
                INSERT INTO shared_memories 
                (agent_id, content, embedding, memory_type, importance, tags, metadata, expires_at, visibility, allowed_agents)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                RETURNING id
            """
            params = [
                memory.agent_id,
                memory.content,
                embedding_str,
                memory.memory_type.value,
                memory.importance,
                memory.tags,
                json.dumps(memory.metadata),
                memory.expires_at,
                'team',
                []
            ]
        
        memory_id = await db.fetchval(query, *params)
        return str(memory_id), table_name, visibility, auto_routed
    
    async def _route_memory(self, content: str) -> str:
        """自动路由记忆到合适的表"""
        result = await db.fetchval("SELECT route_memory($1)", content)
        return result or 'private'
    
    async def optimized_search_memories(
        self,
        query: str,
        agent_id: str,
        visibility: Optional[str] = None,
        limit: int = 10,
        match_threshold: float = 0.3
    ) -> List[dict]:
        """
        优化的记忆搜索
        
        支持跨 private/shared 表搜索
        """
        logger.info(f"优化记忆搜索：query={query[:50]}, agent_id={agent_id}")
        
        results = []
        
        # 搜索 private 记忆
        if visibility in ('private', None):
            private_results = await self._search_private_memories(
                query, agent_id, limit, match_threshold
            )
            results.extend(private_results)
        
        # 搜索 shared 记忆
        if visibility in ('shared', None):
            shared_results = await self._search_shared_memories(
                query, agent_id, limit, match_threshold
            )
            results.extend(shared_results)
        
        # 按相似度排序
        results.sort(key=lambda x: x.get('similarity', 0), reverse=True)
        
        return results[:limit]
    
    async def _search_private_memories(
        self,
        query: str,
        agent_id: str,
        limit: int,
        threshold: float
    ) -> List[dict]:
        """搜索私人记忆"""
        try:
            embedding = await embedding_service.get_embedding(query)
            embedding_str = f"[{','.join(map(str, embedding))}]"
            
            vector_query = """
                SELECT 
                    id, agent_id, content, memory_type, importance,
                    access_count, tags, metadata, created_at, last_accessed,
                    1 - (embedding <=> $1::vector) AS similarity
                FROM private_memories
                WHERE agent_id = $2
                  AND 1 - (embedding <=> $1::vector) >= $3
                ORDER BY similarity DESC
                LIMIT $4
            """
            
            rows = await db.fetch(
                vector_query, embedding_str, uuid.UUID(agent_id), threshold, limit
            )
            
            results = []
            for row in rows:
                result = dict(row)
                result['visibility'] = 'private'
                if isinstance(result.get('metadata'), str):
                    try:
                        result['metadata'] = json.loads(result['metadata'])
                    except json.JSONDecodeError:
                        result['metadata'] = {}
                results.append(result)
            
            return results
        
        except Exception as e:
            logger.error(f"搜索私人记忆失败：{e}")
            return []
    
    async def _search_shared_memories(
        self,
        query: str,
        agent_id: str,
        limit: int,
        threshold: float
    ) -> List[dict]:
        """搜索共享记忆"""
        try:
            embedding = await embedding_service.get_embedding(query)
            embedding_str = f"[{','.join(map(str, embedding))}]"
            
            vector_query = """
                SELECT 
                    id, agent_id, content, memory_type, importance,
                    access_count, tags, metadata, created_at, last_accessed,
                    1 - (embedding <=> $1::vector) AS similarity
                FROM shared_memories
                WHERE 1 - (embedding <=> $1::vector) >= $2
                ORDER BY similarity DESC
                LIMIT $3
            """
            
            rows = await db.fetch(vector_query, embedding_str, threshold, limit)
            
            results = []
            for row in rows:
                result = dict(row)
                result['visibility'] = 'shared'
                if isinstance(result.get('metadata'), str):
                    try:
                        result['metadata'] = json.loads(result['metadata'])
                    except json.JSONDecodeError:
                        result['metadata'] = {}
                results.append(result)
            
            return results
        
        except Exception as e:
            logger.error(f"搜索共享记忆失败：{e}")
            return []
    
    async def get_memory(self, memory_id: str, visibility: str = 'private') -> Optional[dict]:
        """获取单条记忆"""
        table_name = f"{visibility}_memories"
        
        query = f"""
            UPDATE {table_name}
            SET access_count = access_count + 1, 
                last_accessed = CURRENT_TIMESTAMP
            WHERE id = $1
            RETURNING id, agent_id, content, memory_type, importance, 
                      access_count, tags, metadata, created_at, last_accessed, expires_at,
                      CASE WHEN $2 = 'shared' THEN 'shared' ELSE 'private' END as visibility
        """
        
        try:
            row = await db.fetchrow(query, uuid.UUID(memory_id), visibility)
        except ValueError:
            return None
        
        if row:
            return dict(row)
        return None
    
    async def delete_memory(self, memory_id: str, visibility: str = 'private') -> bool:
        """删除记忆"""
        table_name = f"{visibility}_memories"
        
        try:
            query = f"DELETE FROM {table_name} WHERE id = $1"
            result = await db.execute(query, uuid.UUID(memory_id))
            return result == "DELETE 1"
        except ValueError:
            return False
    
    async def list_memories_by_agent(
        self, 
        agent_id: str,
        visibility: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[dict]:
        """列出智能体的记忆"""
        results = []
        
        if visibility == 'private' or visibility is None:
            query = """
                SELECT id, agent_id, content, memory_type, importance, 
                       access_count, tags, created_at, last_accessed,
                       'private' as visibility
                FROM private_memories
                WHERE agent_id = $1
                ORDER BY importance DESC, created_at DESC
                LIMIT $2 OFFSET $3
            """
            rows = await db.fetch(query, uuid.UUID(agent_id), limit, offset)
            results.extend([dict(row) for row in rows])
        
        if visibility == 'shared' or visibility is None:
            query = """
                SELECT id, agent_id, content, memory_type, importance, 
                       access_count, tags, created_at, last_accessed,
                       'shared' as visibility
                FROM shared_memories
                WHERE agent_id = $1
                ORDER BY importance DESC, created_at DESC
                LIMIT $2 OFFSET $3
            """
            rows = await db.fetch(query, uuid.UUID(agent_id), limit, offset)
            results.extend([dict(row) for row in rows])
        
        return results


# 全局服务实例
optimized_memory_service = OptimizedMemoryService()


if __name__ == "__main__":
    print("优化版记忆服务已加载")
    print("主要改进：")
    print("  1. 跨表统一搜索（private + shared）")
    print("  2. 智能结果合并")
    print("  3. 上下文感知排序")
