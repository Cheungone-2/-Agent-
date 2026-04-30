"""
重症护理科研文献智能分析与证据提取 Agent (ICU-Nurse-Evidence-Agent)
多 Agent 协作架构：检索 → 筛选与质量评价 → 数据提取 → 汇总与 GRADE 评级
支持持续学习 ICU 最新指南，辅助科研选题
"""

import asyncio
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum

# 外部依赖（需安装）
# pip install openai pymed requests beautifulsoup4 langchain chromadb tiktoken

import openai
from pymed import PubMed
import requests
from bs4 import BeautifulSoup

# ================== 配置与数据模型 ==================

class StudyDesign(Enum):
    RCT = "随机对照试验"
    COHORT = "队列研究"
    CASE_CONTROL = "病例对照研究"
    CROSS_SECTIONAL = "横断面研究"
    CASE_SERIES = "病例系列"
    SYSTEMATIC_REVIEW = "系统评价"
    META_ANALYSIS = "Meta分析"
    GUIDELINE = "指南"
    OTHER = "其他"

class RiskLevel(Enum):
    LOW = "低风险"
    MODERATE = "中风险"
    HIGH = "高风险"
    UNCLEAR = "不明确"

class GRADEQuality(Enum):
    HIGH = "高"
    MODERATE = "中等"
    LOW = "低"
    VERY_LOW = "极低"

@dataclass
class LiteratureItem:
    """文献条目"""
    id: str
    title: str
    abstract: str
    authors: List[str] = field(default_factory=list)
    journal: str = ""
    year: int = 0
    doi: str = ""
    source_db: str = ""  # pubmed, cnki
    full_text: Optional[str] = None
    keywords: List[str] = field(default_factory=list)

@dataclass
class ScreeningResult:
    """筛选与质量评价结果"""
    item: LiteratureItem
    passed: bool
    study_design: StudyDesign = StudyDesign.OTHER
    picos_match: Dict[str, bool] = field(default_factory=dict)  # P,I,C,O,S匹配情况
    risk_bias_level: RiskLevel = RiskLevel.UNCLEAR
    jbi_score: Optional[float] = None
    inclusion_reason: str = ""
    exclusion_reason: str = ""

@dataclass
class ExtractedData:
    """从单篇文献提取的结构化数据"""
    literature_id: str
    sample_size: int = 0
    population: str = ""           # 人群特征
    intervention: str = ""         # 干预措施
    comparison: str = ""           # 对照措施
    outcomes: List[Dict[str, Any]] = field(default_factory=list)  # [{"name":xx, "measure":xx, "effect_size":xx, "ci":xx, "p_value":xx}]
    adverse_events: List[str] = field(default_factory=list)
    follow_up_period: str = ""
    statistical_methods: List[str] = field(default_factory=list)
    key_findings: str = ""
    nursing_sensitive_indicators: List[str] = field(default_factory=list)  # 护理敏感指标

@dataclass
class EvidenceSummary:
    """证据概要表（适配GRADE）"""
    outcome: str
    study_designs: List[str]
    risk_of_bias: RiskLevel
    inconsistency: str       # 不一致性
    indirectness: str        # 间接性
    imprecision: str         # 不精确性
    publication_bias: str    # 发表偏倚
    effect_estimate: str
    number_of_studies: int
    number_of_participants: int
    grade_quality: GRADEQuality
    importance: str          # 关键/重要/不重要

# ================== LLM 接口封装 ==================

class LLMClient:
    """大语言模型客户端，可替换为其他模型"""
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = openai.AsyncOpenAI(api_key=api_key)
        self.model = model

    async def chat(self, system_prompt: str, user_message: str, temperature: float = 0.1) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                response_format={"type": "text"}
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM调用失败: {e}")
            return ""

    async def chat_json(self, system_prompt: str, user_message: str, temperature: float = 0.1) -> Dict:
        """强制返回JSON格式"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt + "\n请严格返回JSON格式，不要包含任何额外说明。"},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"LLM JSON调用失败: {e}")
            return {}

# ================== 数据库检索 Agent ==================

class RetrievalAgent:
    """检索Agent：自动对接PubMed、CNKI等数据库，根据主题词获取文献"""
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.pubmed = PubMed(tool="ICU_Nurse_Evidence_Agent", email="your_email@example.com")
        # 注意：CNKI需通过官方API或合法爬虫，此处用模拟方法，实际部署请替换

    async def search_pubmed(self, query: str, max_results: int = 50) -> List[LiteratureItem]:
        """检索PubMed"""
        results = []
        try:
            raw_results = self.pubmed.query(query, max_results=max_results)
            for article in raw_results:
                lit = LiteratureItem(
                    id=f"pubmed_{article.pubmed_id}",
                    title=article.title,
                    abstract=article.abstract or "",
                    authors=[f"{a.get('lastname', '')} {a.get('firstname', '')}" for a in article.authors] if article.authors else [],
                    journal=article.journal or "",
                    year=int(article.publication_date.year) if article.publication_date else 0,
                    doi=article.doi or "",
                    source_db="pubmed",
                    keywords=[kw.strip() for kw in (article.keywords or [])]
                )
                results.append(lit)
        except Exception as e:
            print(f"PubMed检索出错: {e}")
        return results

    async def search_cnki(self, query: str, max_results: int = 30) -> List[LiteratureItem]:
        """CNKI检索模拟（实际应使用CNKI API或合法爬取）"""
        print(f"[CNKI检索] 主题: {query}, 最大结果数: {max_results}")
        # 模拟返回，实际需解析CNKI页面
        results = []
        # 示例模拟一条数据
        results.append(LiteratureItem(
            id="cnki_example_001",
            title="重症监护室机械通气患者压力性损伤预防的循证护理实践",
            abstract="目的：探讨循证护理在ICU机械通气患者压力性损伤预防中的应用效果...",
            authors=["张丽", "王强"],
            journal="中华护理杂志",
            year=2023,
            source_db="cnki",
            keywords=["机械通气", "压力性损伤", "循证护理"]
        ))
        return results

    async def expand_query(self, topic: str) -> str:
        """利用LLM扩展检索词，生成专业检索式"""
        system = "你是重症护理文献检索专家，请将用户输入的主题扩展为PubMed/CNKI高级检索式，包含MeSH词和自由词，使用布尔运算符。"
        user = f"研究主题：{topic}。请输出检索式，仅输出检索式文本。"
        return await self.llm.chat(system, user, temperature=0.2)

    async def retrieve(self, topics: List[str], databases: List[str] = ["pubmed", "cnki"], max_per_db: int = 30) -> List[LiteratureItem]:
        """多主题多库检索，去重"""
        all_literature = []
        seen_ids = set()
        for topic in topics:
            print(f"正在处理主题: {topic}")
            # 可选：扩展检索式
            expanded_query = await self.expand_query(topic)
            if expanded_query:
                print(f"扩展检索式: {expanded_query}")
                final_query = f"({topic}) OR ({expanded_query})"
            else:
                final_query = topic

            tasks = []
            if "pubmed" in databases:
                tasks.append(self.search_pubmed(final_query, max_per_db))
            if "cnki" in databases:
                tasks.append(self.search_cnki(final_query, max_per_db))

            results_lists = await asyncio.gather(*tasks)
            for lst in results_lists:
                for item in lst:
                    if item.id not in seen_ids:
                        seen_ids.add(item.id)
                        all_literature.append(item)
        return all_literature

# ================== 筛选与质量评价 Agent ==================

class ScreeningAgent:
    """筛选与质量评价Agent：基于PICOS原则长链推理，评估偏倚风险"""
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def check_picos(self, item: LiteratureItem, picos_criteria: Dict[str, str]) -> Tuple[bool, Dict[str, bool]]:
        """判断文献是否符合PICOS"""
        system = """你是重症护理循证研究专家，请根据提供的PICOS标准，判断文献摘要是否符合。
        PICOS各项：P(人群)、I(干预)、C(对照)、O(结局)、S(研究设计)。
        对每一项给出true/false，并返回整体是否符合（所有项都为true才整体true）。
        返回JSON：{"p": bool, "i": bool, "c": bool, "o": bool, "s": bool, "overall": bool}"""
        user_msg = f"PICOS标准：{json.dumps(picos_criteria, ensure_ascii=False)}\n\n文献标题：{item.title}\n摘要：{item.abstract[:2000]}"
        res = await self.llm.chat_json(system, user_msg)
        if not res:
            return False, {}
        overall = res.get("overall", False)
        details = {k: res.get(k, False) for k in ["p","i","c","o","s"]}
        return overall, details

    async def identify_study_design(self, item: LiteratureItem) -> StudyDesign:
        """识别研究设计类型"""
        system = "你是临床研究设计分类专家。请根据摘要判断研究设计类型。仅返回以下之一：RCT, COHORT, CASE_CONTROL, CROSS_SECTIONAL, CASE_SERIES, SYSTEMATIC_REVIEW, META_ANALYSIS, GUIDELINE, OTHER"
        user = f"标题：{item.title}\n摘要：{item.abstract[:1500]}"
        res = await self.llm.chat(system, user, temperature=0.0)
        mapping = {
            "RCT": StudyDesign.RCT,
            "COHORT": StudyDesign.COHORT,
            "CASE_CONTROL": StudyDesign.CASE_CONTROL,
            "CROSS_SECTIONAL": StudyDesign.CROSS_SECTIONAL,
            "CASE_SERIES": StudyDesign.CASE_SERIES,
            "SYSTEMATIC_REVIEW": StudyDesign.SYSTEMATIC_REVIEW,
            "META_ANALYSIS": StudyDesign.META_ANALYSIS,
            "GUIDELINE": StudyDesign.GUIDELINE,
            "OTHER": StudyDesign.OTHER
        }
        return mapping.get(res.strip().upper(), StudyDesign.OTHER)

    async def assess_risk_of_bias(self, item: LiteratureItem, design: StudyDesign) -> Tuple[RiskLevel, Optional[float]]:
        """根据研究设计选择工具评估偏倚风险（长链推理）"""
        system = """你是循证医学方法学专家。请根据研究设计选择相应的偏倚风险评估工具：
        - RCT: Cochrane RoB 2.0，评估随机化、分配隐藏、盲法、结果数据完整性、选择性报告等。
        - 队列/病例对照: NOS量表，评估选择、可比性、暴露/结局。
        - 系统评价/Meta分析: AMSTAR 2或ROBIS。
        - 指南: AGREE II。
        请给出总体偏倚风险等级(LOW/MODERATE/HIGH/UNCLEAR)及总分(如适用，0-10)，返回JSON：{"level": str, "score": float or null}
        若无法判断，返回UNCLEAR。"""
        user = f"研究设计：{design.value}\n标题：{item.title}\n摘要：{item.abstract[:2000]}"
        res = await self.llm.chat_json(system, user)
        level_str = res.get("level", "UNCLEAR").upper()
        level_map = {
            "LOW": RiskLevel.LOW,
            "MODERATE": RiskLevel.MODERATE,
            "HIGH": RiskLevel.HIGH,
            "UNCLEAR": RiskLevel.UNCLEAR
        }
        level = level_map.get(level_str, RiskLevel.UNCLEAR)
        score = res.get("score")
        return level, score

    async def screen_and_evaluate(self, literature: List[LiteratureItem], 
                                 picos_criteria: Dict[str, str]) -> List[ScreeningResult]:
        """批量筛选与质量评价"""
        results = []
        for item in literature:
            print(f"筛选与评价: {item.title[:50]}...")
            # 步骤1: PICOS匹配
            picos_pass, picos_detail = await self.check_picos(item, picos_criteria)
            if not picos_pass:
                results.append(ScreeningResult(
                    item=item, passed=False,
                    picos_match=picos_detail,
                    exclusion_reason=f"不符合PICOS: {picos_detail}"
                ))
                continue

            # 步骤2: 识别研究设计
            design = await self.identify_study_design(item)

            # 步骤3: 偏倚风险评估
            risk_level, score = await self.assess_risk_of_bias(item, design)

            # 构建筛选结果
            results.append(ScreeningResult(
                item=item,
                passed=True,
                study_design=design,
                picos_match=picos_detail,
                risk_bias_level=risk_level,
                jbi_score=score,
                inclusion_reason="PICOS全部匹配"
            ))
        return results

# ================== 数据提取 Agent ==================

class DataExtractionAgent:
    """数据提取Agent：利用LLM结构化解构文献数据"""
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def extract_data(self, item: LiteratureItem, screening: ScreeningResult) -> ExtractedData:
        """从单篇文献提取结构化数据"""
        system = """你是重症护理数据提取专家，请从文献摘要（或全文）中提取以下结构信息，以JSON返回：
        {
            "sample_size": int,
            "population": "研究对象描述",
            "intervention": "干预措施详细描述",
            "comparison": "对照措施详细描述",
            "outcomes": [{"name": "结局指标名", "measure": "测量方式/工具", "effect_size": "效应值(如RR, MD)", "ci": "95%CI", "p_value": "p值"}],
            "adverse_events": ["不良事件列表"],
            "follow_up_period": "随访时长",
            "statistical_methods": ["统计方法"],
            "key_findings": "主要发现总结",
            "nursing_sensitive_indicators": ["涉及的护理敏感指标，如压疮发生率、VAP发生率、非计划拔管率等"]
        }
        如果某字段未提及，返回null或空。"""
        user = f"标题：{item.title}\n摘要：{item.abstract}\n关键词：{', '.join(item.keywords)}"
        res = await self.llm.chat_json(system, user)
        if not res:
            return ExtractedData(literature_id=item.id)

        outcomes = []
        for out in res.get("outcomes", []) or []:
            outcomes.append({
                "name": out.get("name", ""),
                "measure": out.get("measure", ""),
                "effect_size": out.get("effect_size", ""),
                "ci": out.get("ci", ""),
                "p_value": out.get("p_value", "")
            })

        return ExtractedData(
            literature_id=item.id,
            sample_size=res.get("sample_size", 0) or 0,
            population=res.get("population", ""),
            intervention=res.get("intervention", ""),
            comparison=res.get("comparison", ""),
            outcomes=outcomes,
            adverse_events=res.get("adverse_events", []) or [],
            follow_up_period=res.get("follow_up_period", ""),
            statistical_methods=res.get("statistical_methods", []) or [],
            key_findings=res.get("key_findings", ""),
            nursing_sensitive_indicators=res.get("nursing_sensitive_indicators", []) or []
        )

    async def extract_batch(self, screened: List[ScreeningResult]) -> List[ExtractedData]:
        """批量提取"""
        extracted_list = []
        for scr in screened:
            if not scr.passed:
                continue
            print(f"数据提取: {scr.item.title[:50]}...")
            data = await self.extract_data(scr.item, scr)
            extracted_list.append(data)
        return extracted_list

# ================== 汇总 Agent ==================

class SynthesisAgent:
    """汇总Agent：生成结构化证据表格与GRADE证据概要"""
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def build_evidence_table(self, screened: List[ScreeningResult], extracted: List[ExtractedData]) -> str:
        """生成结构化证据表格（Markdown）"""
        # 建立id->extracted映射
        ext_map = {e.literature_id: e for e in extracted}
        table = "| 文献ID | 标题 | 研究设计 | 偏倚风险 | 样本量 | 干预措施 | 结局指标 | 主要发现 |\n"
        table += "|--------|------|----------|----------|--------|----------|----------|----------|\n"
        for scr in screened:
            if not scr.passed:
                continue
            ext = ext_map.get(scr.item.id)
            if ext is None:
                continue
            title_short = scr.item.title[:40] + "..." if len(scr.item.title) > 40 else scr.item.title
            outcomes_str = "; ".join([o["name"] for o in ext.outcomes])
            table += f"| {scr.item.id} | {title_short} | {scr.study_design.value} | {scr.risk_bias_level.value} | {ext.sample_size} | {ext.intervention[:30]}... | {outcomes_str[:50]} | {ext.key_findings[:50]}... |\n"
        return table

    async def generate_grade_profile(self, 
                                   outcome_name: str,
                                   relevant_screened: List[ScreeningResult],
                                   relevant_extracted: List[ExtractedData]) -> EvidenceSummary:
        """针对某一结局指标生成GRADE证据概要"""
        # 汇总基本数据
        designs = list(set([s.study_design.value for s in relevant_screened]))
        risk_levels = [s.risk_bias_level for s in relevant_screened]
        # 取最严重的偏倚风险代表总体
        overall_risk = RiskLevel.LOW
        for r in risk_levels:
            if r == RiskLevel.HIGH:
                overall_risk = RiskLevel.HIGH
                break
            elif r == RiskLevel.MODERATE:
                overall_risk = RiskLevel.MODERATE

        total_participants = sum([e.sample_size for e in relevant_extracted])

        # 利用LLM判断GRADE升降级因素
        system = """你是GRADE方法学专家。请基于提供的研究汇总，针对特定结局指标，评估不一致性、间接性、不精确性、发表偏倚的风险（低/中/高），并给出最终的GRADE质量等级(HIGH/MODERATE/LOW/VERY_LOW)。
        返回JSON：{"inconsistency": "低/中/高及解释", "indirectness": "...", "imprecision": "...", "publication_bias": "...", "grade_quality": "HIGH/MODERATE/LOW/VERY_LOW", "importance": "关键/重要/不重要"}"""
        context = f"结局指标：{outcome_name}\n研究数量：{len(relevant_screened)}\n研究设计：{', '.join(designs)}\n总体偏倚风险：{overall_risk.value}\n总样本量：{total_participants}"
        res = await self.llm.chat_json(system, context)
        grade_quality = GRADEQuality.MODERATE
        if res:
            q = res.get("grade_quality", "MODERATE").upper()
            grade_map = {
                "HIGH": GRADEQuality.HIGH,
                "MODERATE": GRADEQuality.MODERATE,
                "LOW": GRADEQuality.LOW,
                "VERY_LOW": GRADEQuality.VERY_LOW
            }
            grade_quality = grade_map.get(q, GRADEQuality.MODERATE)

        return EvidenceSummary(
            outcome=outcome_name,
            study_designs=designs,
            risk_of_bias=overall_risk,
            inconsistency=res.get("inconsistency", "未评估"),
            indirectness=res.get("indirectness", "未评估"),
            imprecision=res.get("imprecision", "未评估"),
            publication_bias=res.get("publication_bias", "未评估"),
            effect_estimate="见详细分析",
            number_of_studies=len(relevant_screened),
            number_of_participants=total_participants,
            grade_quality=grade_quality,
            importance=res.get("importance", "重要")
        )

    async def synthesize(self, 
                        screened: List[ScreeningResult], 
                        extracted: List[ExtractedData],
                        main_outcomes: List[str]) -> Tuple[str, List[EvidenceSummary]]:
        """综合汇总：返回证据表格和GRADE概要列表"""
        evidence_table = self.build_evidence_table(screened, extracted)

        # 按主要结局指标生成GRADE概要
        grade_summaries = []
        ext_map = {e.literature_id: e for e in extracted}
        for outcome in main_outcomes:
            # 筛选含有该结局的文献
            rel_screened = []
            rel_extracted = []
            for scr in screened:
                if not scr.passed:
                    continue
                ext = ext_map.get(scr.item.id)
                if ext and any(outcome.lower() in o["name"].lower() for o in ext.outcomes):
                    rel_screened.append(scr)
                    rel_extracted.append(ext)
            if rel_screened:
                summary = await self.generate_grade_profile(outcome, rel_screened, rel_extracted)
                grade_summaries.append(summary)

        return evidence_table, grade_summaries

# ================== 主Agent协调器 ==================

class ICUEvidenceAgent:
    """ICU护理科研证据智能分析与提取主Agent"""
    def __init__(self, openai_api_key: str):
        self.llm = LLMClient(openai_api_key)
        self.retriever = RetrievalAgent(self.llm)
        self.screener = ScreeningAgent(self.llm)
        self.extractor = DataExtractionAgent(self.llm)
        self.synthesizer = SynthesisAgent(self.llm)

    async def run_pipeline(self, 
                          research_topic: List[str], 
                          picos: Dict[str, str],
                          main_outcomes: List[str],
                          max_papers: int = 30) -> Dict[str, Any]:
        """
        执行完整证据提取流水线
        :param research_topic: 检索主题词列表，如["机械通气 压力性损伤", "ICU 压疮预测"]
        :param picos: PICOS标准，如 {"P": "ICU患者", "I": "压力性损伤预防措施", "C": "常规护理", "O": "压疮发生率", "S": "RCT或队列研究"}
        :param main_outcomes: 用于GRADE评级的核心结局指标，如["压疮发生率"]
        :param max_papers: 每个主题最大检索量
        :return: 包含文献、筛选、提取、表格、GRADE概要的完整结果字典
        """
        start_time = datetime.now()
        print(f"=== ICU证据Agent启动，研究主题: {research_topic} ===")

        # 1. 检索
        print("步骤1: 文献检索...")
        literature = await self.retriever.retrieve(research_topic, max_per_db=max_papers)
        print(f"检索到 {len(literature)} 篇文献")

        # 2. 筛选与质量评价
        print("步骤2: 筛选与质量评价（基于PICOS长链推理）...")
        screened = await self.screener.screen_and_evaluate(literature, picos)
        passed = [s for s in screened if s.passed]
        print(f"通过筛选: {len(passed)} 篇 (排除 {len(screened)-len(passed)} 篇)")

        # 3. 数据提取
        print("步骤3: 结构化数据提取...")
        extracted = await self.extractor.extract_batch(passed)
        print(f"完成数据提取: {len(extracted)} 篇")

        # 4. 汇总
        print("步骤4: 生成证据表格与GRADE概要...")
        evidence_table, grade_summaries = await self.synthesizer.synthesize(
            screened, extracted, main_outcomes
        )

        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"=== 流水线完成，耗时 {elapsed:.1f} 秒 ===")

        return {
            "total_retrieved": len(literature),
            "total_screened": len(screened),
            "total_included": len(passed),
            "screening_results": screened,
            "extracted_data": extracted,
            "evidence_table_markdown": evidence_table,
            "grade_summaries": grade_summaries,
            "elapsed_seconds": elapsed
        }

    async def learn_guideline(self, guideline_text: str) -> str:
        """持续学习ICU最新指南，辅助发现科研选题"""
        system = "你是重症护理科研选题专家。请从以下指南中分析未满足的证据缺口、潜在研究问题，或者可以应用机器学习/人工智能的创新方向。用中文列出3-5个有潜力的科研选题。"
        response = await self.llm.chat(system, guideline_text)
        return response

    async def suggest_research_topics(self, literature_pool: List[LiteratureItem]) -> List[str]:
        """基于现有文献池，利用LLM提出有潜力的科研选题"""
        titles_abstracts = "\n".join([f"{lit.title[:100]}: {lit.abstract[:200]}" for lit in literature_pool[:20]])
        system = "你是重症护理科研方法论专家。基于以下近期文献，提出2-3个创新且有临床价值的护理科研选题，可包括机器学习预测模型、护理敏感指标挖掘等方向。"
        response = await self.llm.chat(system, titles_abstracts)
        # 简单解析为列表
        topics = [line.strip("-•1234567890. ") for line in response.split("\n") if len(line.strip()) > 10]
        return topics[:5]

# ================== 使用示例 ==================

async def main():
    # 请替换为您的OpenAI API Key
    api_key = "your-openai-api-key"

    agent = ICUEvidenceAgent(api_key)

    # 定义研究主题（示例：机械通气相关压力性损伤和VAP预防）
    topics = [
        "mechanical ventilation pressure injury prevention ICU nursing",
        "ventilator-associated pneumonia oral care chlorhexidine ICU"
    ]

    # 定义PICOS（以压疮预防为例）
    picos_criteria = {
        "P": "ICU机械通气患者",
        "I": "压力性损伤预防措施（如翻身、减压装置、皮肤护理方案）",
        "C": "常规护理或空白对照",
        "O": "压力性损伤发生率、严重程度，或护理敏感指标",
        "S": "RCT、队列研究、系统评价"
    }

    main_outcomes = ["pressure injury incidence", "VAP rate"]

    # 执行流水线（实际环境中取消max_papers限制）
    result = await agent.run_pipeline(
        research_topic=topics,
        picos=picos_criteria,
        main_outcomes=main_outcomes,
        max_papers=10  # 演示用，实际可调大
    )

    # 输出证据表格
    print("\n===== 结构化证据表格 =====")
    print(result["evidence_table_markdown"])

    # 输出GRADE概要
    print("\n===== GRADE证据概要 =====")
    for summary in result["grade_summaries"]:
        print(f"结局: {summary.outcome}, 质量: {summary.grade_quality.value}, 研究数: {summary.number_of_studies}, 参与者: {summary.number_of_participants}")
        print(f"偏倚风险: {summary.risk_of_bias.value}, 不一致性: {summary.inconsistency}, 间接性: {summary.indirectness}, 不精确性: {summary.imprecision}, 发表偏倚: {summary.publication_bias}")

    # 示例：学习最新指南，获取科研选题建议
    guideline_example = """
    2024年国际压力性损伤预防指南指出：ICU患者应每2小时翻身，使用高规格减压床垫，但机器学习预测压疮的最佳时机和个体化方案仍缺乏证据。
    """
    research_ideas = await agent.learn_guideline(guideline_example)
    print("\n===== 科研选题建议 =====")
    print(research_ideas)

# 运行主程序
if __name__ == "__main__":
    asyncio.run(main())