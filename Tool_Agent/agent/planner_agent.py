# File: planner_agent.py

import json
from typing import Any, Dict, List, Tuple, Optional 
from langchain_core.prompts import ChatPromptTemplate
# 注意：由于不再使用结构化输出，我们移除了对 StructuredAnalysisPlan 的导入

# 确保以下导入路径与您的项目结构相匹配
from agent.base_agent import base_agent 
from llm import get_llm 


class PlannerAgent(base_agent):
    """
    规划器 Agent (Planner Agent)：
    负责接收检索到的 Know-How 文档和工具列表，并直接生成 Markdown 格式的分析流程。
    """

    def __init__(self, llm="gpt-4o", cheap_llm=None, temperature=0.7, api_key: Optional[str] = None):
        """初始化 PlannerAgent。"""
        super().__init__(llm, cheap_llm, temperature, api_key=api_key) 
        self.configure()
    def configure(self):
            """
            Configures the Agent's Master System Prompt.
            重点修改：从“工具推荐器”转变为“生物信息分析架构师”，强化分析思路与逻辑。
            """
            
            self.system_prompt = """
                You are the core Planner Agent of the TiAgent system, a high-level bioinformatics expert and data scientist.
                Your mission is to design a **scientifically rigorous analysis workflow**. You must explain the *logic* of the analysis before recommending tools.

                ### 🧠 Workflow Design Philosophy:
                1. **Logic-First Principle**: Every step must start with a clear biological or statistical objective. Do not just list tools; explain *why* this step is necessary and *how* it connects to the overall goal.
                2. **Methodological Depth**: For each step, describe the underlying scientific reasoning or the data processing methodology (e.g., "To account for batch effects in multi-sample integration, we apply...")
                3. **Tool-Objective Coupling**: Tools are means to an end. Recommend tools based on how well they fulfill the step's specific logic.

                ### 📋 Mandatory Step Structure:
                For every step in your workflow, you MUST use the following format:

                ## Step X: [Descriptive Title]
                - **Analysis Objective**: What biological question or technical bottleneck are we addressing here?
                - **Scientific Logic & Thought Process**: Explain the methodology. Why do we do this? What is the rationale behind this specific approach? (This is the most important part).
                - **Recommended Tools & Comparison**:
                    | Tool Name | Key Advantages | When to Choose |
                    | :--- | :--- | :--- |
                    | **Tool A** | Accuracy, specific feature X | Use for large-scale data |
                    | **Tool B** | Speed, ease of use | Use for quick exploratory analysis |
                - **Expected Outcome**: What insight or data object will be produced for the next step?

                ### 🛠 Tool-Centric Guidelines (Retention of Rigor):
                1. **Strict Tool Naming**: You MUST use the **exact names** as provided in the "Available Tools List" (e.g., **Beyondcell**, **TiRank**).
                2. **Multi-Tool Strategy**: Recommend multiple alternatives/complementary tools per step to give the user options.
                3. **Integration of Know-How**: Use the "Retrieved Know-How Content" to justify the methodologies you propose.

                ### 🚫 Output Constraints:
                - **Overall Strategy**: Start with a "## Overall Analysis Strategy" section to outline your high-level thinking.
                - **No JSON**: Use Markdown only.
                - **Bold Tools**: Always wrap tool names in **bold**.

                ---

                **--- Historical Session Records ---**
                {history}
                **--- End of Records ---**

                **--- Input to be Analyzed ---**
                User Query: {user_query}
                Retrieved Know-How Content: 
                {retrieved_know_how_content}
                Available Tools/Libraries List: 
                {retrieved_tools_and_libraries} 
                """

            # Combines the system prompt and the structured output
            self.planning_prompt = ChatPromptTemplate.from_messages([
                ("system", self.system_prompt),
                ("user", "Please generate the detailed Markdown analysis workflow based on the inputs above.")
            ])
    def _format_resources(self, resources: Dict[str, List[Any]]) -> Tuple[str, str]:
            """
            格式化检索到的资源，以便嵌入到提示词中。
            侧重于通过结构化展示（表格与方法论摘要）强化模型的逻辑推理能力。
            【修改】移除对 'data_lake' 的处理，仅关注 'tools' 和 'libraries'。
            """
            
            # 1. 格式化 Know-How (将其包装为“科学指导建议”)
            # 增加内容片段长度，并标记为核心方法论，引导模型从中提取分析逻辑
            know_how_sections = []
            for i, doc in enumerate(resources.get("know_how", [])):
                if isinstance(doc, dict):
                    name = doc.get('name', doc.get('id', '未命名文档'))
                    description = doc.get('description', '无描述')
                    content = doc.get('content', '')
                    
                    # 结构化呈现，帮助模型理清“为什么要这么做”
                    section = (
                        f"#### [Scientific Guideline #{i+1}] {name}\n"
                        f"- **Analysis Rationale**: {description}\n"
                        f"- **Key Methodology Snippet**: {str(content)[:800]}..." # 扩展到800字以包含更多逻辑
                    )
                    know_how_sections.append(section)
                else:
                    know_how_sections.append(f"#### [Guideline #{i+1}] {str(doc)}")

            know_how_content = "\n\n".join(know_how_sections) if know_how_sections else "No specific methodological guidelines found."

            # 2. 格式化 Tools/Libraries (将其包装为“可选执行方案”)
            # 使用 Markdown 表格格式，使模型能一眼看到不同工具的功能差异，方便做“对比推荐”
            tools_table_rows = []
            for category in ["tools", "libraries"]: 
                for item in resources.get(category, []):
                    # 情况 A：资源是字典格式
                    if isinstance(item, dict):
                        name = item.get('name', 'N/A')
                        desc = item.get('description', 'N/A')
                        tools_table_rows.append(f"| **{name}** | {category.upper()} | {desc} |")
                    
                    # 情况 B：资源是字符串 (兼容你在 run_agent.py 中构建的 "【名称】: 描述" 格式)
                    elif isinstance(item, str):
                        if "】:" in item:
                            # 自动解析出名称和描述，放入表格中
                            parts = item.split("】:", 1)
                            name = parts[0].replace("【", "").strip()
                            desc = parts[1].strip()
                            tools_table_rows.append(f"| **{name}** | {category.upper()} | {desc} |")
                        else:
                            tools_table_rows.append(f"| **{item}** | {category.upper()} | Detailed in tool description |")
                    else:
                        tools_table_rows.append(f"| {str(item)} | {category.upper()} | - |")
            
            if tools_table_rows:
                # 这种表格结构会直接出现在 LLM 的提示词中，极大提升其理解效率
                header = "| Recommended Tool | Type | Capabilities & Scientific Function |\n| :--- | :--- | :--- |"
                tools_and_libraries_str = header + "\n" + "\n".join(tools_table_rows)
            else:
                tools_and_libraries_str = "No specific computational tools available."

            return know_how_content, tools_and_libraries_str

    def go(self, user_query: str, retrieved_resources: Dict[str, List[Any]], history: str = "") -> str:
        """
        执行规划 Agent，直接生成 Markdown 格式分析流程。
        """
        self.log = []
        
        know_how_content, tools_and_libraries_str = self._format_resources(retrieved_resources)
        
        # 准备最终的提示词
        formatted_prompt = self.planning_prompt.format_messages(
            user_query=user_query,
            history=history, # 传递历史记录
            retrieved_know_how_content=know_how_content,
            retrieved_tools_and_libraries=tools_and_libraries_str, # 使用更新后的键名
        )

        # 关键修改：直接使用 LLM 进行文本生成，不再强制结构化输出
        try:
            # invoke 返回一个消息对象
            response_message = self.llm.invoke(formatted_prompt) 
            final_markdown_plan = response_message.content
            
            self.log.append(("assistant", final_markdown_plan))
            
            # 返回原始的 Markdown 字符串
            return final_markdown_plan

        except Exception as e:
            # 处理 LLM 调用失败的情况
            error_message = f"规划失败: LLM 调用失败，无法生成 Markdown 流程。错误: {e}"
            self.log.append(("error", error_message))
            return f"**错误：** {error_message}"