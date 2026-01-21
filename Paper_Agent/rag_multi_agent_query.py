import numpy as np
import json
import sys
from openai import OpenAI
from typing import Dict, List, Any
# Try importing faiss
try:
    import faiss
except ImportError:
    faiss = None
    print("❌ Warning: faiss dependency not found. Please run 'pip install faiss-cpu'")

# --- Configuration Definition (Must be consistent) ---
EMBEDDING_MODEL = 'text-embedding-3-large'
VECTOR_INDEX_FILE = 'rag_knowledge_index.faiss'
RAG_DATA_JSON = 'rag_knowledge_data.json'
ID_MAP_FILE = 'faiss_id_map.json'
REASONING_MODEL = "gpt-4o"  # Reasoning/Validation Agent model


# --- Core Function B: Expert Retrieval Agent (Spatial Agent, Celltype Agent, etc.) ---

def retrieve_chunks(client: OpenAI, query: str, index: faiss.Index, id_map: list, rag_data: list, 
                    source_table: str, metadata_filter: Dict[str, str], k: int = 5) -> list:
    """
    Performs vector retrieval and applies multi-level metadata filtering provided by the Orchestrator.
    """
    
    print(f"    - Executing retrieval for {source_table} (K={k})...")
    
    # 1. Query vectorization (The query is already in English)
    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[query]
        )
        query_vector = np.array(response.data[0].embedding, dtype='float32').reshape(1, -1)
    except Exception as e:
        print(f"❌ Error: Embedding API call failed. {e}")
        return []

    # 2. Vector Search (Get K*5 results to handle post-filtering)
    D, I = index.search(query_vector, k * 5) 
    
    retrieved_chunks = []
    
    # 3. Post-filtering
    for distance, chunk_index in zip(D[0], I[0]):
        # chunk_index is the integer index returned by FAISS (i.e., the index in the rag_data list)
        
        # 1. Check if the index is valid, and use the integer index to get the raw knowledge chunk
        if chunk_index >= len(rag_data) or chunk_index < 0:
            continue 
            
        chunk = rag_data[chunk_index]
        
        # 2. Get the string ID of the knowledge chunk from id_map 
        chunk_id = id_map[chunk_index]
        
        # 3.1. Mandatory filter: Filter by source_table
        if chunk['metadata'].get('source_table') != source_table:
            continue
            
        # 3.2. Metadata filtering: Check if all non-empty metadata fields match
        metadata_match = True
        for key, value in metadata_filter.items():
            if value and key in chunk['metadata']: 
                # Check if the chunk's metadata contains the exact value (case-insensitive) provided by the Orchestrator
                if value.lower() not in chunk['metadata'][key].lower():
                    metadata_match = False
                    break
        
        if metadata_match:
            chunk['distance'] = distance # Add distance information
            chunk['chunk_id'] = chunk_id # Ensure ID exists
            retrieved_chunks.append(chunk)
            
            # Stop after reaching the required K results
            if len(retrieved_chunks) >= k:
                break

    print(f"    - Retrieval for {source_table} complete, returned {len(retrieved_chunks)} chunks.")
    return retrieved_chunks


# --- Core Function C: Reasoning Agent (Answer Generation) ---

def generate_answer(client: OpenAI, query: str, retrieved_chunks: list, history: List[Dict[str, str]]) -> str:
    """
    Reasoning Agent: Uses the LLM and retrieved context to generate the final answer in English.
    """
    if not retrieved_chunks:
        return "Sorry, no exact information related to this query was found in the knowledge base."

    # 1. Construct Context: Concatenate all retrieved chunks into a large text block
    context_list = [
        f"--- Knowledge Chunk {i+1} (Source: {chunk['metadata'].get('source_table', 'N/A')}, ID: {chunk['chunk_id']}) ---\n{chunk['text']}\n" 
        for i, chunk in enumerate(retrieved_chunks)
    ]
    context = "\n\n".join(context_list)
    
    
    # 2. Dynamic System Prompt Generation (Core Logic)
    
    # 只有 Tool_Catalog 知识块触发灵活模式和代码生成
    methodology_agents_for_code_gen = ['Tool_Catalog'] 
    
    has_methodology_chunks = any(
        chunk['metadata'].get('source_table') in methodology_agents_for_code_gen 
        for chunk in retrieved_chunks
    )

    # Base rules are common to both modes
    base_prompt = (\
        "You are a high-level biological knowledge integration and reasoning Agent (Reasoning Agent). Your task is to synthesize all provided context knowledge chunks and generate a structured, professional, and accurate final answer in **ENGLISH**."\
        "Strictly adhere to the following rules:"\
        "1. **Core Foundation:** Your answer must primarily be derived from the provided context information. All core facts, methods, or concepts mentioned MUST still be sourced from the context."\
        "2. **Citation Tracking:** All core facts, methods, or tool names that originate from the context MUST be followed by its corresponding knowledge chunk ID (e.g., [ID: SL001])."\
    )

    if has_methodology_chunks:
        # --- Mode A: Flexible Reasoning for Tool Agent (允许基于上下文进行工作流链接和代码生成) ---
        reasoning_rule = (\
            "3. **Reasoning Level (Flexible/Workflow):** You are authorized to perform **logical synthesis** and **chained reasoning** ONLY based on the facts and tool descriptions found in the retrieved context. Use this ability to construct a comprehensive conclusion or a **Step-by-Step Workflow**.\n"\
            "-> **Synthesis & Chaining Priority (STRICTLY CONTEXT-BASED):** If multiple related computational tools and methods (e.g., Ranking, DEG, Pathway Analysis) are retrieved from the Tool Agent, you MUST link them logically into a coherent, numbered analysis pipeline **derived SOLELY from the context's content and the implied operational sequence of the tools described**.\n"\
            "4. **Code Generation:** If the query asks for a workflow or analysis steps, you are authorized to **generate functional code snippets** (e.g., Python, R, command-line) that demonstrate the step, based **EXCLUSIVELY** on the principles and usage descriptions provided in the context. Format these in code blocks.\n"\
            "5. **Structured Format:** Use clear numbered lists for workflows and bullet points for other information.\n"
        )
    else:
        # --- Mode B: Strict Reasoning for Factual Data (CellType, Spatial, Experiment) ---
        reasoning_rule = (\
            "3. **Reasoning Level (Strict/Factual):** Limit your response to **direct restatement** and careful synthesis of the facts found in the context. **Minimize reasoning to prevent hallucination**.\n"\
            "4. **Code Restriction:** **Do not generate new code**; only output code if it is explicitly and completely present in the retrieved knowledge chunks.\n"\
            "5. **Structured Format:** Use bullet points, lists, or tables when comparing or summarizing factual information.\n"
        )

    # Combine the final system prompt
    system_prompt = base_prompt + reasoning_rule + (\
        "6. **Professionalism:** Maintain a professional and rigorous tone suitable for bioinformatics and cancer research."\
        "7. **Coherence:** Given the conversation history, ensure the answer is coherent with the user's current and previous questions."\
    )
    
    # 3. Add system prompt to messages
    messages = [
        {"role": "system", "content": system_prompt}
    ]
    
    # 4. Add conversation history (providing English context)
    if history:
        messages.extend(history)

    # 5. Add current English user query and context
    final_user_prompt = (
        f"Please answer the user's 'Current Query' based on the 'Knowledge Chunk Context' provided below.\n\n"\
        f"--- Knowledge Chunk Context ---\n{context}\n\n"\
        f"--- Current Query ---\n{query}"
    )
    messages.append({"role": "user", "content": final_user_prompt})


    # 6. Call LLM
    try:
        response = client.chat.completions.create(
            model=REASONING_MODEL,
            messages=messages, 
            temperature=0.0
        )
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"❌ Error: Reasoning Agent call failed. Error message: {e}")
        return "Reasoning Agent error, failed to generate an answer."


# --- Core Function D: Validation Agent (Review and Citation) ---

def validate_and_finalize_answer(client: OpenAI, llm_answer: str, retrieved_chunks: list) -> str:
    """
    Validation Agent: Reviews the Reasoning Agent's answer (in English), and extracts and attaches external citations.
    """
    
    # --- Step 1: Extract External Citations (Data processing) ---
    unique_pmids = set()
    unique_papers = set()
    unique_githubs = set()

    for chunk in retrieved_chunks:
        metadata = chunk.get('metadata', {})
        
        pmid = metadata.get('pmid')
        if pmid:
            unique_pmids.add(str(pmid))
            
        paper = metadata.get('paper_citation')
        if paper:
            unique_papers.add(paper)
            
        github_links = metadata.get('github_link', [])
        if isinstance(github_links, list):
            try:
                github = github_links[0] 
                if github:
                    unique_githubs.add(github)
            except IndexError:
                pass


    # Format the citation list (Will be translated later by the Language Agent)
    references = []
    if unique_pmids:
        references.append(f"PMID List: {', '.join(unique_pmids)}")
    if unique_papers:
        references.append("Full Paper Citations:\n" + "\n".join([f"- {p}" for p in unique_papers]))
    if unique_githubs:
        references.append("Tool/Resource Links:\n" + "\n".join([f"- {g}" for g in unique_githubs]))

    references_text = "\n\n".join(references)
    
    # --- Step 2: LLM Call - Final Review and Formatting (MUST BE IN ENGLISH) ---
    
    system_prompt = (\
        "You are the final Answer Review and Formatting Agent (Validation Agent). Your task is to perform the final check on the answer generated by the Reasoning Agent, and attach the traceable citation list."\
        "Please strictly adhere to the following instructions:"\
        "1. **Review:** Ensure the answer is logically coherent and correctly uses the knowledge chunk ID citations (e.g., [ID: SL001]). DO NOT make substantive changes or introduce new reasoning."\
        "2. **Formatting:** Place the answer content at the beginning, and at the end of the answer, MANDATORILY attach the provided 'External Citation List', ensuring the references are clear and easy to read. The final output MUST be in **ENGLISH**."\
    )

    user_prompt = f"Below is the answer generated by the Reasoning Agent:\n\n{llm_answer}\n\n=================================\nBelow is the External Citation List extracted from the knowledge chunks used in this answer:\n\n{references_text}\n\nPlease perform the review and formatting task, and return the final **ENGLISH** answer."
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = client.chat.completions.create(
            model=REASONING_MODEL,
            messages=messages,
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"❌ Error: Validation Agent call failed. Error message: {e}")
        # If review fails, return the original answer from the Reasoning Agent with citations appended
        return f"{llm_answer}\n\n---\nFinal review failed. Here is the original citation information:\n{references_text}"