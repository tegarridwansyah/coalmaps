from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.docstore.document import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.tools.retriever import create_retriever_tool
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader, UnstructuredExcelLoader
from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import AzureChatOpenAI
from langchain_unstructured import UnstructuredLoader
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from rroute_llm.controller import Controller
from urllib.parse import urlparse

import boto3
import json
import os
import pandas as pd
import re
import requests
import time
import warnings
load_dotenv()
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")
warnings.filterwarnings("ignore", category=DeprecationWarning)

os.environ["AZURE_API_KEY"] = os.environ["AZURE_OPENAI_API_KEY"]
os.environ["AZURE_API_BASE"] = os.environ["AZURE_OPENAI_ENDPOINT"]
os.environ["AZURE_API_VERSION"] = os.environ["OPENAI_API_VERSION"]
os.environ['AZURE_API_TYPE'] = os.environ["OPENAI_API_TYPE"]
client_route = Controller(router="random", threshold=0.5)

class Coalmaps(BaseModel):
    """Respond to the user with this"""
    company: str = Field(..., description="Company name")
    coal_production: float = Field(..., description="Toal coal production in million tons measurement")
    overburden: float = Field(..., description="Overburden removal in million bcm measurement")
    reserves: float = Field(..., description="Total reserves (total coal) in million tons measurement")
    striping_ratio: float = Field(..., description="Coal striping ratio")
    plan_coal_production_next_year: float = Field(..., description="Planned coal production next year in million tons measurement")
    file_url: str = Field(..., description="Url or path file")
    evidence: str = Field(..., description="Text on pdf file or webpage")

class AgentState(MessagesState):
    """Final structured response from the agent"""
    final_response: Coalmaps

def chunker(documents):
    embedding = get_embedding_model()
    text_splitter = SemanticChunker(embeddings=embedding)
    documents = text_splitter.create_documents([d.page_content for d in documents])
    documents = [d for d in documents if len(d.page_content) > 0]
    semantic_chunk_vectorstore = FAISS.from_documents(documents=documents, embedding=embedding)
    semantic_chunk_retriever = semantic_chunk_vectorstore.as_retriever(search_kwargs={"k": 1})
    retrieve_tool = create_retriever_tool(
        retriever=semantic_chunk_retriever,
        name="extract_information",
        description="""
            Extract the following information related to coal production from the report. If any value is missing or cannot be found in the report, replace the value with 0.
            1. Coal Production: The total coal production value for the current year.
            2. Overburden: The total overburden volume for the current year.
            3. Total Coal Reserves: The total coal reserves (all reserves of coal available).
            4. Stripping Ratio: If an explicit stripping ratio is not mentioned in the report, calculate it as overburden divided by coal production.
            5. Next Year’s Coal Production Plan: The planned or projected coal production value for the following year.
        """
    )
    return retrieve_tool

def get_embedding_model() -> BedrockEmbeddings:
    client = boto3.client(
        service_name=os.environ["SERVICE_NAME"],
        region_name=os.environ["REGION_NAME"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"]
    )
    embedding = BedrockEmbeddings(client=client, model_id=os.environ["EMBEDDINGS_MODEL_NAME"])
    return embedding

def get_llm(llm_name: str):
    if "gpt-35-turbo" in llm_name:
        return AzureChatOpenAI(model="gpt-35-turbo", temperature=0)
    else:
        return AzureChatOpenAI(model="gpt-40", temperature=0)

def load_pdf(path_or_url: str):
    loader = PyPDFLoader(file_path=path_or_url)
    docs = loader.load()
    return docs

def reranker(documents, company: str):
    retriever = BM25Retriever.from_documents(documents=documents)
    model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    compressor = CrossEncoderReranker(model=model, top_n=5)
    compression_retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=retriever)
    compression_docs = compression_retriever.invoke(f"""
        Provide the following information for {company} in 2023 from the report:
        1. Coal Production: The total coal production value for 2023.
        2. Overburden: The total volume of overburden removed in 2023.
        3. Total Coal Reserves: The total reserves of coal available as of 2023.
        4. Stripping Ratio: If an explicit stripping ratio is provided, use it. Otherwise, calculate it as overburden divided by coal production.
        5. Next Year’s Coal Production Plan: The planned or projected coal production for 2024.
    """)
    return compression_docs

def route_llm(content: str):
    content = content.replace("\n", " ")
    content = content.replace("\t", " ").lstrip().rstrip()
    content = re.sub(r'[^a-zA-Z0-9 ]', '', content)
    content = re.sub(' +', ' ', content)
    _, model_name = client_route.completion(message=content)
    return get_llm(llm_name=model_name), model_name

@tool
def get_pdf_url(url: str):
    """Use this to find pdf url from given webpage"""
    if url.endswith(".pdf"):
        return url.replace(" ", "%20")
    req = requests.get(url=url)
    soup = BeautifulSoup(req.text, "lxml")
    o = urlparse(url=url)
        
    paging = soup.find_all("a",)
    for x in paging:
        pdf_link = x.get("href")
        if pdf_link is None:
            continue
        if ("2023" in pdf_link or "23" in pdf_link) and pdf_link.endswith(".pdf"):
            break

    if not pdf_link.startswith("http"):
        if pdf_link[0] != "/":
            pdf_link = "/" + pdf_link
        pdf_link = o.scheme + "://" + o.netloc + pdf_link
        
    return pdf_link.replace(" ", "%20")

@tool
def get_coalmaps(pdf_url: str, company: str):
    """Use this to find coal production, overburden, reserves (total coal), striping ratio, and next year plan coal production"""
    split = company.split(" ")
    initial = ""
    for word in split:
        initial = initial + word[0]
    company = company + " (" + initial + ")"
    docs = load_pdf(path_or_url=pdf_url)
    compression_doc = reranker(documents=docs, company=company)
    retrieve_tool = chunker(documents=compression_doc)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are very powerful assistant, but don't know current events",
            ),
            ("user", "{input}"), 
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ]
    )

    msg_input = f"""
        Provide the following information for {company} in 2023 from the report:
        1. Coal Production: The total coal production value for 2023.
        2. Overburden: The total volume of overburden removed in 2023.
        3. Total Coal Reserves: The total reserves of coal available as of 2023.
        4. Stripping Ratio: If an explicit stripping ratio is provided, use it. Otherwise, calculate it as overburden divided by coal production.
        5. Next Year’s Coal Production Plan: The planned or projected coal production for 2024.                        
    """
    llm, _ = route_llm(content=msg_input)
    agent = create_tool_calling_agent(llm=llm, tools=[retrieve_tool], prompt=prompt)
    agent_executer = AgentExecutor(agent=agent, tools=[retrieve_tool])
    result = agent_executer.invoke({"input": msg_input})
    source_documents = ". ".join([d.page_content for d in compression_doc[:5]])
    result["output"] = result["output"] + ", USE THIS AS evidence: " + source_documents
    return result["output"]

@tool
def get_information_on_internet(company: str):
    """Use this to find and extract information on the internet"""
    split = company.split(" ")
    initial = ""
    for word in split:
        initial = initial + word[0]
    company = company + " (" + initial + ")"
    message = f"{company} coal production in 2023"
    url = "https://www.google.com/search?q=" + message
    req = requests.get(url=url)
    soup = BeautifulSoup(req.content, "html.parser")

    # Get all the webpages
    webpages = []
    paging = soup.find_all("a",)
    for x in paging:
        if x.get("href").startswith("/url?q="):
            weblink = x.get("href")[7:].split("&")[0]
            if (weblink.startswith("https://") or weblink.startswith("http://")) and "google" not in weblink:
                webpages.append(x.get("href")[7:].split("&")[0])

    # Extract all information from each webpage
    informations = []
    headers = { 'User-Agent': 'Mozilla/5.0 (Windows NT 6.0; WOW64; rv:24.0) Gecko/20100101 Firefox/24.0' }
    for url2 in webpages:
        if url2.endswith(".pdf"):
            try:
                informations.extend(load_pdf(path_or_url=url2))
            except:
                try:
                    loader = UnstructuredLoader(file_path=url2)
                    docs = loader.load()
                    informations.extend(docs)
                except FileNotFoundError:
                    continue
        elif url2.endswith(".xlsx"):
            loader = UnstructuredExcelLoader(file_path=url2)
            docs = loader.load()
            informations.extend(docs)
        else:
            while True:
                try:
                    req2 = requests.get(url=url2, headers=headers)
                    break
                except ConnectionError:
                    continue
            soup2 = BeautifulSoup(req2.content, "html.parser")
            paging2 = soup2.findAll("div")

            information = ""
            for page in paging2:
                information = information + " " + page.text
            information = f"""{information}"""
            information = information.replace("\n", " ")
            information = information.replace("\t", " ").lstrip().rstrip()
            information = re.sub(r'[^a-zA-Z0-9 ]', '', information)
            information = re.sub(' +', ' ', information)
            if len(information) > 0:
                informations.append(Document(page_content=information[:35000], metadata={"source": "local"}))
            else:
                return "No information about coal production, overburden, reserves (total coal), striping ratio, and plan coal production next year at {company} in 2023."

    compression_docs = reranker(documents=informations, company=company)  
    retrieve_tool = chunker(documents=compression_docs)
    tools = [retrieve_tool]
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are very powerful assistant, but don't know current events",
            ),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ]
    )
    msg_input = f"""
        Provide the following information for {company} in 2023 from the report:
        1. Coal Production: The total coal production value for 2023.
        2. Overburden: The total volume of overburden removed in 2023.
        3. Total Coal Reserves: The total reserves of coal available as of 2023.
        4. Stripping Ratio: If an explicit stripping ratio is provided, use it. Otherwise, calculate it as overburden divided by coal production.
        5. Next Year’s Coal Production Plan: The planned or projected coal production for 2024.                        
    """
    llm, _ = route_llm(content=msg_input)
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    agent_executer = AgentExecutor(agent=agent, tools=tools, verbose=True)
    result = agent_executer.invoke({"input": msg_input})
    source_documents = ". ".join([d.page_content for d in compression_docs[:5]])
    result["output"] = result["output"] + ", USE THIS AS evidence: " + source_documents
    return result["output"]

def call_model(state: AgentState):
    tools = [get_pdf_url, get_information_on_internet, get_coalmaps, Coalmaps]
    llm, model_name = route_llm(content=state["messages"][0].content)
    llm_with_tools = llm.bind_tools(tools, tool_choice="auto")
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response], "model_name": [model_name]}

def respond(state: AgentState):
    response = Coalmaps(**state["messages"][-1].tool_calls[0]["args"]).model_dump_json()
    return {"final_response": response}

def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if (
        len(last_message.tool_calls) == 1
        and last_message.tool_calls[0]["name"] == "Coalmaps"
    ):
        return "respond"
    else:
        return "continue"

def main():
    tools = [get_pdf_url, get_information_on_internet, get_coalmaps, Coalmaps]
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("respond", respond)
    workflow.add_node("tools", ToolNode(tools))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "respond": "respond",
        },
    )

    workflow.add_edge("tools", "agent")
    workflow.add_edge("respond", END)
    graph = workflow.compile()

    data = pd.read_excel(io="./data/data source.xlsx")
    for idx, row in data.iterrows():
        concession = row["Concession"]
        if os.path.exists(path=f"./output/json/{concession}.json"):
            continue
        annual_report_url = row["Url"]
        if annual_report_url == "":
            prompt_message = f"""
                                    1. Internet Search:
                                        - Begin by searching for the “Coal Production 2023” for {concession} on the internet.
                                        - Retrieve all relevant webpages that contain or link to the annual report.
                                    2. Extract Required Information:
                                        - From the webpages and documents found, extract the following information specifically for {concession}:
                                            - Coal Production for the year 2023.
                                            - Overburden removed in 2023.
                                            - Total Coal Reserves as of 2023.
                                            - Stripping Ratio: If explicitly stated, use the value provided. If not available, calculate it as overburden divided by coal production.
                                            - Next Year’s Coal Production Plan (i.e., the projected coal production for 2024).
                                    3. Handling Missing Information:
                                        - If any of the above information is not available on the pages you find, note the missing values as zero (0).
                                        - Ensure that only reliable sources are used, such as official company reports or trustworthy financial websites.
                                """
        else:
            prompt_message = f"""
                                1. Check the PDF URL:
                                    - If the provided pdf_url already ends with .pdf, open and read the PDF directly.
                                    - Otherwise, navigate to {annual_report_url}, locate the PDF URL for the document, then open and read it.
                                2. Extract Required Information from PDF:
                                    - From the PDF, find and extract the following information for {concession}:
                                        - Coal Production for the year 2023.
                                        - Overburden removed in 2023.
                                        - Total Coal Reserves as of 2023.
                                        - Stripping Ratio: If explicitly stated in the report, use it. If not provided, calculate it as overburden divided by coal production.
                                        - Next Year’s Coal Production Plan (i.e., the planned or projected coal production for 2024).
                                3. Handling Missing Values:
                                    - If any of the above information is missing or has a value of zero in the PDF:
                                        - Search the internet for additional information by looking for the “2023 Coal Production” of {concession} to locate any remaining details.
                                    - If the required information is still unavailable on the internet, retain the zero values for the missing information.
                                4. Additional Notes:
                                    - Ensure that all extracted or calculated values are returned as numerical values without any additional symbols, units, or formatting (e.g., “500000” instead of “500,000 tons”).
                                    - If stripping ratio needs to be calculated, use the formula: overburden / coal_production.
                                    - Clearly handle missing information by checking both the PDF and internet sources, but if the data cannot be located, it is acceptable to keep the value as 0.
                            """
        start_time = time.time()
        try:
            answer = graph.invoke(
                input={
                    "messages": [
                        (
                            "human", 
                            prompt_message
                        )
                    ]
                }, debug=True
            )["final_response"]
        except GraphRecursionError:
            answer = json.dumps({
                "company": concession,
                "coal_production":0.0,
                "overburden":0.0,
                "reserves":0.0,
                "striping_ratio":0.0,
                "plan_coal_production_next_year":0.0,
                "pdf_url": "Not found" ,
                "evidence": "Not found"
            })
        
        dict_answer = json.loads(answer)
        data = pd.DataFrame(dict_answer, index=[0])
        data.to_json(f"./output/json/{dict_answer['company']}.json", orient="records", indent=2)
        print(f"=== {concession} done ({round(time.time() - start_time, 2)}s) ===")
        break
    """
    data = pd.DataFrame()
    path_to_json = "./output/json"
    json_files = [pos_json for pos_json in os.listdir(path=path_to_json) if pos_json.endswith(".json")]
    for fname in json_files:
        new_data = pd.read_json(path_or_buf=f'{path_to_json}/{fname}')
        data = pd.concat([data, new_data], ignore_index=True, axis=0)
    data.to_csv("./output/coalmaps.csv", index=False, sep=";")"""

if __name__ == "__main__":
    main()