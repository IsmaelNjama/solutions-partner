import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

router_llm = ChatOpenAI(
    model="zai-org/GLM-5.3-Flash",
    base_url="https://api.tokenfactory.us-north1.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY"),
    temperature=0.0,
    max_tokens=512,
    reasoning_effort="low"
)
