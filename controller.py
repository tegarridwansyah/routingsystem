import boto3
import os
import warnings

from dotenv import load_dotenv
from langchain._api import LangChainDeprecationWarning
from langchain.schema import HumanMessage
from langchain_community.chat_models import AzureChatOpenAI, BedrockChat
from router import BERTRouter, RandomRouter, SWRankingRouter
from types import SimpleNamespace

load_dotenv()
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

def response_amazon(prompt: str, model_name: str) -> str:
    model_kwargs = {
        "max_tokens": 4096,
        "temperature": 0,
        "top_k": 1,
        "top_p": 0,
        "stop_sequences": ["\n\nHuman:"]
    }
    client = boto3.client(
        service_name=os.environ.get(key="SERVICE_NAME"),
        region_name=os.environ.get(key="REGION_NAME"),
        aws_access_key_id=os.environ.get(key="AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get(key="AWS_SECRET_ACCESS_KEY")
    )

    if model_name == "claude-3-haiku":
        amazon_model_id = os.environ.get(key="WEAK_AMAZON_MODEL")
    elif model_name == "claude-35-sonnet":
        amazon_model_id = os.environ.get(key="STRONG_AMAZON_MODEL")
    else:
        raise "model_name only available 'claude-3-haiku' and 'claude-35-sonnet'"
    
    llm = BedrockChat(
        model_id=amazon_model_id,
        model_kwargs=model_kwargs,
        client=client
    )

    result = llm(messages=[HumanMessage(content=prompt)])
    return result.content

def response_azure(prompt: str, model_name: str) -> str:
    if model_name == "gpt-35-turbo":
        azure_deployment_name = os.environ.get(key="WEAK_OPENAI_MODEL")
    elif model_name == "gpt-4o":
        azure_deployment_name = os.environ.get(key="STRONG_OPENAI_MODEL")
    else:
        raise "model_name only available 'gpt-35-turbo' and 'gpt-4o'"
    
    llm = AzureChatOpenAI(
        azure_endpoint=os.environ.get(key="AZURE_OPENAI_ENDPOINT"),
        deployment_name=azure_deployment_name,
        openai_api_version=os.environ.get(key="OPENAI_API_VERSION"),
        openai_api_key=os.environ.get(key="AZURE_OPENAI_API_KEY"),
        temperature=0.
    )
    result = llm(messages=[HumanMessage(content=prompt)])
    return result.content

class Controller:
    def __init__(self, router: str, threshold: float):
        if router == "sw_ranking":
            self.router = SWRankingRouter()
        elif router == "random":
            self.router = RandomRouter()
        elif router == "bert":
            self.router = BERTRouter()
        else:
            raise f" Router {router} doesn't exist. Only 'bert', 'sw_ranking', and 'random' routers are available"
        
        self.threshold = threshold

    def completion(self, message: str):
        model_name = self.router.route(prompt=message, threshold=self.threshold)
        if (model_name == "claude-35-sonnet") or (model_name == "claude-3-haiku"):
            response = response_amazon(prompt=message, model_name=model_name)
        elif (model_name == "gpt-4o") or (model_name == "gpt-35-turbo"):
            response = response_azure(prompt=message, model_name=model_name)
        else:
            raise f"{model_name} does not exist"
        print(f"[{model_name}]")
        return response