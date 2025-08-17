import abc
import boto3
import math
import numpy as np
import os
import pandas as pd
import random
import torch
import warnings

from datasets import Dataset
from dotenv import load_dotenv
from langchain._api import LangChainDeprecationWarning
from langchain_community.embeddings import BedrockEmbeddings
from sklearn.linear_model import LogisticRegression
import torch.utils
import torch.utils.data
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

def get_embeddings(user_prompt: str):
    client = boto3.client(
        service_name=os.environ.get(key="SERVICE_NAME"),
        region_name=os.environ.get(key="REGION_NAME"),
        aws_access_key_id=os.environ.get(key="AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get(key="AWS_SECRET_ACCESS_KEY")
    )
    amazon_embedding = BedrockEmbeddings(client=client)

    batch_size = 2000
    prompt = user_prompt[:batch_size]
    response = amazon_embedding.embed_query(text=prompt)
    embedding = torch.tensor(data=response)
    embedding = embedding.numpy()

    return embedding

def no_parallel(cls):
    cls.NO_PARALLEL = True
    return cls

class Router(abc.ABC):
    NO_PARALLEL = False

    @abc.abstractmethod
    def calculate_strong_win_rate(self, prompt: str, threshold: float):
        pass

    def route(self, prompt: str, threshold: float):
        model_name, win_rate = self.calculate_strong_win_rate(prompt=prompt, threshold=threshold)
        return model_name
    
@no_parallel
class BERTRouter(Router):
    def __init__(self, checkpoint_path: str="./model", num_labels: int=None):
        self.category_model = {
            'undergraduate level knowledge': 'gpt-4o',
            'graduate level reasoning': 'claude-35-sonnet',
            'grade school math': 'claude-3-haiku',
            'math problem-solving': 'gpt-4o',
            'multilingual math': 'claude-35-sonnet',
            'code': 'claude-35-sonnet',
            'reasoning over text': 'gpt-4o',
            'mixed evaluations': 'gpt-4o',
            'knowledge Q&A': 'gpt-35-turbo',
            'common knowledge': 'gpt-35-turbo'
        }
        self.category_label = {
            'undergraduate level knowledge': 0,
            'common knowledge': 1,
            'reasoning over text': 2,
            'graduate level reasoning': 3,
            'grade school math': 4,
            'code': 5,
            'math problem-solving': 6,
            'knowledge Q&A': 7
        }
        num_labels = len(list(self.category_label.keys()))
        self.model = AutoModelForSequenceClassification.from_pretrained(pretrained_model_name_or_path=checkpoint_path, num_labels=num_labels)
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path="google-bert/bert-base-cased")

    def calculate_strong_win_rate(self, prompt, threshold):
        input_loader = self.create_text_to_dataset(text=prompt)
        for batch in input_loader:
            batch = {k: v.to("cpu") for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)

        result_label = list(self.category_label.keys())[predictions.cpu().numpy()[0]]
        return self.category_model[result_label], logits.numpy()[0][predictions.cpu().numpy()[0]]
    
    def create_text_to_dataset(self, text: str):
        dataset = [
            {
                "text": text
            }
        ]
        dataset = Dataset.from_list(dataset)
        tokenized_dataset = dataset.map(self.tokenize_dataset, batched=True)
        tokenized_dataset = tokenized_dataset.remove_columns(["text"])
        tokenized_dataset.set_format("torch")
        data_loader = torch.utils.data.DataLoader(tokenized_dataset, batch_size=1)
        return data_loader

    def tokenize_dataset(self, prompt):
        return self.tokenizer(text=prompt["text"], return_tensors="pt", padding="max_length", truncation=True, add_special_tokens=True)

class SWRankingRouter(Router):
    def __init__(self):
        self.embedding = np.load(file="./embedding/embeddings.npy")
        self.mmlu_dataset = pd.read_csv("./data/golden_label.csv", sep=";")

    def calculate_strong_win_rate(self, prompt, threshold):
        user_embedding = get_embeddings(user_prompt=prompt)
        similarities = self.get_similarities(user_embedding=user_embedding)
        weights = self.get_weights(similarities=similarities)
        bt_coef = self.get_bt_coefficients(weights=weights)

        strong_amazon_coef = bt_coef[bt_coef["model"] == "claude-35-sonnet"]["bt_coef"].values[0]
        strong_azure_coef = bt_coef[bt_coef["model"] == "gpt-4o"]["bt_coef"].values[0]
        weak_amazon_coef = bt_coef[bt_coef["model"] == "claude-3-haiku"]["bt_coef"].values[0]
        weak_azure_coef = bt_coef[bt_coef["model"] == "gpt-35-turbo"]["bt_coef"].values[0]

        win_strong_probability = 1 / (1 + np.exp(strong_amazon_coef-strong_azure_coef))
        win_weak_probability = 1 / (1 + np.exp(weak_azure_coef-weak_amazon_coef))

        strong_model = "claude-35-sonnet" if win_strong_probability > threshold else "gpt-4o"
        weak_model = "gpt-35-turbo" if win_weak_probability > threshold else "claude-3-haiku"
        
        strong_coef = bt_coef[bt_coef["model"] == strong_model]["bt_coef"].values[0]
        weak_coef = bt_coef[bt_coef["model"] == weak_model]["bt_coef"].values[0]
        win_probability = 1 / (1 + np.exp(strong_coef-weak_coef))
        win_model = strong_model if win_probability > threshold else weak_model

        return win_model, win_probability
    
    def get_bt_coefficients(self, weights: np.array):
        models = pd.concat([self.mmlu_dataset["winner_strong_model_name"], self.mmlu_dataset["winner_weak_model_name"]]).unique()
        models = pd.Series(data=np.arange(len(models)), index=models)
        
        battle_df = pd.concat([self.mmlu_dataset, self.mmlu_dataset], ignore_index=True)
        p = len(models.index)
        n = battle_df.shape[0]

        X = np.zeros([n, p])
        X[np.arange(n), models[battle_df["winner_strong_model_name"]]] = +math.log(10)
        X[np.arange(n), models[battle_df["winner_weak_model_name"]]] = -math.log(10)

        Y = np.zeros(n)
        for model_name in self.mmlu_dataset["winner_strong_model_name"].values:
            Y[(battle_df["winner_model_name"] == model_name)] = 1.
        
        idx_tie = (battle_df["winner_tie"] == 1)
        idx_tie[len(idx_tie) // 2:] = False
        Y[idx_tie] = 1.

        lr = LogisticRegression(fit_intercept=False, penalty=None)
        lr.fit(X, Y, sample_weight=weights)

        bt_coef = pd.DataFrame({"model": models.index.to_list(), "bt_coef": lr.coef_[0]})
        
        return bt_coef

    def get_similarities(self, user_embedding: np.array):
        a = np.dot(a=self.embedding, b=user_embedding.T).T[0]
        b = np.linalg.norm(x=user_embedding) * np.linalg.norm(x=self.embedding, axis=1)
        max_similarities = max(a/b)
        similarities = a / (b*max_similarities)

        return similarities
    
    def get_weights(self, similarities: np.array):
        return 10 ** (1+similarities)

@no_parallel
class RandomRouter(Router):
    def calculate_strong_win_rate(self, prompt, threshold):
        del prompt
        del threshold
        models = ["claude-35-sonnet", "gpt-4o", "gpt-35-turbo", "claude-3-haiku"]
        rand_number = random.randint(a=0, b=len(models)-1)
        return models[rand_number], random.uniform(a=0, b=1)