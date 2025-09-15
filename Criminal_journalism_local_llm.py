from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from crewai import Crew,Agent,Task,LLM,Process
from crewai.project import CrewBase,agent,crew,task
from crewai_tools import SerperDevTool,ScrapeWebsiteTool
import os
from dotenv import load_dotenv
load_dotenv()
@CrewBase
class Investigative():
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"
    def __init__(self):
        # Configure local LLM (LM Studio)
        self.local_llm = LLM(
            model="openai/local",  # Use OpenAI-compatible endpoint
            base_url="http://localhost:1234/v1",  # LM Studio default URL
            api_key="lm-studio",  # LM Studio doesn't require real API key
            temperature=0.7
        )

    @agent
    def Researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher_agent'],
            verbose=True,
            tools=[SerperDevTool(),ScrapeWebsiteTool()],
            llm = self.local_llm  # Use the local LLM for this agent
        )
    @agent
    def Writer(self)-> Agent:
        return Agent(
            config=self.agents_config['writer_agent'],
            verbose=True,
            llm = self.local_llm  # Use the local LLM for this agent
        )
    @task
    def Research(self) -> Task:
        return Task(
            config=self.tasks_config['task_research'],
            agent=self.Researcher(),
            verbose=True,
            guardrail_max_retries=2
        )
    @task
    def Write(self) -> Task:
        return Task(
            config=self.tasks_config['task_write'],
            agent=self.Writer(),
            context = [self.Research()],
            verbose=True,
            guardrail_max_retries=2
        )
    @crew
    def InvestigativeCrew(self) -> Crew:
        return Crew(
            agents=[self.Researcher(),self.Writer()],
            tasks=[self.Research(),self.Write()],
            verbose=True
        )

if __name__ == "__main__":    
    # Direct execution without API
    journalist = Investigative()
    journalist.InvestigativeCrew().kickoff(inputs = {'case': 'Investigate the T-mobile data breach cyber attack and provide a detailed report on the findings.'})