from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from crewai import Crew,Agent,Task,LLM,Process
from crewai.project import CrewBase,agent,crew,task
from crewai_tools import SerperDevTool,ScrapeWebsiteTool
import os
from dotenv import load_dotenv
load_dotenv()
#
#app = FastAPI(title="Criminal Journalism CrewAI API")
#class CaseInput(BaseModel):
#    case: str
@CrewBase
class Investigative():
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def Researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher_agent'],
            verbose=True,
            tools=[SerperDevTool(),ScrapeWebsiteTool()],
        )
    @agent
    def Writer(self)-> Agent:
        return Agent(
            config=self.agents_config['writer_agent'],
            verbose=True,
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
'''#API Models
journalist = Investigative()
@app.get("/")
def root():
    return {"message": "Criminal Journalism Investigation API"}

@app.post("/investigate")
def investigate_case(request: CaseInput):
    if not request.case:
        raise HTTPException(status_code=400, detail="Case cannot be empty")
    
    try:
        result = journalist.InvestigativeCrew().kickoff(inputs={'case': request.case})
        return {"case": request.case, "result": str(result)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
    '''
if __name__ == "__main__":    
    journalist = Investigative()
    journalist.InvestigativeCrew().kickoff(inputs = {'case': 'Investigate the murders of the Black Dahlia and provide a detailed report on the findings.'})