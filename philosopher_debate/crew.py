from crewai import Agent, Task, Crew
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool
import os
from dotenv import load_dotenv

load_dotenv()

@CrewBase
class PhilosophicalDebate:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def philosopher_advocate_1(self) -> Agent:
        return Agent(
            config=self.agents_config['philosopher_advocate_1'],
            tools=[SerperDevTool()],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def philosopher_advocate_2(self) -> Agent:
        return Agent(
            config=self.agents_config['philosopher_advocate_2'],
            tools=[SerperDevTool()],
            verbose=True,
            allow_delegation=False
        )

    @agent
    def philosophical_judge(self) -> Agent:
        return Agent(
            config=self.agents_config['philosophical_judge'],
            verbose=True,
            allow_delegation=False
        )

    @task
    def research_philosopher_1(self) -> Task:
        return Task(
            config=self.tasks_config['research_philosopher_1'],
            agent=self.philosopher_advocate_1(),
            verbose=True
        )

    @task
    def research_philosopher_2(self) -> Task:
        return Task(
            config=self.tasks_config['research_philosopher_2'],
            agent=self.philosopher_advocate_2(),
            verbose=True
        )

    @task
    def opening_statement_1(self) -> Task:
        return Task(
            config=self.tasks_config['opening_statement_1'],
            agent=self.philosopher_advocate_1(),
            context=[self.research_philosopher_1()],
            verbose=True
        )

    @task
    def opening_statement_2(self) -> Task:
        return Task(
            config=self.tasks_config['opening_statement_2'],
            agent=self.philosopher_advocate_2(),
            context=[self.research_philosopher_2()],
            verbose=True
        )

    @task
    def first_round_analysis(self) -> Task:
        return Task(
            config=self.tasks_config['first_round_analysis'],
            agent=self.philosophical_judge(),
            context=[self.opening_statement_1(), self.opening_statement_2()],
            verbose=True
        )

    @task
    def rebuttal_round_1(self) -> Task:
        return Task(
            config=self.tasks_config['rebuttal_round_1'],
            agent=self.philosopher_advocate_1(),
            context=[self.opening_statement_2(), self.first_round_analysis()],
            verbose=True
        )

    @task
    def rebuttal_round_2(self) -> Task:
        return Task(
            config=self.tasks_config['rebuttal_round_2'],
            agent=self.philosopher_advocate_2(),
            context=[self.opening_statement_1(), self.first_round_analysis()],
            verbose=True
        )

    @task
    def final_synthesis(self) -> Task:
        return Task(
            config=self.tasks_config['final_synthesis'],
            agent=self.philosophical_judge(),
            context=[
                self.opening_statement_1(), 
                self.opening_statement_2(),
                self.rebuttal_round_1(), 
                self.rebuttal_round_2()
            ],
            verbose=True
        )

    @crew
    def philosophical_debate_crew(self) -> Crew:
        return Crew(
            agents=[
                self.philosopher_advocate_1(),
                self.philosopher_advocate_2(),
                self.philosophical_judge()
            ],
            tasks=[
                self.research_philosopher_1(),
                self.research_philosopher_2(),
                self.opening_statement_1(),
                self.opening_statement_2(),
                self.first_round_analysis(),
                self.rebuttal_round_1(),
                self.rebuttal_round_2(),
                self.final_synthesis()
            ],
            verbose=True
        )

if __name__ == "__main__":
    debate = PhilosophicalDebate()
    PhilosophicalDebate().philosophical_debate_crew().kickoff(inputs={"philosopher_1": "Plato", "philosopher_2": "Aristotle", "debate_topic": "The affect of rulers on the morality of their subjects"})