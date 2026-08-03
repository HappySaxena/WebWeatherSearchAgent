import os
import certifi
import requests
import langchain
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub
from langchain_groq import ChatGroq
from langchain.tools import tool
# print(langchain.__version__)

import langchain.agents as agents
from langchain.agents import create_react_agent,AgentExecutor

os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv(override=True)  # learned (after starting kernel if you change so use it )

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# print(GROQ_API_KEY)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

search_tool = TavilySearchResults(max_results=2)
@tool
def get_weather_data(city:str) ->str:
    """
    Fetch current weather information for a city.
    """
    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
    )
    response = requests.get(url)
    data = response.json()
    if "current" not in data:
        return f"could not find weather data for {city}."

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']} celcius\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%\n"
        f"Is_day: {data['current']['is_day']}\n"
    )

import os
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=GROQ_API_KEY
)

prompt = hub.pull("hwchase17/react")

tools = [search_tool,get_weather_data]

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

response = agent_executor.invoke({
    "input":(
        "Find the capital of India"
        "and describe the current weather conditions there?"
    )
})
print(response["output"])



