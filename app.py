import os
import certifi
import requests
import streamlit as st

from dotenv import load_dotenv

from langchain import hub
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain.agents import create_react_agent, AgentExecutor

# ----------------------------
# Environment
# ----------------------------

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

# ----------------------------
# Tools
# ----------------------------

search_tool = TavilySearchResults(max_results=2)


@tool
def get_weather_data(city: str) -> str:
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
        return f"Could not find weather information for {city}."

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']} °C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%\n"
        f"Day Time: {data['current']['is_day']}"
    )


# ----------------------------
# LLM
# ----------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=GROQ_API_KEY,
)

prompt = hub.pull("hwchase17/react")

tools = [search_tool, get_weather_data]

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,
    handle_parsing_errors=True,
)

# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(
    page_title="LangChain AI Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Agentic AI Assistant")

st.write(
    "Ask me anything. I can search the web and fetch live weather."
)

# Chat history

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chats

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input

user_query = st.chat_input("Ask something...")

if user_query:

    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = agent_executor.invoke(
                    {
                        "input": user_query
                    }
                )

                answer = response["output"]

            except Exception as e:
                answer = f"❌ Error:\n\n{e}"

        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )