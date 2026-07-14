import streamlit as st
from langgraph_backend_database import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid


# ********* Utility functions **********
def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    st.session_state["thread_id"] = generate_thread_id()
    add_thread_to_sidebar(st.session_state["thread_id"])
    st.session_state["message_history"] = []


def add_thread_to_sidebar(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


# ********* Session setup **********
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread_to_sidebar(st.session_state["thread_id"])

# ************* Sidebar UI ***************
st.sidebar.title("Langgraph chatbot")
if st.sidebar.button("New chat"):
    reset_chat()

st.sidebar.header("My Conversation")

for thread_id in st.session_state["chat_threads"][
    ::-1
]:  # Show latest threads at the top
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_message_history = []
        for message in messages:
            temp_message_history.append(
                {"role": message.type, "content": message.content}
            )
        st.session_state["message_history"] = temp_message_history

# **********MAIN UI**********

# loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # first add the message to message_history
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # CONFIG = {
    #     "configurable": {"thread_id": st.session_state["thread_id"]},
    # }
    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn",
    }
    with st.chat_message("assistant"):
        ai_message = st.write_stream(
            message_chunk
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            )
        )
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
