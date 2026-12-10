import os
import streamlit as st

from dotenv import load_dotenv
from groq import Groq

from rag_engine import (
    build_vector_store,
    retrieve_chunks
)


# CONFIGURATION

load_dotenv()

st.set_page_config(
    page_title="My RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF RAG Chatbot")

st.write(
    "Upload PDF documents and ask questions "
    "based on their content."
)


# GROQ CONFIGURATION

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key:
    try:
        api_key = st.secrets["GROQ_API_KEY"].strip()
    except (KeyError, FileNotFoundError):
        api_key = ""

model_name = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)


# SESSION STATE

if "messages" not in st.session_state:

    st.session_state.messages = []

if "vector_store" not in st.session_state:

    st.session_state.vector_store = None

if "chunks" not in st.session_state:

    st.session_state.chunks = []


# SIDEBAR

with st.sidebar:

    st.subheader("Groq Configuration")

    entered_api_key = st.text_input(
        "Groq API key",
        value=api_key,
        type="password",
        help="The key is used only for this Streamlit session.",
    ).strip()

    api_key = entered_api_key

    if not api_key:
        st.warning("Enter your Groq API key to enable answers.")

    st.header("Upload Documents")

    uploaded_files = st.file_uploader(

        "Upload PDF files",

        type=["pdf"],

        accept_multiple_files=True

    )

    if st.button("Process PDFs"):

        if not uploaded_files:

            st.warning("Upload PDF files first.")

        else:

            with st.spinner(
                "Processing your documents..."
            ):

                try:

                    index, chunks = build_vector_store(
                        uploaded_files
                    )

                    st.session_state.vector_store = index

                    st.session_state.chunks = chunks

                    st.session_state.messages = []

                    st.success(
                        f"Successfully processed {len(chunks)} chunks!"
                    )

                except Exception as error:

                    st.error(str(error))


    st.divider()

    st.subheader("Search Settings")

    top_k = st.slider(
        "Number of relevant chunks",
        1,
        8,
        4
    )

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()


    if st.session_state.vector_store is not None:

        st.success("Knowledge base ready!")

    else:

        st.info("Please process your PDFs.")


client = Groq(api_key=api_key) if api_key else None


# DISPLAY CHAT HISTORY

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("Sources used"):

                for source in message["sources"]:

                    st.caption(source)


# USER QUESTION

question = st.chat_input(
    "Ask something about your PDF..."
)


if question:

    if client is None:
        st.warning(
            "Enter your Groq API key in the sidebar first."
        )
        st.stop()

    if st.session_state.vector_store is None:

        st.warning(
            "Please upload and process PDFs first."
        )

        st.stop()


    # DISPLAY USER QUESTION

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)


    # RETRIEVAL AND GENERATION

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                # STEP 1: RETRIEVE RELEVANT CONTENT

                matches = retrieve_chunks(

                    question,

                    st.session_state.vector_store,

                    st.session_state.chunks,

                    top_k=top_k

                )


                # STEP 2: BUILD CONTEXT

                context_parts = []

                sources = []

                for item in matches:

                    context_parts.append(

                        f"[Source: {item['source']} | "
                        f"Page: {item['page']}]\n"
                        f"{item['text']}"

                    )

                    sources.append(

                        f"{item['source']} - "
                        f"Page {item['page']}"

                    )


                context = "\n\n---\n\n".join(
                    context_parts
                )


                # STEP 3: SEND CONTEXT TO GROQ

                system_prompt = """
                You are a helpful PDF document assistant.

                Answer questions using ONLY the supplied
                document context.

                Rules:

                1. Do not invent information.
                2. If the answer is not in the context,
                   say you could not find it.
                3. Explain in simple language.
                4. Include source file and page references
                   when possible.
                """


                completion = client.chat.completions.create(

                    model=model_name,

                    messages=[

                        {
                            "role": "system",
                            "content": system_prompt
                        },

                        {
                            "role": "user",

                            "content": (
                                f"DOCUMENT CONTEXT:\n"
                                f"{context}\n\n"
                                f"QUESTION:\n{question}"
                            )
                        }

                    ],

                    temperature=0.2,

                    max_completion_tokens=1200

                )


                # STEP 4: DISPLAY ANSWER

                answer = (
                    completion.choices[0]
                    .message.content
                )

                if not answer:

                    answer = "No answer generated."


                st.markdown(answer)


                # STEP 5: DISPLAY SOURCES

                with st.expander("Sources used"):

                    for source in sources:

                        st.caption(source)


                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources

                })


            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )