
import streamlit as st
import requests
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG Doctor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #14213d, #1d3557);
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 16px;
    }

    .metric-card {
        background: #1c2333;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #30394b;
    }

    .metric-label {
        color: #a5b4fc;
        font-size: 13px;
    }

    .metric-value {
        color: white;
        font-size: 29px;
        font-weight: bold;
    }

    .doc-card {
        background: #1c2333;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #30394b;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# API FUNCTIONS
# --------------------------------------------------

def check_health():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


def diagnose_query(question):
    response = requests.post(
        f"{API_URL}/diagnose",
        json={"question": question},
        timeout=15
    )
    response.raise_for_status()
    return response.json()


def evaluate_retrieval(retrieved, relevant):
    response = requests.post(
        f"{API_URL}/evaluate",
        json={
            "retrieved": retrieved,
            "relevant": relevant
        },
        timeout=15
    )
    response.raise_for_status()
    return response.json()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🩺 RAG Doctor")

    st.caption("Retrieval Intelligence Platform")

    st.divider()

    st.subheader("System Status")

    if check_health():
        st.success("API Connected")
    else:
        st.error("API Offline")

    st.caption(f"Backend: {API_URL}")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Query Diagnosis",
            "Retrieval Evaluation",
            "About"
        ]
    )

    st.divider()

    st.caption("Version 1.0.0")
    st.caption("Built with FastAPI + Streamlit")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🩺 RAG Doctor</h1>
    <p>
        Diagnose retrieval quality, inspect document rankings,
        and evaluate your RAG retrieval pipeline.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("System Dashboard")

    health = check_health()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Backend Status",
            "Online" if health else "Offline"
        )

    with col2:
        st.metric(
            "Retrieval Engine",
            "TF-IDF"
        )

    with col3:
        st.metric(
            "Evaluation Metrics",
            "3"
        )

    st.divider()

    st.subheader("Platform Capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        ### 🔍 Query Diagnosis

        - Analyze user queries
        - Retrieve top-ranked documents
        - Inspect cosine similarity scores
        - Detect low-confidence retrieval
        """)

    with c2:
        st.markdown("""
        ### 📊 Retrieval Evaluation

        - Precision@K
        - Recall@K
        - Mean Reciprocal Rank
        - Ground-truth based evaluation
        """)

    st.divider()

    st.info(
        "Start with Query Diagnosis to inspect how "
        "your knowledge base responds to a question."
    )


# --------------------------------------------------
# QUERY DIAGNOSIS
# --------------------------------------------------

elif page == "Query Diagnosis":

    st.title("🔍 Query Diagnosis")

    st.write(
        "Enter a question to inspect the most relevant "
        "documents retrieved by the system."
    )

    question = st.text_area(
        "Enter your query",
        placeholder="Example: How can I reset my password?",
        height=100
    )

    if st.button("Diagnose Query", type="primary"):

        if not question.strip():
            st.warning("Please enter a question.")

        elif not check_health():
            st.error(
                "FastAPI backend is offline. "
                "Start your API server first."
            )

        else:
            try:
                with st.spinner("Analyzing retrieval results..."):
                    result = diagnose_query(question)

                status = result.get("status", "UNKNOWN")
                answer = result.get("answer", "")
                documents = result.get("results", [])

                st.divider()

                if status == "SUCCESS":
                    st.success("Retrieval successful")
                else:
                    st.warning("Low-confidence retrieval")

                st.subheader("Diagnostic Summary")

                st.markdown(f"**Status:** `{status}`")

                st.markdown("**Best Retrieved Answer**")

                st.info(answer)

                st.subheader("Retrieved Documents")

                if documents:

                    df = pd.DataFrame(documents)

                    df = df.rename(columns={
                        "source": "Document ID",
                        "score": "Similarity Score",
                        "text": "Document Content"
                    })

                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Document Similarity")

                    chart_df = pd.DataFrame({
                        "Document": [
                            doc["source"] for doc in documents
                        ],
                        "Score": [
                            doc["score"] for doc in documents
                        ]
                    })

                    st.bar_chart(
                        chart_df.set_index("Document")
                    )

                else:
                    st.warning("No documents were returned.")

            except requests.RequestException as error:
                st.error(f"API request failed: {error}")

            except (ValueError, KeyError) as error:
                st.error(f"Unexpected API response: {error}")


# --------------------------------------------------
# RETRIEVAL EVALUATION
# --------------------------------------------------

elif page == "Retrieval Evaluation":

    st.title("📊 Retrieval Evaluation")

    st.write(
        "Compare retrieved document IDs against "
        "your manually labelled relevant documents."
    )

    st.caption(
        "Use comma-separated document IDs. "
        "Example: DOC001, DOC003, DOC002"
    )

    retrieved_input = st.text_input(
        "Retrieved document IDs",
        value="DOC001,DOC003,DOC002"
    )

    relevant_input = st.text_input(
        "Ground-truth relevant document IDs",
        value="DOC001,DOC002"
    )

    if st.button("Evaluate Retrieval", type="primary"):

        retrieved = [
            item.strip()
            for item in retrieved_input.split(",")
            if item.strip()
        ]

        relevant = [
            item.strip()
            for item in relevant_input.split(",")
            if item.strip()
        ]

        if not retrieved or not relevant:
            st.warning(
                "Both document lists must contain at least one ID."
            )

        elif len(retrieved) != len(set(retrieved)):
            st.warning(
                "Retrieved document IDs must not contain duplicates."
            )

        elif len(relevant) != len(set(relevant)):
            st.warning(
                "Ground-truth document IDs must not contain duplicates."
            )

        else:
            try:
                with st.spinner("Evaluating retrieval quality..."):

                    metrics = evaluate_retrieval(
                        retrieved,
                        relevant
                    )

                st.divider()

                st.subheader("Evaluation Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Precision@K",
                        f"{metrics['precision_at_k']:.3f}"
                    )

                with col2:
                    st.metric(
                        "Recall@K",
                        f"{metrics['recall_at_k']:.3f}"
                    )

                with col3:
                    st.metric(
                        "MRR",
                        f"{metrics['mrr']:.3f}"
                    )

                st.divider()

                st.subheader("Metric Interpretation")

                st.markdown(f"""
                - **Precision@K:** {metrics['precision_at_k']:.3f}
                - **Recall@K:** {metrics['recall_at_k']:.3f}
                - **MRR:** {metrics['mrr']:.3f}
                """)

                st.success("Evaluation completed successfully.")

            except requests.RequestException as error:
                st.error(f"API request failed: {error}")

            except (KeyError, ValueError) as error:
                st.error(f"Unexpected evaluation response: {error}")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About":

    st.title("About RAG Doctor")

    st.markdown("""
    ## What is RAG Doctor?

    RAG Doctor is a lightweight retrieval diagnostic
    and evaluation platform designed to inspect
    document retrieval quality.

    ### Technology Stack

    - Python
    - FastAPI
    - Streamlit
    - Scikit-learn
    - TF-IDF Vectorization
    - Cosine Similarity
    - Pytest

    ### Evaluation Metrics

    **Precision@K**

    Measures the proportion of retrieved documents
    that are relevant.

    **Recall@K**

    Measures the proportion of all relevant documents
    that were successfully retrieved.

    **Mean Reciprocal Rank**

    Measures how highly the first relevant document
    appears in the ranked results.

    ### Current Scope

    This version implements lexical retrieval diagnostics.
    It does not yet include embedding-based retrieval,
    an LLM-generated answer pipeline, or production
    RAG observability.
    """)

