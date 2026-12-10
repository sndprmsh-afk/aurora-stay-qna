
import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BACKEND_URL = "http://localhost:7860"


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="AuroraStay Policy Assistant",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.header("Response settings")

    k = st.slider(
        "Policy chunks to retrieve",
        min_value=1,
        max_value=8,
        value=4,
        help=(
            "Maximum number of policy sections supplied to the "
            "answer-generation model."
        )
    )

    temperature = st.slider(
        "Response variation",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help=(
            "Use a low value for consistent, policy-grounded answers."
        )
    )

    max_tokens = st.slider(
        "Maximum response tokens",
        min_value=128,
        max_value=1024,
        value=512,
        step=64
    )

    st.divider()

    st.caption(
        "Internal proof of concept. Answers must be verified against "
        "the cited policy sources when approval or escalation is required."
    )


# ---------------------------------------------------------
# Main interface
# ---------------------------------------------------------

st.title("AuroraStay Policy Assistant")

st.write(
    "Ask a question about AuroraStay booking terms, cancellations, "
    "rooms, amenities, charges, accessibility, or guest policies."
)

response_type = st.radio(
    "Response mode",
    [
        "Answer with supporting sources",
        "Answer only"
    ],
    horizontal=True
)

query = st.text_area(
    "Staff question",
    placeholder=(
        "Example: I am staying at ASH-MIA Brickell with a dog "
        "on an Advance Purchase rate. What will the dog cost, "
        "and can I cancel for a refund?"
    ),
    height=120
)


# ---------------------------------------------------------
# Submit request
# ---------------------------------------------------------

if st.button(
    "Generate policy answer",
    type="primary",
    use_container_width=True
):
    if not query.strip():
        st.warning("Enter a staff question before submitting.")

    else:
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        payload = {
            "query": query.strip(),
            "k": k,
            "model_name": "gpt-4o-mini",
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner(
                "Retrieving AuroraStay policies and generating an answer..."
            ):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=120
                )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Policy-grounded answer")
                st.write(result["answer"])

                if response_type == "Answer with supporting sources":
                    chunks = result.get(
                        "relevant_chunks",
                        []
                    )

                    st.subheader("Supporting policy information")

                    if chunks:
                        for i, chunk in enumerate(
                            chunks,
                            start=1
                        ):
                            with st.expander(
                                f"Supporting chunk {i}"
                            ):
                                st.text(chunk)
                    else:
                        st.info(
                            "No supporting chunks were returned."
                        )

            else:
                try:
                    error_details = response.json()
                except ValueError:
                    error_details = response.text

                st.error(
                    "The backend could not complete the request. "
                    f"Status code: {response.status_code}"
                )
                st.write(error_details)

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. Try again or check the backend service."
            )

        except requests.exceptions.ConnectionError:
            st.error(
                "Unable to connect to the AuroraStay backend. "
                "Confirm that the backend is running on port 7860."
            )

        except requests.exceptions.RequestException as error:
            st.error(
                f"An unexpected request error occurred: {error}"
            )
