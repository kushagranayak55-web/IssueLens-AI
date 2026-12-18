import streamlit as st
import torch
import json
import time
import re
import pandas as pd

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# PAGE CONFIGURATION

st.set_page_config(
    page_title="IssueLens AI",
    page_icon="🔍",
    layout="wide"
)

BASE_MODEL = "Qwen/Qwen3-0.6B"
ADAPTER_MODEL = "Kushagraaaaa05/IssueLens-Qwen3-0.6B"

# CUSTOM UI

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #070b14, #111827);
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #0b1120;
}

[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    padding: 45px 25px;
    text-align: center;
    background: linear-gradient(120deg, #111827, #172554);
    border: 1px solid #334155;
    border-radius: 22px;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 58px;
    font-weight: 800;
    color: #60a5fa;
    margin-bottom: 8px;
}

.hero p {
    color: #94a3b8;
    font-size: 18px;
}

.tag {
    display: inline-block;
    padding: 7px 15px;
    margin: 5px;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 20px;
    color: #93c5fd;
    font-size: 13px;
}

[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 16px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    min-height: 50px;
    width: 100%;
}

.stButton > button:hover {
    color: white;
    border: none;
    box-shadow: 0 0 20px #2563eb66;
}

.stTextInput input, .stTextArea textarea {
    background-color: #0f172a;
    color: white;
    border-radius: 10px;
}

.result-card {
    padding: 30px;
    border-radius: 16px;
    text-align: center;
    background: #111827;
    border: 1px solid #334155;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 30px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


# MODEL LOADING

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_MODEL
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_MODEL
    )

    model.eval()

    return tokenizer, model


# CLASSIFICATION ENGINE

def classify_issue(title, description):

    tokenizer, model = load_model()

    messages = [
        {
            "role": "system",
            "content": (
                "You are IssueLens, a software issue classification assistant. "
                "Classify the given software issue into exactly one category: "
                "bug, enhancement, or documentation. "
                "Return only valid JSON with a single key named category."
            )
        },
        {
            "role": "user",
            "content": f"Title: {title}\nDescription: {description}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    response = re.sub(
        r"<think>.*?</think>",
        "",
        response,
        flags=re.DOTALL
    ).strip()

    try:
        match = re.search(r"\{[^{}]*\}", response)

        if not match:
            raise ValueError("JSON not found")

        result = json.loads(match.group())

        category = result.get("category", "").lower()

        if category not in [
            "bug",
            "documentation",
            "enhancement"
        ]:
            raise ValueError("Invalid category")

        return category, response

    except (ValueError, TypeError, AttributeError):
        return "unknown", response


# SIDEBAR

with st.sidebar:

    st.title("🔍 IssueLens AI")

    st.caption("Intelligent Software Issue Triage")

    st.divider()

    st.subheader("Model Architecture")

    st.markdown("""
    **Base Model:** Qwen3-0.6B

    **Parameters:** 600 Million

    **Training:** Supervised Fine-Tuning

    **Adaptation:** LoRA / PEFT

    **Selected Version:** Fine-Tuned V1

    **Inference:** CPU
    """)

    st.divider()

    st.subheader("Project Resources")

    st.markdown(
        "[GitHub Repository](https://github.com/"
        "kushagranayak55-web/IssueLens-AI)"
    )

    st.markdown(
        "[Hugging Face Model](https://huggingface.co/"
        "Kushagraaaaa05/IssueLens-Qwen3-0.6B)"
    )

    st.divider()

    st.caption("Engineered by Kushagra Nayak")


# HERO SECTION

st.markdown("""
<div class="hero">
    <h1>IssueLens AI</h1>
    <p>Intelligent GitHub Issue Classification</p>
    <p>
        Domain-specific small language model for
        automated software issue triage.
    </p>
    <span class="tag">Qwen3 0.6B</span>
    <span class="tag">LoRA Fine-Tuned</span>
    <span class="tag">PEFT</span>
    <span class="tag">Structured JSON</span>
</div>
""", unsafe_allow_html=True)


# PERFORMANCE METRICS

m1, m2, m3, m4 = st.columns(4)

m1.metric("Macro F1", "65.99%", "+13.91 pp")
m2.metric("Accuracy", "66.04%")
m3.metric("Valid JSON", "100%")
m4.metric("Test Samples", "265")

st.divider()


# APPLICATION TABS

tab1, tab2, tab3 = st.tabs([
    "🔍 Issue Classifier",
    "📊 Model Performance",
    "⚙️ Architecture"
])


# CLASSIFIER TAB

with tab1:

    left, right = st.columns([1.2, 1])

    with left:

        st.subheader("Analyze Software Issue")

        title = st.text_input(
            "Issue Title",
            placeholder="Application crashes after login",
            max_chars=300
        )

        description = st.text_area(
            "Issue Description",
            placeholder="Describe the issue in detail...",
            height=200,
            max_chars=4000
        )

        analyze = st.button(
            "⚡ Classify Issue",
            use_container_width=True
        )

    with right:

        st.subheader("Classification Result")

        if analyze:

            if not title.strip():

                st.warning("Please enter an issue title.")

            else:

                try:

                    with st.spinner(
                        "Loading model and analyzing issue..."
                    ):

                        start = time.time()

                        category, raw = classify_issue(
                            title,
                            description
                        )

                        elapsed = time.time() - start

                    colors = {
                        "bug": "#ef4444",
                        "documentation": "#38bdf8",
                        "enhancement": "#a78bfa",
                        "unknown": "#94a3b8"
                    }

                    icons = {
                        "bug": "🐛",
                        "documentation": "📚",
                        "enhancement": "✨",
                        "unknown": "⚠️"
                    }

                    st.markdown(f"""
                    <div class="result-card">
                        <p style="color:#94a3b8;">
                            PREDICTED CATEGORY
                        </p>
                        <h1 style="color:{colors[category]};">
                            {icons[category]}
                            {category.upper()}
                        </h1>
                    </div>
                    """, unsafe_allow_html=True)

                    st.write("")

                    if category != "unknown":

                        st.success("Classification completed")

                        st.subheader("Structured Output")

                        st.json({
                            "category": category
                        })

                    else:

                        st.warning(
                            "Model returned an invalid category."
                        )

                    st.caption(
                        f"Processing time: {elapsed:.2f} seconds"
                    )

                    with st.expander("Raw Model Response"):
                        st.code(raw)

                except Exception as e:

                    st.error(
                        "Model loading or inference failed."
                    )

                    st.code(str(e))

        else:

            st.info(
                "Enter a GitHub issue and click "
                "Classify Issue to generate a prediction."
            )

            st.markdown("""
            **Supported Categories**

            🐛 **Bug** — Errors, crashes and unexpected behavior.

            📚 **Documentation** — Missing or incorrect documentation.

            ✨ **Enhancement** — New features and improvements.
            """)


# PERFORMANCE TAB

with tab2:

    st.subheader("Evaluation Benchmarks")

    st.caption(
        "Comparison of baseline and fine-tuned models "
        "on 265 test samples."
    )

    results = pd.DataFrame({
        "Model": [
            "Baseline",
            "Fine-Tuned V1",
            "Fine-Tuned V2"
        ],
        "Accuracy (%)": [66.79, 66.04, 63.40],
        "Macro Precision (%)": [69.18, 67.70, 65.10],
        "Macro Recall (%)": [54.12, 69.67, 67.53],
        "Macro F1 (%)": [52.08, 65.99, 62.89],
        "Valid JSON (%)": [100, 100, 100]
    })

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Macro F1 Comparison")

    st.bar_chart(
        results.set_index("Model")[["Macro F1 (%)"]]
    )

    st.success(
        "Fine-Tuned V1 achieved a 13.91 percentage-point "
        "improvement in Macro F1 over the baseline."
    )

    st.caption(
        "V1 was selected for its higher Macro F1. "
        "Overall accuracy decreased by 0.75 percentage points. "
        "Bug recall remains a limitation."
    )


# ARCHITECTURE TAB

with tab3:

    st.subheader("End-to-End AI Pipeline")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        bgcolor="transparent";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#172554",
            fontcolor="white",
            color="#3b82f6",
            fontname="Arial",
            margin=0.2
        ];

        edge [color="#64748b"];

        A [label="GitHub Issue Dataset"];
        B [label="Data Preprocessing"];
        C [label="Train / Validation / Test Split"];
        D [label="Qwen3-0.6B Base Model"];
        E [label="Supervised Fine-Tuning + LoRA"];
        F [label="Evaluation & Model Selection"];
        G [label="Hugging Face Model Hub"];
        H [label="Streamlit Inference Application"];

        A -> B -> C -> D -> E -> F -> G -> H;
    }
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - **Python** — Application development
    - **PyTorch** — Model inference
    - **Transformers** — Language model loading
    - **PEFT / LoRA** — Parameter-efficient fine-tuning
    - **TRL** — Supervised fine-tuning
    - **Hugging Face** — Model distribution
    - **Streamlit** — Interactive application
    """)


# FOOTER

st.divider()

st.markdown("""
<div class="footer">
    IssueLens AI · Intelligent Software Issue Triage
    <br><br>
    Engineered by Kushagra Nayak
</div>
""", unsafe_allow_html=True)
