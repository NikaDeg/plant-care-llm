import streamlit as st
import torch
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig

st.set_page_config(
    page_title="FloraDB Qwen Assistant",
    page_icon="🤖",
    layout="wide" # Changed from "centered" to "wide"
)

st.title("FloraDB Fine-Tuned Qwen")
st.caption("Pydantic structured output with baseline comparison")

class HospitalResponse(BaseModel):
    answer: str = Field(
        description="The main text answer to the user's question"
    )
    model_version: str = Field(
        default="Qwen2.5-1.5B-FloraDB",
        description="The model used"
    )

@st.cache_resource
def load_models():
    path = "./my_qwen"

    config = PeftConfig.from_pretrained(path)
    base_model_name = config.base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name
    )
    tokenizer.pad_token = tokenizer.eos_token

    # Load the base model (before fine-tuning) as the 'baseline_model'
    baseline_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="cuda",
        torch_dtype=torch.float16
    )
    baseline_model.config.use_cache = True

    # Load a *separate* base model instance for fine-tuning
    fine_tuned_base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="cuda",
        torch_dtype=torch.float16
    )
    # Attach the tiny, fine-tuned adapter to this separate base model instance
    fine_tuned_model = PeftModel.from_pretrained(fine_tuned_base_model, path)
    fine_tuned_model.config.use_cache = True

    return tokenizer, baseline_model, fine_tuned_model

tokenizer, baseline_model, fine_tuned_model = load_models()

user_prompt = st.text_area(
    "Enter your question",
    value="Is Peace Lily pet-safe?",
    height=120
)

if st.button("Generate response"):
    messages = [
        {"role": "user", "content": user_prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(baseline_model.device)

    st.subheader("Baseline Model Output (Before Fine-tuning)")
    with torch.no_grad():
        baseline_output = baseline_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )

    baseline_generated_ids = baseline_output[0][inputs.input_ids.shape[1]:]
    baseline_raw_text = tokenizer.decode(
        baseline_generated_ids,
        skip_special_tokens=True
    ).strip()

    baseline_structured_response = HospitalResponse(
        answer=baseline_raw_text,
        model_version="Qwen2.5-1.5B-Baseline"
    )

    st.code(baseline_structured_response.model_dump_json(indent=4), language="json")

    st.subheader("Fine-tuned Model Output")
    with torch.no_grad():
        fine_tuned_output = fine_tuned_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )

    fine_tuned_generated_ids = fine_tuned_output[0][inputs.input_ids.shape[1]:]
    fine_tuned_raw_text = tokenizer.decode(
        fine_tuned_generated_ids,
        skip_special_tokens=True
    ).strip()

    fine_tuned_structured_response = HospitalResponse(
        answer=fine_tuned_raw_text
    )

    st.code(fine_tuned_structured_response.model_dump_json(indent=4), language="json")