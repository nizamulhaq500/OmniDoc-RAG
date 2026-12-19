#!/usr/bin/env python3
"""Streamlit app for interactive PDF search and extractive QA with OmniDoc-RAG.

Run with:
    streamlit run app.py
"""

import hashlib
import html
import os
import re
import tempfile
import time

import pymupdf
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from data.pdf_processor import PDFProcessor
from models.omni_encoder import OmniDocDualEncoder
from models.scaled_omni_encoder import ScaledOmniDocDualEncoder

st.set_page_config(
    page_title="OmniDoc-RAG: Document Search & QA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.0rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-left: 4px solid #334155;
        padding: 0.75rem 1rem;
        border-radius: 0.25rem;
        margin-bottom: 0.6rem;
    }
    .badge-pill {
        background-color: #e2e8f0;
        color: #0f172a;
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .answer-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #1e40af;
        padding: 1.1rem;
        border-radius: 0.35rem;
        margin-top: 0.75rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

STOPWORDS = {
    "what", "is", "a", "an", "the", "in", "on", "of", "for", "to", "from",
    "with", "by", "at", "this", "that", "these", "those", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "can",
    "could", "should", "would", "will", "and", "or", "not", "which", "where",
    "who", "whom", "how", "why", "tell", "me", "about", "explain", "give", "define",
}


@st.cache_resource
def load_resources():
    """Load tokenizer, text encoder, and OmniDoc-RAG dual-encoder checkpoint."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    text_model = AutoModel.from_pretrained("bert-base-uncased").to(device)
    text_model.eval()

    ckpt_12k = "checkpoints/omnidoc_step_12000.pt"
    ckpt_latest = "checkpoints/stage1/omnidoc_stage1_latest.pt"
    has_ckpt = False
    ckpt_info = "No checkpoint found (random weights)"

    if os.path.exists(ckpt_12k):
        try:
            encoder, meta = ScaledOmniDocDualEncoder.from_checkpoint(ckpt_12k, device=device)
            has_ckpt = True
            step_str = f"{meta['step']:,}" if meta["step"] is not None else "n/a"
            loss_str = f"{meta['loss']:.4f}" if meta["loss"] is not None else "n/a"
            ckpt_info = f"{meta['arch']} | step {step_str} | train loss {loss_str}"
        except Exception as exc:
            encoder = ScaledOmniDocDualEncoder(embed_dim=768, patch_size=32, num_latents=64).to(device)
            ckpt_info = f"Failed to load {ckpt_12k}: {exc}"
    else:
        encoder = OmniDocDualEncoder(
            embed_dim=256,
            patch_size=32,
            num_latents=32,
            heads=8,
            head_dim=32,
            vocab_size=30522,
        ).to(device)
        if os.path.exists(ckpt_latest):
            try:
                state = torch.load(ckpt_latest, map_location=device, weights_only=False)
                sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
                encoder.load_state_dict(sd, strict=True)
                has_ckpt = True
                ckpt_info = f"Loaded {ckpt_latest}"
            except Exception as exc:
                ckpt_info = f"Failed to load {ckpt_latest}: {exc}"

    encoder.eval()
    processor = PDFProcessor(default_dpi=150, target_size=(1024, 1024), normalize=True)
    return tokenizer, text_model, encoder, processor, device, has_ckpt, ckpt_info


@st.cache_data(show_spinner=False)
def write_uploaded_pdf_once(file_bytes: bytes, file_hash: str) -> str:
    """Persist uploaded PDF bytes once per content hash to avoid leaking temp files."""
    path = os.path.join(tempfile.gettempdir(), f"omnidoc_{file_hash}.pdf")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(file_bytes)
    return path


def extract_keywords(text: str):
    cleaned = re.sub(r"[^\w\s]", " ", text).lower()
    return [w for w in cleaned.split() if len(w) > 2 and w not in STOPWORDS]


def extract_page_texts(pdf_path: str):
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text().strip() for page in doc]


def _masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(summed / denom, p=2, dim=-1)


def compute_semantic_retrieval(query: str, pages_text, tokenizer, text_model, device: str):
    """Rank pages using lexical matches plus BERT paragraph cosine max-pooling."""
    keywords = extract_keywords(query)
    q_inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        q_out = text_model(**q_inputs)
        q_emb = _masked_mean_pool(q_out.last_hidden_state, q_inputs["attention_mask"])

    query_stripped = query.lower().strip("?!. ").strip()
    scores = []

    for idx, text in enumerate(pages_text):
        if not text:
            scores.append((idx, 0.0, ""))
            continue

        text_lower = text.lower()
        score = 0.0

        if query_stripped and query_stripped in text_lower:
            score += 15.0

        header = text_lower[:150]
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", header):
                score += 5.0

        if keywords:
            kw_hits = sum(len(re.findall(r"\b" + re.escape(kw) + r"\b", text_lower)) for kw in keywords)
            score += min(15.0, kw_hits * 1.5)
            if len(keywords) > 1 and all(
                re.search(r"\b" + re.escape(kw) + r"\b", text_lower) for kw in keywords
            ):
                score += 8.0

        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
        if not paragraphs:
            paragraphs = [text[:1200]]

        p_in = tokenizer(
            paragraphs[:16], return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(device)
        with torch.no_grad():
            p_out = text_model(**p_in)
            p_mat = _masked_mean_pool(p_out.last_hidden_state, p_in["attention_mask"])
        sim_max = torch.max(torch.matmul(p_mat, q_emb.T)).item()
        score += sim_max * 10.0

        scores.append((idx, score, text))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def answer_from_page(query: str, page_text: str, tokenizer=None, text_model=None, device: str = "cpu"):
    """Select the top 3 sentences on the winning page matching the query."""
    if not page_text or not page_text.strip():
        return "No readable text found on this document page.", []

    keywords = extract_keywords(query)
    raw_sentences = re.split(r"(?<=[.!?])\s+", page_text.replace("\n", " "))
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 20]
    if not sentences:
        snippet = page_text[:400]
        return snippet, [snippet]

    scored_sentences = []
    if tokenizer is not None and text_model is not None:
        q_in = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            q_emb = _masked_mean_pool(text_model(**q_in).last_hidden_state, q_in["attention_mask"])

        s_in = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            s_mat = _masked_mean_pool(text_model(**s_in).last_hidden_state, s_in["attention_mask"])
            sims = torch.matmul(s_mat, q_emb.T).squeeze(-1).tolist()

        for s_idx, (s, sim) in enumerate(zip(sentences, sims)):
            s_lower = s.lower()
            kw_hits = (
                sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", s_lower))
                if keywords
                else 0
            )
            total = 0.5 * sim + 0.5 * (kw_hits / max(1, len(keywords)))
            scored_sentences.append((s_idx, s, total))
    else:
        for s_idx, s in enumerate(sentences):
            s_lower = s.lower()
            kw_hits = (
                sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", s_lower))
                if keywords
                else 0
            )
            scored_sentences.append((s_idx, s, float(kw_hits)))

    scored_sentences.sort(key=lambda x: x[2], reverse=True)
    top_candidates = sorted(scored_sentences[:3], key=lambda x: x[0])
    evidence_list = [c[1] for c in top_candidates]
    return " ".join(evidence_list), evidence_list


def run_visual_retrieval(query_text: str, pdf_path: str, pages_text, encoder, processor, tokenizer, device: str):
    """Run OmniDoc-RAG OCR-free MaxSim page retrieval without double normalization."""
    num_pages = len(pages_text)
    raw_pages = [processor.render_pdf_page(pdf_path, page_idx=p) for p in range(num_pages)]
    padded_pages = [processor.preprocess_image(img)[0] for img in raw_pages]
    # PDFProcessor already applies ImageNet normalization when normalize=True.
    all_images = torch.stack([processor.image_to_tensor(img) for img in padded_pages], dim=0).to(device)

    with torch.no_grad():
        doc_latents = encoder.encode_document(all_images)
        tok_inputs = tokenizer(
            query_text, return_tensors="pt", padding="max_length", truncation=True, max_length=64
        ).to(device)
        q_mask = tok_inputs["attention_mask"]
        query_emb = encoder.encode_query(tok_inputs["input_ids"], attention_mask=q_mask)
        score_vec = encoder.compute_retrieval_scores(query_emb, doc_latents, query_mask=q_mask)[0]

    scores = [(p_idx, score_vec[p_idx].item(), pages_text[p_idx]) for p_idx in range(num_pages)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


with st.sidebar:
    st.markdown("### System Status")
    tokenizer, text_model, encoder, processor, device, has_ckpt, ckpt_info = load_resources()
    status_box = st.success if has_ckpt else st.warning
    status_box(
        f"**Device:** `{device.upper()}`\n\n"
        f"**Text Backbone:** `bert-base-uncased`\n\n"
        f"**Checkpoint:** `{ckpt_info}`"
    )
    st.markdown("---")
    st.markdown("### Retrieval Mode")
    retrieval_mode = st.radio(
        "Engine:",
        [
            "Hybrid Text + BERT (Extractive)",
            "OmniDoc-RAG Visual MaxSim (Experimental)",
        ],
    )
    st.caption(
        "Note: Answers are extracted from PDF text on the retrieved page; "
        "no generative VLM is loaded in this app."
    )
    st.markdown("---")
    st.markdown("[GitHub Repository](https://github.com/nizamulhaq500/OmniDoc-RAG)")


st.markdown('<div class="main-header">OmniDoc-RAG Document Search &amp; QA</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Upload a PDF, retrieve the most relevant page, and inspect matching passages.</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("#### 1. Upload PDF")
    uploaded_file = st.file_uploader("Select a PDF file", type=["pdf"])
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        pdf_path = write_uploaded_pdf_once(file_bytes, file_hash)
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
        st.info(f"Loaded `{uploaded_file.name}` ({total_pages} pages)")
    else:
        pdf_path = None

with col2:
    st.markdown("#### 2. Ask a Question")
    query_text = st.text_input(
        "Question:",
        placeholder="e.g. What is the main finding reported in Section 4?",
    )

if st.button("Search & Extract Answer", type="primary", use_container_width=True):
    if not pdf_path:
        st.error("Please upload a PDF document first.")
    elif not query_text.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Searching document pages..."):
            t_start = time.perf_counter()
            pages_text = extract_page_texts(pdf_path)
            num_pages = len(pages_text)

            if retrieval_mode == "Hybrid Text + BERT (Extractive)":
                scores = compute_semantic_retrieval(query_text, pages_text, tokenizer, text_model, device)
            else:
                scores = run_visual_retrieval(
                    query_text, pdf_path, pages_text, encoder, processor, tokenizer, device
                )

            top_page_idx, top_score, top_text = scores[0]
            answer_text, _ = answer_from_page(
                query_text, top_text, tokenizer=tokenizer, text_model=text_model, device=device
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            winning_img = processor.render_pdf_page(pdf_path, page_idx=top_page_idx, dpi=150)

        st.success(f"Retrieved page {top_page_idx + 1} across {num_pages} pages in {elapsed_ms:.1f} ms")
        st.markdown("---")

        res_col1, res_col2 = st.columns([1.1, 1.2])
        with res_col1:
            st.markdown(f"### Top Page: **Page {top_page_idx + 1}**")
            st.markdown(f'<span class="badge-pill">Score: {top_score:.4f}</span>', unsafe_allow_html=True)
            st.image(winning_img, caption=f"Page {top_page_idx + 1}", use_container_width=True)

        with res_col2:
            st.markdown("### Extracted Passage")
            safe_answer = html.escape(answer_text)
            st.markdown(
                f"""
                <div class="answer-box">
                    <h4 style="color: #1e3a8a; margin: 0 0 0.5rem 0;">Best match on Page {top_page_idx + 1}:</h4>
                    <p style="font-size: 0.98rem; color: #0f172a; line-height: 1.55; margin-bottom: 0.5rem;">
                        {safe_answer}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("---")
            st.markdown("### Candidate Page Ranking")
            for rank, (p_idx, sc, _) in enumerate(scores[:5]):
                border_color = "#1e40af" if rank == 0 else "#94a3b8"
                st.markdown(
                    f"""
                    <div class="metric-card" style="border-left-color: {border_color};">
                        <strong>Rank #{rank + 1} — Page {p_idx + 1}</strong> &nbsp; (Score: <code>{sc:.4f}</code>)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if top_text:
                with st.expander(f"Raw text on Page {top_page_idx + 1}"):
                    st.text(top_text)
