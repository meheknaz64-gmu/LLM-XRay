"""LLM X-Ray — Interactive Visualization of Local Qwen2.5-1.5B-Instruct Inference."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from model import (
    _extract_top_predictions,
    compute_vector_stats,
    generate_with_trace,
    inspect_forward_pass,
    load_model_bundle,
    run_pca_2d,
)
from tokenizer import MODEL_NAME, build_chat_prompt
from visualization import (
    plot_attention_heatmap,
    plot_embedding_pca,
    plot_embedding_vector_heatmap,
    plot_hidden_states_pca,
    plot_layer_norms,
    plot_logits_bar_chart,
    plot_step_candidates,
    render_architecture_html,
    render_pipeline_html,
    render_token_chips_html,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LLM X-Ray — Qwen2.5-1.5B-Instruct",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .xray-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        padding: 14px 18px;
        border-radius: 14px;
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #3730A3 100%);
        color: #FFFFFF;
        margin-bottom: 14px;
      }
      .xray-title { font-size: 24px; font-weight: 800; letter-spacing: 0.4px; margin: 0; }
      .xray-sub { font-size: 13px; color: #CBD5E1; margin-top: 2px; }
      .xray-badge {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.25);
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
      }
      .response-card {
        padding: 16px 20px;
        border-radius: 12px;
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #2563EB;
        color: #0F172A;
        font-size: 15px;
        line-height: 1.6;
        margin: 10px 0;
      }
      .step-box {
        padding: 10px 14px;
        border-radius: 10px;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        font-family: monospace;
        font-size: 13.5px;
        color: #0F172A;
        margin-bottom: 6px;
      }
      .step-arrow { color: #2563EB; font-weight: 800; margin-right: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(model_name: str):
    """Load the local Hugging Face model once and cache it across reruns."""
    return load_model_bundle(model_name)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="xray-header">
      <div>
        <div class="xray-title">🔬 LLM X-RAY</div>
        <div class="xray-sub">Interactive Visualization of Local LLM Inference — Backend Workflow Explorer</div>
      </div>
      <div class="xray-badge">Model: {MODEL_NAME}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: Model Status & Optional Controls (PRD Section 6)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Model Status")
    status_placeholder = st.empty()

    with st.spinner(f"Loading `{MODEL_NAME}` locally (first download ~3.1 GB)..."):
        try:
            bundle = get_cached_model_bundle(MODEL_NAME)
        except Exception as exc:
            status_placeholder.error(f"Failed to load model: {exc}")
            st.stop()

    params_b = bundle["total_params"] / 1e9
    status_placeholder.success(f"Loaded locally on **{bundle['device'].upper()}** (`{bundle['dtype']}`)")

    with st.expander("Model Architecture Specs", expanded=False):
        st.markdown(
            f"""
            - **Model:** `{bundle['model_name']}`
            - **Parameters:** {params_b:.2f}B
            - **Transformer Layers:** {bundle['num_layers']}
            - **Attention Heads:** {bundle['num_heads']} (KV heads: {bundle['num_kv_heads']})
            - **Hidden Size:** {bundle['hidden_size']}
            - **Vocab Size:** {bundle['vocab_size']:,}
            - **Attention Backend:** `eager` (real weights)
            - **Source:** [Hugging Face](https://huggingface.co/{MODEL_NAME})
            """
        )

    st.divider()
    st.markdown("### 🎛️ Generation Controls")
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.05,
        help="0.0 = deterministic greedy decoding. Higher = more creative/random tokens.",
    )
    top_k = st.slider(
        "Top-K",
        min_value=1,
        max_value=100,
        value=50,
        step=1,
        help="Keep only the top K highest-probability candidate tokens at each step.",
    )
    top_p = st.slider(
        "Top-P (Nucleus)",
        min_value=0.1,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Keep the smallest set of tokens whose cumulative probability exceeds P.",
    )
    max_new_tokens = st.slider(
        "Maximum New Tokens",
        min_value=8,
        max_value=256,
        value=40,
        step=8,
        help="Lower values (24–48) generate much faster on a laptop CPU.",
    )

    st.divider()
    st.markdown("### 🔍 X-Ray Inspection Controls")
    selected_layer = st.slider(
        "Transformer Layer",
        min_value=1,
        max_value=bundle["num_layers"],
        value=min(12, bundle["num_layers"]),
        step=1,
        help="Used in the Attention and Layers tabs. Updates instantaneously without re-running the model.",
    )
    head_options = ["All Heads (Average)"] + [f"Head {h}" for h in range(1, bundle["num_heads"] + 1)]
    default_head_idx = min(4, bundle["num_heads"])
    selected_head_label = st.selectbox(
        "Attention Head",
        options=head_options,
        index=default_head_idx,
    )
    inspect_chat_template = st.checkbox(
        "Inspect full chat template prompt",
        value=False,
        help=(
            "OFF (default): Inspect your raw prompt for clean tokens & heatmaps (e.g., What | is | AI | ?). "
            "ON: Inspect the exact <|im_start|> chat-formatted prompt sent during generation."
        ),
    )

    st.divider()
    st.markdown("### 💡 Quick Prompts")
    sample_prompts = [
        "What is AI?",
        "Explain Machine Learning",
        "Why is the sky blue?",
        "Write a haiku about Python",
    ]
    for sp in sample_prompts:
        if st.button(sp, key=f"sample_{sp}", use_container_width=True):
            st.session_state["prompt_input"] = sp

# ---------------------------------------------------------------------------
# Main Prompt Input & Generate Button
# ---------------------------------------------------------------------------
if "prompt_input" not in st.session_state:
    st.session_state["prompt_input"] = "What is AI?"

prompt_col, btn_col = st.columns([5, 1.3], vertical_alignment="bottom")
with prompt_col:
    user_prompt = st.text_input(
        "Enter your prompt / question",
        key="prompt_input",
        placeholder="e.g., Explain Machine Learning",
    )
with btn_col:
    generate_clicked = st.button("🚀 Generate", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Run Local Inference + X-Ray Forward Pass
# ---------------------------------------------------------------------------
if generate_clicked:
    cleaned_prompt = user_prompt.strip()
    if not cleaned_prompt:
        st.warning("Please enter a prompt or question before clicking Generate.")
    else:
        chat_formatted = build_chat_prompt(bundle["tokenizer"], cleaned_prompt)
        xray_text = chat_formatted if inspect_chat_template else cleaned_prompt

        with st.spinner("Step 1/2 — Running X-Ray forward pass (extracting embeddings, hidden states, attention, logits)..."):
            xray_result = inspect_forward_pass(
                bundle,
                text=xray_text,
                top_n_logits=15,
                temperature=temperature if temperature > 0 else 1.0,
            )

        st.info("Step 2/2 — Generating response token-by-token from local Qwen2.5-1.5B-Instruct server...")
        stream_box = st.empty()

        def _on_step(step_info: dict):
            safe_text = html.escape(step_info["cumulative_text"]).replace("\n", "<br>")
            stream_box.markdown(
                f'<div class="response-card"><strong>Generating (token {step_info["step"]}):</strong> '
                f'{safe_text}▌</div>',
                unsafe_allow_html=True,
            )

        gen_result = generate_with_trace(
            bundle,
            user_prompt=cleaned_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            on_step=_on_step,
        )
        stream_box.empty()

        st.session_state["xray_result"] = xray_result
        st.session_state["gen_result"] = gen_result
        st.session_state["last_prompt"] = cleaned_prompt
        st.session_state["last_chat_template_mode"] = inspect_chat_template
        st.success("Inference & X-Ray extraction complete! Explore every internal stage in the tabs below.")

# ---------------------------------------------------------------------------
# Display Core Flow Diagram
# ---------------------------------------------------------------------------
st.markdown(render_pipeline_html(), unsafe_allow_html=True)

xray_res = st.session_state.get("xray_result")
gen_res = st.session_state.get("gen_result")

if xray_res is None or gen_res is None:
    st.info("Enter a question above and click **🚀 Generate** to get a real response from `Qwen/Qwen2.5-1.5B-Instruct` and inspect every step inside the model.")
    st.stop()

if xray_res.get("truncated"):
    st.warning("Your prompt exceeded 128 tokens, so X-Ray matrices show the first 128 tokens. The generated response still used your full prompt.")

if st.session_state.get("last_chat_template_mode") != inspect_chat_template:
    st.caption(
        "Tip: You toggled **Inspect full chat template prompt**. Click **🚀 Generate** to refresh the X-Ray inspection view."
    )

# ---------------------------------------------------------------------------
# Main Tabs (PRD Section 5: Chat | Tokens | Embeddings | Attention | Layers | Logits | Generation)
# ---------------------------------------------------------------------------
tab_chat, tab_tokens, tab_embed, tab_attn, tab_layers, tab_logits, tab_gen = st.tabs(
    ["💬 Chat", "🧩 Tokens", "📐 Embeddings", "👁️ Attention", "🏗️ Layers", "📊 Logits", "⚡ Generation"]
)

tok_info = xray_res["tokenization"]
token_labels = tok_info["unique_labels"]
display_labels = tok_info["labels"]

# ========================== TAB 1: CHAT ==========================
with tab_chat:
    st.subheader("Prompt & Local Model Response")
    st.markdown(f"**Prompt:** `{gen_res['user_prompt']}`")
    safe_response = html.escape(gen_res["response_text"]).replace("\n", "<br>") if gen_res["response_text"] else "<em>(Empty response)</em>"
    st.markdown(
        f'<div class="response-card"><strong>Response ({MODEL_NAME}):</strong><br>{safe_response}</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Prompt Tokens (Chat)", gen_res["prompt_token_count"])
    m2.metric("Generated Tokens", len(gen_res["steps"]))
    m3.metric("Generation Time", f"{gen_res['elapsed_seconds']:.2f}s")
    m4.metric("Speed", f"{gen_res['tokens_per_second']:.1f} tok/s")
    m5.metric("Avg Token Prob.", f"{gen_res['avg_confidence'] * 100:.1f}%")

    with st.expander("Backend Execution Summary (What Just Happened?)", expanded=True):
        st.markdown(
            f"""
            1. **Input & Chat Template:** Wrapped your prompt into Qwen2.5's `<|im_start|>` instruct format ({gen_res['prompt_token_count']} tokens).
            2. **Tokenization:** Converted prompt text to integer Token IDs ({len(tok_info['token_ids'])} inspected tokens).
            3. **Embedding Lookup:** Mapped each Token ID to a **{xray_res['embeddings'].shape[1]}-dimensional vector**.
            4. **Transformer Pass:** Processed through **{bundle['num_layers']} layers** with **{bundle['num_heads']} attention heads** per layer (forward X-Ray pass took `{xray_res['forward_time_seconds']:.2f}s`).
            5. **Logits & Softmax:** Projected the final hidden state through the LM Head to **{bundle['vocab_size']:,} logits** and normalized via Softmax.
            6. **Autoregressive Generation:** Decoded **{len(gen_res['steps'])} tokens** one by one using KV caching (`temperature={gen_res['params']['temperature']}`, `top_k={gen_res['params']['top_k']}`, `top_p={gen_res['params']['top_p']}`, stop reason: `{gen_res['stop_reason']}`).
            """
        )

# ========================== TAB 2: TOKENS ==========================
with tab_tokens:
    st.subheader("Step 4 — Tokenization (`Input → Tokenizer → Tokens → Token IDs`)")
    st.markdown(render_pipeline_html("Tokenization"), unsafe_allow_html=True)
    st.markdown("")

    c1, c2 = st.columns(2)
    c1.metric("Token Count (Inspected)", len(tok_info["token_ids"]))
    c2.metric("Vocab Size", f"{bundle['vocab_size']:,}")

    st.markdown("**Tokens (`What | is | AI | ?`):**")
    st.markdown(render_token_chips_html(tok_info["rows"]), unsafe_allow_html=True)

    st.markdown("**Token IDs Sequence:**")
    st.code(" | ".join(str(tid) for tid in tok_info["token_ids"]), language=None)

    st.markdown("**Detailed Token Table:**")
    st.dataframe(pd.DataFrame(tok_info["rows"]), use_container_width=True, hide_index=True)

    with st.expander("View exact chat-formatted prompt sent to Qwen2.5-1.5B-Instruct"):
        st.code(gen_res["chat_prompt"], language="text")

# ========================== TAB 3: EMBEDDINGS ==========================
with tab_embed:
    st.subheader("Step 5 — Input Embeddings (`Token → Token ID → Embedding Vector`)")
    st.markdown(render_pipeline_html("Embeddings"), unsafe_allow_html=True)
    st.markdown("")

    emb = xray_res["embeddings"]
    e1, e2, e3 = st.columns(3)
    e1.metric("Embedding Matrix Shape", f"{emb.shape[0]} × {emb.shape[1]}")
    e2.metric("Embedding Dimension", emb.shape[1])
    e3.metric("Tokens Mapped", emb.shape[0])

    # Token selector for individual vector inspection
    chosen_tok_idx = st.selectbox(
        "Select a token to inspect its embedding vector",
        options=list(range(len(token_labels))),
        format_func=lambda idx: f"Position #{idx}: {token_labels[idx]} (ID {tok_info['token_ids'][idx]})",
    )
    vec = emb[chosen_tok_idx]
    stats = compute_vector_stats(vec)

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Min", f"{stats['min']:.4f}")
    s2.metric("Max", f"{stats['max']:.4f}")
    s3.metric("Mean", f"{stats['mean']:.5f}")
    s4.metric("Std Dev", f"{stats['std']:.4f}")
    s5.metric("L2 Norm", f"{stats['l2_norm']:.4f}")

    with st.expander(f"Raw embedding vector values for `{token_labels[chosen_tok_idx]}` (first 64 of {stats['dim']} dims)", expanded=False):
        preview = np.round(vec[:64], 5).tolist()
        st.write(preview)

    col_pca, col_heat = st.columns(2)
    with col_pca:
        if emb.shape[0] < 2:
            st.info("Enter a prompt with at least 2 tokens to compute a meaningful 2D PCA plot.")
        coords, var_ratios = run_pca_2d(emb)
        fig_pca = plot_embedding_pca(coords, token_labels, var_ratios)
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_heat:
        fig_emb_heat = plot_embedding_vector_heatmap(emb, token_labels, max_dims=64)
        st.plotly_chart(fig_emb_heat, use_container_width=True)

# ========================== TAB 4: ATTENTION ==========================
with tab_attn:
    st.subheader("Step 7 — Self-Attention Visualization")
    st.markdown(render_pipeline_html("Attention"), unsafe_allow_html=True)
    st.markdown("")

    if not xray_res["has_attentions"]:
        st.error("Attention weights were not returned by the model. Ensure `attn_implementation='eager'` is enabled.")
    else:
        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            st.info(f"**Active Layer:** Layer {selected_layer} of {bundle['num_layers']} (change in sidebar)")
        with ctrl2:
            st.info(f"**Active Head:** {selected_head_label} of {bundle['num_heads']} (change in sidebar)")

        layer_attn = xray_res["attentions"][selected_layer - 1]  # shape: (num_heads, seq_len, seq_len)
        if selected_head_label == "All Heads (Average)":
            attn_matrix = np.mean(layer_attn, axis=0)
            head_desc = "Average Across All Heads"
        else:
            head_idx = int(selected_head_label.split()[-1]) - 1
            attn_matrix = layer_attn[head_idx]
            head_desc = selected_head_label

        fig_attn = plot_attention_heatmap(attn_matrix, token_labels, selected_layer, head_desc)
        st.plotly_chart(fig_attn, use_container_width=True)

        st.caption(
            "How to read this heatmap: Each row is a **query token** looking back at earlier **key tokens** "
            "(upper-right triangle is masked to 0 because Qwen2.5 is a causal/autoregressive decoder). "
            "Darker blue = stronger attention weight."
        )

        # Show top attention relationships (for last token or all tokens)
        st.markdown("**Strongest Attention Connections in This Layer & Head:**")
        pairs = []
        seq_len = attn_matrix.shape[0]
        for q in range(seq_len):
            for k in range(q + 1):
                pairs.append(
                    {
                        "Query Token (from)": f"#{q} {display_labels[q]}",
                        "Key Token (attends to)": f"#{k} {display_labels[k]}",
                        "Weight": float(attn_matrix[q, k]),
                        "Weight (%)": f"{attn_matrix[q, k] * 100:.2f}%",
                    }
                )
        pairs_sorted = sorted(pairs, key=lambda r: r["Weight"], reverse=True)[:10]
        st.dataframe(
            pd.DataFrame(pairs_sorted)[["Query Token (from)", "Key Token (attends to)", "Weight (%)"]],
            use_container_width=True,
            hide_index=True,
        )

# ========================== TAB 5: LAYERS (Steps 6 & 8) ==========================
with tab_layers:
    st.subheader("Steps 6 & 8 — Transformer Architecture & Hidden States")
    st.markdown(render_pipeline_html("Transformer Layers"), unsafe_allow_html=True)
    st.markdown("")

    # Quick preset buttons matching PRD Step 8 (Layer 1, Layer 10, Layer 20, Layer 28)
    preset_layers = [1, 10, 20, bundle["num_layers"]]
    preset_layers = sorted({min(bundle["num_layers"], max(1, p)) for p in preset_layers})
    if "layer_inspect_choice" not in st.session_state:
        st.session_state["layer_inspect_choice"] = selected_layer

    st.markdown("**Quick Hidden-State Layer Selector (PRD Step 8):**")
    btn_cols = st.columns(len(preset_layers) + 1)
    for idx, p_layer in enumerate(preset_layers):
        if btn_cols[idx].button(f"Layer {p_layer}", key=f"preset_l_{p_layer}", use_container_width=True):
            st.session_state["layer_inspect_choice"] = p_layer
    if btn_cols[-1].button(f"Use Sidebar (L{selected_layer})", key="preset_sidebar", use_container_width=True):
        st.session_state["layer_inspect_choice"] = selected_layer

    active_layer = st.session_state["layer_inspect_choice"]
    hs_matrix = xray_res["hidden_states"][active_layer]  # 0=embeddings, 1..28=layers
    hs_stats = xray_res["layer_stats"][active_layer]

    left_col, right_col = st.columns([1.05, 1.95])
    with left_col:
        st.markdown("**Model Architecture Flow:**")
        st.markdown(
            render_architecture_html(
                num_layers=bundle["num_layers"],
                selected_layer=active_layer,
                hidden_size=bundle["hidden_size"],
                num_heads=bundle["num_heads"],
            ),
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(f"**Hidden State Statistics — Layer {active_layer}** (`shape: {hs_matrix.shape[0]} × {hs_matrix.shape[1]}`)")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Mean L2 Norm", f"{hs_stats['mean_l2_norm']:.2f}")
        h2.metric("Mean", f"{hs_stats['mean']:.4f}")
        h3.metric("Std Dev", f"{hs_stats['std']:.4f}")
        h4.metric("Max |val|", f"{max(abs(hs_stats['min']), abs(hs_stats['max'])):.2f}")

        if hs_matrix.shape[0] >= 2:
            hs_coords, hs_var = run_pca_2d(hs_matrix)
            st.plotly_chart(
                plot_hidden_states_pca(hs_coords, token_labels, hs_var, f"Layer {active_layer}"),
                use_container_width=True,
            )
        else:
            st.info("Need at least 2 tokens for hidden-state 2D PCA projection.")

        st.plotly_chart(
            plot_layer_norms(xray_res["layer_stats"], selected_layer=active_layer),
            use_container_width=True,
        )

# ========================== TAB 6: LOGITS (Step 9) ==========================
with tab_logits:
    st.subheader("Step 9 — Logits & Softmax Probabilities (`Hidden State → LM Head → Logits → Softmax → Probabilities`)")
    st.markdown(render_pipeline_html("Logits"), unsafe_allow_html=True)
    st.markdown("")

    # Recompute softmax live when the user adjusts Temperature in the sidebar!
    live_temp = temperature if temperature > 0 else 1.0
    top_preds, live_entropy = _extract_top_predictions(
        bundle["tokenizer"], xray_res["last_logits"], temperature=live_temp, top_n=15
    )

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Total Vocab Logits", f"{bundle['vocab_size']:,}")
    l2.metric("Top Predicted Token", f"{top_preds[0]['label']}")
    l3.metric("Top-1 Probability", f"{top_preds[0]['probability'] * 100:.2f}%")
    l4.metric("Entropy (nats)", f"{live_entropy:.2f}")

    st.caption(
        f"Showing next-token prediction right after the last inspected token **`{display_labels[-1]}`** "
        f"(using live Temperature = `{temperature:.2f}`)."
    )

    mode = st.radio(
        "Bar Chart Metric",
        options=["Softmax Probability (%)", "Raw Logit Score"],
        horizontal=True,
    )
    value_mode = "probability" if "Probability" in mode else "logit"
    chart_title = (
        f"Top 15 Next-Token Probabilities (Temperature = {temperature:.2f})"
        if value_mode == "probability"
        else "Top 15 Raw Next-Token Logits (Before Softmax)"
    )
    st.plotly_chart(
        plot_logits_bar_chart(top_preds, value_mode=value_mode, title=chart_title),
        use_container_width=True,
    )

    st.markdown("**Top Predictions Table:**")
    logits_df = pd.DataFrame(
        [
            {
                "Rank": p["rank"],
                "Token": p["label"],
                "Token ID": p["token_id"],
                "Raw Logit": round(p["logit"], 4),
                "Raw Prob. (%)": round(p["raw_probability"] * 100, 3),
                f"Temp ({live_temp:.2f}) Prob. (%)": round(p["probability"] * 100, 3),
            }
            for p in top_preds
        ]
    )
    st.dataframe(logits_df, use_container_width=True, hide_index=True)

# ========================== TAB 7: GENERATION (Step 10) ==========================
with tab_gen:
    st.subheader("Step 10 — Token-by-Token Generation (`Prompt → Token 1 → Token 2 → ... → Final Response`)")
    st.markdown(render_pipeline_html("Next Token"), unsafe_allow_html=True)
    st.markdown("")

    steps = gen_res["steps"]
    if not steps:
        st.warning("No tokens were generated.")
    else:
        st.markdown(f"**Prompt:** `{gen_res['user_prompt']}`")
        g_idx = st.slider(
            "Scrub through generation step-by-step",
            min_value=1,
            max_value=len(steps),
            value=len(steps),
            step=1,
        )
        current_step = steps[g_idx - 1]

        s_col1, s_col2 = st.columns([1.15, 1.35])
        with s_col1:
            st.markdown(f"**Text Built Up Through Step {g_idx}:**")
            safe_cum = html.escape(current_step["cumulative_text"]).replace("\n", "<br>")
            st.markdown(
                f'<div class="response-card">{safe_cum}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"- **Chosen Token:** `{current_step['label']}` (ID `{current_step['token_id']}`)\n"
                f"- **Chosen Probability:** `{current_step['probability'] * 100:.2f}%`\n"
                f"- **Raw Logit:** `{current_step['logit']:.3f}`\n"
                f"- **Perplexity (overall):** `{gen_res['perplexity']:.2f}`"
            )

        with s_col2:
            st.plotly_chart(plot_step_candidates(current_step), use_container_width=True)

        st.markdown("**Progressive Response Build-Up (First 20 Steps):**")
        preview_steps = steps[:20]
        build_html = "".join(
            f'<div class="step-box"><span class="step-arrow">→</span>'
            f'<strong>[Step {s["step"]}]</strong> {html.escape(s["cumulative_text"])} '
            f'<span style="color:#64748B;font-size:11.5px;">(+{html.escape(s["label"])}, {s["probability"]*100:.1f}%)</span></div>'
            for s in preview_steps
        )
        if len(steps) > 20:
            build_html += f'<div class="step-box" style="color:#64748B;">… ({len(steps) - 20} more generated tokens shown in table below)</div>'
        st.markdown(build_html, unsafe_allow_html=True)

        with st.expander("Full Step-by-Step Generation Log Table", expanded=False):
            step_df = pd.DataFrame(
                [
                    {
                        "Step": s["step"],
                        "Token": s["label"],
                        "Token ID": s["token_id"],
                        "Logit": round(s["logit"], 3),
                        "Prob. (%)": round(s["probability"] * 100, 2),
                        "Cumulative Text": s["cumulative_text"],
                    }
                    for s in steps
                ]
            )
            st.dataframe(step_df, use_container_width=True, hide_index=True)
