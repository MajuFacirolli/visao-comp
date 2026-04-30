"""
app.py - Interface Streamlit do Detector de Ferrugem em Parafusos
"""

import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from detector import RustParams, detect_rust
from utils import (
    bgr_to_displayable,
    classify_rust,
    draw_result_overlay,
    load_image_from_bytes,
    overlay_mask,
    resize_for_display,
)

# ─────────────────────────────────────────────
#  Configuração da página
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Detector de Ferrugem em Parafusos",
    page_icon="🔩",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  CSS personalizado
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

        html, body, .stApp {
            background-color: #0a0d14;
            font-family: 'Inter', sans-serif;
        }

        /* Esconde sidebar toggle */
        [data-testid="collapsedControl"] { display: none; }

        .main-title {
            font-size: 2.4rem;
            font-weight: 900;
            background: linear-gradient(135deg, #f97316 0%, #ef4444 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.25rem;
            letter-spacing: -0.5px;
        }
        .subtitle {
            text-align: center;
            color: #64748b;
            font-size: 0.95rem;
            margin-bottom: 2.5rem;
        }

        /* Upload zone */
        [data-testid="stFileUploader"] {
            background: #111827;
            border: 2px dashed #1e3a5f;
            border-radius: 14px;
            padding: 1rem;
            transition: border-color 0.2s;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: #f97316;
        }

        /* Card de resultado */
        .result-card {
            background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
            border: 1px solid #1e293b;
            border-radius: 16px;
            padding: 1.6rem 2rem;
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .result-pct {
            font-size: 3.8rem;
            font-weight: 900;
            color: #f97316;
            line-height: 1;
        }
        .result-label {
            font-size: 1.5rem;
            font-weight: 700;
            margin-top: 0.4rem;
        }
        .result-detail {
            color: #475569;
            font-size: 0.82rem;
            margin-top: 0.6rem;
        }

        /* Barra de progresso */
        .progress-wrap {
            background: #1e293b;
            border-radius: 999px;
            height: 20px;
            overflow: hidden;
            margin-top: 1rem;
        }
        .progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #f97316, #ef4444);
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 8px;
            font-size: 0.68rem;
            color: white;
            font-weight: 700;
            transition: width 0.5s ease;
        }

        /* Divisor de seção */
        .section-label {
            color: #94a3b8;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin: 1.2rem 0 0.4rem;
        }

        /* Badges de pipeline */
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: 0.8rem 0 1.5rem;
            justify-content: center;
        }
        .badge {
            background: #1e293b;
            color: #94a3b8;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid #334155;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Cabeçalho
# ─────────────────────────────────────────────
st.markdown('<h1 class="main-title">🔩 Detector de Ferrugem</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Visão computacional clássica · OpenCV · Morfologia Matemática</p>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Upload
# ─────────────────────────────────────────────
uploaded = st.file_uploader(
    "Selecione uma foto do parafuso",
    type=["jpg", "jpeg", "png", "bmp", "webp", "jfif"],
    label_visibility="collapsed",
)

# ─────────────────────────────────────────────
#  Processamento
# ─────────────────────────────────────────────
if uploaded:
    image_bgr = load_image_from_bytes(uploaded.read())

    if image_bgr is None:
        st.error("❌ Não foi possível decodificar a imagem. Tente outro arquivo.")
        st.stop()

    image_proc = resize_for_display(image_bgr, max_dim=800)

    with st.spinner("🔍 Analisando ferrugem..."):
        result = detect_rust(image_proc, RustParams())

    label, label_color = classify_rust(result.percentage)

    # Cores por nível
    level_colors = {
        "Sem Ferrugem": "#22c55e",
        "Pouca":        "#eab308",
        "Moderada":     "#f97316",
        "Severa":       "#ef4444",
    }
    lvl_color  = level_colors.get(label, "#f97316")
    pct        = result.percentage
    bar_width  = f"{min(pct, 100):.1f}%"

    # ── Card de resultado ──
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-pct">{pct:.1f}%</div>
            <div class="result-label" style="color:{lvl_color}">{label}</div>
            <div class="result-detail">
                Parafuso: {result.bolt_area:,} px²&nbsp;&nbsp;·&nbsp;&nbsp;
                Ferrugem: {result.rust_area:,} px²
            </div>
            <div class="progress-wrap">
                <div class="progress-fill" style="width:{bar_width}">{bar_width}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Imagens: original | resultado ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-label">Original</p>', unsafe_allow_html=True)
        st.image(bgr_to_displayable(image_proc), use_container_width=True)
    with col2:
        rust_overlay = overlay_mask(
            image_proc, result.mask_rust_final, color=(0, 80, 230)
        )
        rust_overlay = draw_result_overlay(
            rust_overlay, pct, label, label_color,
            bolt_area=result.bolt_area, rust_area=result.rust_area,
        )
        st.markdown('<p class="section-label">Ferrugem detectada</p>', unsafe_allow_html=True)
        st.image(bgr_to_displayable(rust_overlay), use_container_width=True)

    # ── Imagens do pipeline ──
    st.markdown('<p class="section-label">Pipeline intermediário</p>', unsafe_allow_html=True)

    pipeline_keys = [
        "Pré-processado", "Máscara HSV", "Máscara LAB",
        "Máscara Combinada", "Após Morfologia",
        "Máscara do Parafuso", "Ferrugem Final",
    ]
    pipeline_keys = [k for k in pipeline_keys if k in result.debug_images]

    for i in range(0, len(pipeline_keys), 3):
        chunk = pipeline_keys[i: i + 3]
        cols  = st.columns(3)
        for col, key in zip(cols, chunk):
            img = result.debug_images[key]
            if len(img.shape) == 2:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img_rgb = bgr_to_displayable(img)
            with col:
                st.markdown(
                    f"<p style='color:#475569;font-size:0.72rem;margin-bottom:4px'>{key}</p>",
                    unsafe_allow_html=True,
                )
                st.image(img_rgb, use_container_width=True)

    # ── Download ──
    st.markdown("---")
    result_pil = Image.fromarray(bgr_to_displayable(rust_overlay))
    buf = io.BytesIO()
    result_pil.save(buf, format="PNG")
    st.download_button(
        label="⬇️ Baixar resultado",
        data=buf.getvalue(),
        file_name="resultado_ferrugem.png",
        mime="image/png",
        use_container_width=True,
    )

else:
    # ── Estado vazio ──
    st.markdown(
        """
        <div style="
            text-align:center;
            padding: 3.5rem 2rem;
            background: #111827;
            border-radius: 16px;
            border: 2px dashed #1e293b;
            margin-top: 1rem;
        ">
            <div style="font-size:4rem">🔩</div>
            <h3 style="color:#f1f5f9; margin:0.6rem 0 0.3rem">Nenhuma imagem selecionada</h3>
            <p style="color:#475569; margin:0">
                Faça o upload de uma foto de parafuso para iniciar a análise.
            </p>
            <p style="color:#334155; font-size:0.78rem; margin-top:0.8rem">
                JPG · PNG · BMP · JFIF · WEBP
            </p>
        </div>

        <div class="badge-row" style="margin-top:1.5rem">
            <span class="badge">Filtro Bilateral</span>
            <span class="badge">CLAHE</span>
            <span class="badge">Segmentação HSV</span>
            <span class="badge">Segmentação LAB</span>
            <span class="badge">Opening / Closing</span>
            <span class="badge">Top-hat</span>
            <span class="badge">Black-hat</span>
            <span class="badge">Gradiente Morfológico</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
