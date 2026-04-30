"""
utils.py - Funções auxiliares para o Detector de Ferrugem em Parafusos

Contém helpers de visualização, conversão de cores e cálculos de métricas.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ─────────────────────────────────────────────
#  Constantes de classificação
# ─────────────────────────────────────────────
RUST_LEVELS = [
    (0.0,  "Sem Ferrugem",  (60, 200, 60)),    # verde
    (5.0,  "Pouca",         (60, 200, 220)),   # amarelo-esverdeado
    (20.0, "Moderada",      (30, 140, 240)),   # laranja
    (50.0, "Severa",        (30,  40, 230)),   # vermelho
]


def classify_rust(percentage: float) -> Tuple[str, Tuple[int, int, int]]:
    """
    Classifica o nível de ferrugem com base na porcentagem de área.

    Limites (% da área do parafuso):
      0–5%   → Sem Ferrugem
      5–20%  → Pouca
      20–50% → Moderada
      >50%   → Severa

    Returns:
        (label: str, cor BGR)
    """
    for threshold, label, color in reversed(RUST_LEVELS):
        if percentage >= threshold:
            return label, color
    return RUST_LEVELS[0][1], RUST_LEVELS[0][2]


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Sobrepõe uma máscara binária colorida sobre a imagem original com transparência.

    Args:
        image: Imagem BGR original (H, W, 3).
        mask:  Máscara binária (H, W) com 0/255.
        color: Cor BGR da sobreposição (padrão: vermelho).
        alpha: Opacidade da sobreposição (0=transparente, 1=opaco).

    Returns:
        Imagem resultante com a máscara aplicada.
    """
    output = image.copy()
    colored = np.zeros_like(image, dtype=np.uint8)
    colored[:] = color  # preenche toda a camada com a cor escolhida

    # Aplica a cor apenas onde a máscara está ativa
    mask_bool = mask.astype(bool)
    output[mask_bool] = cv2.addWeighted(
        image, 1 - alpha, colored, alpha, 0
    )[mask_bool]

    # Desenha borda da máscara para melhor visibilidade
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, color, 2)

    return output


def draw_result_overlay(
    image: np.ndarray,
    percentage: float,
    label: str,
    label_color: Tuple[int, int, int],
    bolt_area: int = 0,
    rust_area: int = 0,
) -> np.ndarray:
    """
    Desenha um painel semitransparente com os resultados na imagem.

    Args:
        image:       Imagem BGR de entrada.
        percentage:  Porcentagem de ferrugem calculada.
        label:       Classificação textual (ex: 'Moderada').
        label_color: Cor BGR para o texto da classificação.
        bolt_area:   Área total do parafuso em pixels (opcional).
        rust_area:   Área enferrujada em pixels (opcional).

    Returns:
        Imagem com o painel de resultados desenhado.
    """
    h, w = image.shape[:2]
    output = image.copy()

    # ── Painel de fundo semitransparente ──
    panel_h = 110
    panel = output[:panel_h, :].copy()
    cv2.rectangle(panel, (0, 0), (w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.6, output[:panel_h, :], 0.4, 0, output[:panel_h, :])

    # ── Textos ──
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(output, f"Ferrugem: {percentage:.1f}%", (10, 32),
                font, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, f"Nivel: {label}", (10, 65),
                font, 0.75, label_color, 2, cv2.LINE_AA)

    if bolt_area > 0:
        cv2.putText(output, f"Area parafuso: {bolt_area} px²", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(output, f"Area ferrugem: {rust_area} px²", (220, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return output


def resize_for_display(image: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """
    Redimensiona a imagem mantendo a proporção, limitando a dimensão máxima.

    Args:
        image:   Imagem de entrada.
        max_dim: Dimensão máxima (largura ou altura) em pixels.

    Returns:
        Imagem redimensionada.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def stack_images_grid(images: list, labels: list, cols: int = 3) -> np.ndarray:
    """
    Organiza uma lista de imagens em uma grade com legendas.

    Todas as imagens são redimensionadas para o mesmo tamanho (primeira imagem).
    Imagens em escala de cinza são convertidas para BGR.

    Args:
        images: Lista de arrays numpy (BGR ou cinza).
        labels: Lista de strings com as legendas.
        cols:   Número de colunas na grade.

    Returns:
        Imagem composta com a grade.
    """
    if not images:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    # Padroniza tamanho com base na primeira imagem
    h, w = images[0].shape[:2]
    cell_h, cell_w = max(h, 240), max(w, 320)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cells = []
    for img, lbl in zip(images, labels):
        # Converte para BGR se necessário
        if len(img.shape) == 2:
            cell = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            cell = img.copy()

        cell = cv2.resize(cell, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

        # Adiciona fundo preto para legenda
        legend_h = 24
        canvas = np.zeros((cell_h + legend_h, cell_w, 3), dtype=np.uint8)
        canvas[:cell_h] = cell
        cv2.putText(canvas, lbl, (4, cell_h + 17),
                    font, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
        cells.append(canvas)

    # Preenche a grade com células vazias se necessário
    rows = (len(cells) + cols - 1) // cols
    while len(cells) < rows * cols:
        cells.append(np.zeros_like(cells[0]))

    # Monta a grade
    rows_imgs = []
    for r in range(rows):
        row_cells = cells[r * cols: (r + 1) * cols]
        rows_imgs.append(np.hstack(row_cells))
    return np.vstack(rows_imgs)


def bgr_to_displayable(image_bgr: np.ndarray) -> np.ndarray:
    """
    Converte imagem BGR (OpenCV) para RGB (Streamlit/Matplotlib).

    Args:
        image_bgr: Array numpy em formato BGR.

    Returns:
        Array numpy em formato RGB.
    """
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_image_from_bytes(data: bytes) -> Optional[np.ndarray]:
    """
    Decodifica bytes de imagem para um array numpy BGR.

    Args:
        data: Bytes brutos da imagem (JPEG, PNG, etc.).

    Returns:
        Array numpy BGR ou None em caso de falha.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img
