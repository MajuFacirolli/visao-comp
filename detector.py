"""
detector.py - Núcleo do pipeline de detecção de ferrugem

Implementa as etapas clássicas de processamento de imagem:
  1. Pré-processamento
  2. Detecção do parafuso (segmentação do objeto principal)
  3. Segmentação de ferrugem por cor (espaços HSV e LAB)
  4. Limpeza morfológica robusta
  5. Cálculo de porcentagem de área
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict


# ─────────────────────────────────────────────
#  Estrutura de parâmetros configuráveis
# ─────────────────────────────────────────────
@dataclass
class RustParams:
    """
    Agrupa todos os parâmetros ajustáveis do pipeline de detecção.
    Os valores padrão foram calibrados para parafusos em fundo claro.
    """

    # ── Faixa HSV da ferrugem (laranja / marrom / vermelho enferrujado) ──
    # Vermelho baixo (0–15°)
    hsv_rust_h_low1: int  = 0
    hsv_rust_h_high1: int = 15
    # Vermelho alto (160–180°)
    hsv_rust_h_low2: int  = 160
    hsv_rust_h_high2: int = 180
    # Laranja / marrom (15–30°)
    hsv_rust_h_low3: int  = 15
    hsv_rust_h_high3: int = 30
    # Saturação e valor mínimos para ferrugem
    hsv_rust_s_min: int   = 55
    hsv_rust_v_min: int   = 40

    # ── Canal 'a' no espaço LAB (positivo = vermelho/laranja) ──
    lab_a_min: int        = 135   # lab_a > 128 indica componente avermelhada
    lab_b_min: int        = 138   # lab_b > 128 indica amarelado (marrom/laranja)

    # ── Kernel morfológico (em pixels) ──
    morph_kernel_size: int = 5    # tamanho do elemento estruturante

    # ── Limiar mínimo de área (em pixels²) para filtrar ruídos ──
    min_rust_area: int     = 150  # contornos menores que isso são descartados

    # ── Parâmetros de detecção do parafuso ──
    bolt_min_area_ratio: float = 0.01   # % mínima da imagem para ser "o parafuso"
    bolt_saturation_max: int   = 90     # saturação máxima do metal (baixa = cinza)
    bolt_value_min: int        = 30     # brilho mínimo do metal


# ─────────────────────────────────────────────
#  Resultado completo da detecção
# ─────────────────────────────────────────────
@dataclass
class RustResult:
    """Contém todas as saídas intermediárias e finais do pipeline."""

    percentage: float = 0.0
    bolt_area: int    = 0
    rust_area: int    = 0

    # Máscaras intermediárias (todas uint8, 0 ou 255)
    mask_hsv: Optional[np.ndarray]         = None
    mask_lab: Optional[np.ndarray]         = None
    mask_combined: Optional[np.ndarray]    = None
    mask_morph: Optional[np.ndarray]       = None   # após limpeza morfológica
    mask_bolt: Optional[np.ndarray]        = None   # região do parafuso
    mask_rust_final: Optional[np.ndarray]  = None   # ferrugem dentro do parafuso

    # Imagem pré-processada
    preprocessed: Optional[np.ndarray]    = None

    # Imagens intermediárias para exibição
    debug_images: Dict[str, np.ndarray]   = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
#  ETAPA 1 – Pré-processamento
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Pré-processa a imagem para melhorar a detecção de ferrugem.

    Etapas:
      1. Suavização com filtro bilateral – remove ruído preservando bordas.
         (O filtro bilateral é superior ao gaussiano para segmentação por cor
          porque mantém as transições cromáticas nítidas.)
      2. Equalização adaptativa do histograma (CLAHE) no canal L do LAB –
         melhora o contraste local sem saturar o restante da imagem.

    Args:
        image: Imagem BGR de entrada.

    Returns:
        Imagem BGR pré-processada.
    """
    # ── Filtro bilateral: d=9, sigmaColor=75, sigmaSpace=75 ──
    # d=9 → vizinhança de 9 pixels; sigmas controlam a suavização de cor/espaço.
    blurred = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)

    # ── CLAHE no canal L do espaço LAB ──
    # Divide a imagem em ladrilhos (8x8) e equaliza o histograma localmente,
    # preservando a naturalidade das cores e realçando texturas de ferrugem.
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)

    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  ETAPA 2 – Segmentação de ferrugem por cor
# ═══════════════════════════════════════════════════════════════════════════════
def segment_rust_hsv(image: np.ndarray, p: RustParams) -> np.ndarray:
    """
    Segmenta regiões de ferrugem usando o espaço de cores HSV.

    Por que HSV?
      • O canal H (matiz) isola a cor independentemente de iluminação.
      • Ferrugem tipicamente ocorre em H ∈ [0°,15°] (vermelho) e [15°,30°] (laranja/marrom).
      • O vermelho "envolve" o eixo 180°, então usamos duas faixas.

    Args:
        image: Imagem BGR pré-processada.
        p:     Parâmetros de detecção.

    Returns:
        Máscara binária (255 = ferrugem detectada pelo HSV).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Faixa 1: vermelho na parte baixa do espectro (0° – 15°)
    lo1 = np.array([p.hsv_rust_h_low1, p.hsv_rust_s_min, p.hsv_rust_v_min])
    hi1 = np.array([p.hsv_rust_h_high1, 255, 255])
    m1 = cv2.inRange(hsv, lo1, hi1)

    # Faixa 2: vermelho na parte alta (160° – 180°)
    lo2 = np.array([p.hsv_rust_h_low2, p.hsv_rust_s_min, p.hsv_rust_v_min])
    hi2 = np.array([p.hsv_rust_h_high2, 255, 255])
    m2 = cv2.inRange(hsv, lo2, hi2)

    # Faixa 3: laranja / marrom (15° – 30°)
    lo3 = np.array([p.hsv_rust_h_low3, p.hsv_rust_s_min, p.hsv_rust_v_min])
    hi3 = np.array([p.hsv_rust_h_high3, 255, 255])
    m3 = cv2.inRange(hsv, lo3, hi3)

    # Une as três faixas com OR lógico
    return cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)


def segment_rust_lab(image: np.ndarray, p: RustParams) -> np.ndarray:
    """
    Segmenta regiões de ferrugem usando o espaço de cores LAB.

    Por que LAB?
      • O canal 'a' vai de verde (0) a vermelho (255): ferrugem tem 'a' alto.
      • O canal 'b' vai de azul (0) a amarelo (255): ferrugem tem 'b' alto (marrom/laranja).
      • Juntos, 'a' alto + 'b' alto = tons quentes = ferrugem.

    Args:
        image: Imagem BGR pré-processada.
        p:     Parâmetros de detecção.

    Returns:
        Máscara binária (255 = ferrugem detectada pelo LAB).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    # Limiar no canal 'a': acima de lab_a_min (128 = neutro, >128 = vermelho)
    mask_a = cv2.threshold(a_ch, p.lab_a_min, 255, cv2.THRESH_BINARY)[1]

    # Limiar no canal 'b': acima de lab_b_min (128 = neutro, >128 = amarelo)
    mask_b = cv2.threshold(b_ch, p.lab_b_min, 255, cv2.THRESH_BINARY)[1]

    # Exige ambas as condições (AND): região deve ser avermelhada E amarelada
    return cv2.bitwise_and(mask_a, mask_b)


# ═══════════════════════════════════════════════════════════════════════════════
#  ETAPA 3 – Limpeza morfológica
# ═══════════════════════════════════════════════════════════════════════════════
def morphological_cleanup(mask: np.ndarray, kernel_size: int = 5) -> Tuple[np.ndarray, Dict]:
    """
    Aplica uma sequência rigorosa de transformações morfológicas para refinar
    a máscara de ferrugem, eliminando ruído e preenchendo lacunas.

    Transformações aplicadas (em ordem):
      1. Opening (erosão + dilatação):
           Remove pequenas manchas isoladas (sal-e-pimenta).
           O elemento estruturante "varre" a máscara, mantendo apenas
           regiões maiores que o kernel.

      2. Closing (dilatação + erosão):
           Fecha pequenos buracos internos nas regiões detectadas.
           Conecta componentes próximas que deveriam ser contínuas.

      3. Dilatação extra:
           Expande ligeiramente as regiões remanescentes para cobrir
           bordas de ferrugem que possam ter sido cortadas.

      4. Erosão final:
           Corrige o excesso causado pela dilatação, refinando os contornos.

      5. Top-hat (imagem - opening):
           Realça estruturas brilhantes menores que o kernel.
           Útil para capturar pontos isolados de ferrugem mais clara.

      6. Black-hat (closing - imagem):
           Realça estruturas escuras menores que o kernel.
           Útil para detectar manchas de ferrugem mais escura (oxidação avançada).

      7. Gradiente morfológico (dilatação - erosão):
           Detecta as bordas das regiões de ferrugem.
           Usado aqui como máscara auxiliar de refinamento.

      8. Fusão final: combina os resultados de top-hat e black-hat à máscara
         principal, garantindo máxima cobertura das manchas de ferrugem.

    Args:
        mask:        Máscara binária combinada (HSV + LAB).
        kernel_size: Tamanho do elemento estruturante quadrado (ímpar).

    Returns:
        (mascara_refinada, dicionário com etapas intermediárias)
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    kernel      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    kernel_big  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1))

    # 1. Opening – limpa ruído pontual
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # 2. Closing – fecha buracos e conecta manchas próximas
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=3)

    # 3. Dilatação extra – expande regiões para cobrir bordas
    dilated = cv2.dilate(closed, kernel, iterations=2)

    # 4. Erosão final – refina os contornos expandidos
    eroded = cv2.erode(dilated, kernel, iterations=1)

    # 5. Top-hat – captura pontos de ferrugem clara não detectados
    tophat = cv2.morphologyEx(mask, cv2.MORPH_TOPHAT, kernel_big)
    _, tophat_bin = cv2.threshold(tophat, 30, 255, cv2.THRESH_BINARY)

    # 6. Black-hat – captura manchas de ferrugem escura
    blackhat = cv2.morphologyEx(mask, cv2.MORPH_BLACKHAT, kernel_big)
    _, blackhat_bin = cv2.threshold(blackhat, 30, 255, cv2.THRESH_BINARY)

    # 7. Gradiente morfológico – bordas da máscara (auxiliar de visualização)
    gradient = cv2.morphologyEx(eroded, cv2.MORPH_GRADIENT, kernel)

    # 8. Fusão: máscara principal ∪ top-hat ∪ black-hat
    enriched = cv2.bitwise_or(eroded, tophat_bin)
    # (black-hat geralmente captura sombras; usamos com peso menor)
    enriched = cv2.bitwise_or(enriched, blackhat_bin)

    # Closing final para unir fragmentos gerados pela fusão
    final = cv2.morphologyEx(enriched, cv2.MORPH_CLOSE, kernel, iterations=2)

    debug = {
        "1_opened":    opened,
        "2_closed":    closed,
        "3_dilated":   dilated,
        "4_eroded":    eroded,
        "5_tophat":    tophat_bin,
        "6_blackhat":  blackhat_bin,
        "7_gradient":  gradient,
        "8_final":     final,
    }

    return final, debug


# ═══════════════════════════════════════════════════════════════════════════════
#  ETAPA 4 – Detecção da máscara do parafuso
# ═══════════════════════════════════════════════════════════════════════════════
def detect_bolt_mask(image: np.ndarray, p: RustParams) -> np.ndarray:
    """
    Detecta a região do parafuso na imagem usando múltiplas estratégias:

    Estratégia A – Binarização por saturação (metal cinza):
      Metal limpo tem baixa saturação no HSV. Segmentando os pixels com
      saturação < bolt_saturation_max e brilho > bolt_value_min, obtemos
      a região do parafuso excluindo o fundo.

    Estratégia B – Maior contorno (fallback):
      Se a estratégia A falhar (ex: fundo também cinza), pega o maior
      contorno da imagem binarizada como aproximação do parafuso.

    A fusão das duas estratégias cobre a maioria dos cenários de fundo
    simples (branco, cinza, bege).

    Args:
        image: Imagem BGR pré-processada.
        p:     Parâmetros de detecção.

    Returns:
        Máscara binária (255 = região do parafuso).
    """
    h_img, w_img = image.shape[:2]
    total_pixels = h_img * w_img

    # ── Estratégia A: metal tem baixa saturação ──
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)

    # Pixels com saturação baixa E brilho razoável = metal ou fundo claro
    mask_low_sat = cv2.inRange(
        hsv,
        np.array([0, 0, p.bolt_value_min]),
        np.array([180, p.bolt_saturation_max, 255]),
    )

    # Remove bordas extremas (provavelmente fundo)
    border = int(min(h_img, w_img) * 0.05)
    frame_mask = np.zeros_like(mask_low_sat)
    cv2.rectangle(frame_mask, (border, border),
                  (w_img - border, h_img - border), 255, -1)
    mask_low_sat = cv2.bitwise_and(mask_low_sat, frame_mask)

    # ── Limpeza morfológica da máscara do parafuso ──
    ksize = max(7, p.morph_kernel_size * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bolt_clean = cv2.morphologyEx(mask_low_sat, cv2.MORPH_OPEN, kernel, iterations=2)
    bolt_clean = cv2.morphologyEx(bolt_clean, cv2.MORPH_CLOSE, kernel, iterations=4)
    bolt_clean = cv2.dilate(bolt_clean, kernel, iterations=2)

    # ── Estratégia B: maior contorno como fallback ──
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Detecta bordas com Canny
    edges = cv2.Canny(gray, 30, 100)
    edges = cv2.dilate(edges, kernel, iterations=3)

    contours_b, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_b = np.zeros_like(gray)
    if contours_b:
        largest = max(contours_b, key=cv2.contourArea)
        if cv2.contourArea(largest) > total_pixels * p.bolt_min_area_ratio:
            cv2.drawContours(mask_b, [largest], -1, 255, -1)  # preenche o contorno

    # ── Fusão: preferência pela estratégia A, complemento com B ──
    bolt_mask = cv2.bitwise_or(bolt_clean, mask_b)
    bolt_mask = cv2.morphologyEx(bolt_mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    # Se a máscara cobrir mais de 95% da imagem, provavelmente é ruído:
    # retorna a imagem inteira como fallback conservador.
    coverage = np.count_nonzero(bolt_mask) / total_pixels
    if coverage > 0.95 or coverage < 0.01:
        bolt_mask = frame_mask  # usa toda a área interna como parafuso

    return bolt_mask


# ═══════════════════════════════════════════════════════════════════════════════
#  ETAPA 5 – Cálculo de porcentagem
# ═══════════════════════════════════════════════════════════════════════════════
def calculate_percentage(
    rust_mask: np.ndarray,
    bolt_mask: np.ndarray,
    min_area: int = 150,
) -> Tuple[float, int, int]:
    """
    Calcula a porcentagem de área enferrujada em relação ao parafuso.

    Etapas:
      1. Intersecta a máscara de ferrugem com a do parafuso
         (só conta ferrugem DENTRO do parafuso).
      2. Remove contornos menores que min_area (ruído residual).
      3. Calcula: porcentagem = (area_ferrugem / area_parafuso) × 100

    Args:
        rust_mask: Máscara morfológica de ferrugem (após limpeza).
        bolt_mask: Máscara da região do parafuso.
        min_area:  Área mínima em pixels para considerar um contorno válido.

    Returns:
        (porcentagem, area_parafuso, area_ferrugem) em pixels²
    """
    # Garante que a ferrugem seja medida somente na área do parafuso
    rust_in_bolt = cv2.bitwise_and(rust_mask, bolt_mask)

    # ── Remove pequenos contornos residuais ──
    contours, _ = cv2.findContours(
        rust_in_bolt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cleaned = np.zeros_like(rust_in_bolt)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(cleaned, [cnt], -1, 255, -1)

    bolt_area = int(np.count_nonzero(bolt_mask))
    rust_area = int(np.count_nonzero(cleaned))

    if bolt_area == 0:
        return 0.0, 0, 0

    pct = (rust_area / bolt_area) * 100.0
    return round(min(pct, 100.0), 2), bolt_area, rust_area


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════
def detect_rust(image: np.ndarray, params: Optional[RustParams] = None) -> RustResult:
    """
    Executa o pipeline completo de detecção de ferrugem em um parafuso.

    Pipeline:
      1. Pré-processamento (filtro bilateral + CLAHE)
      2. Segmentação de cor em HSV (faixas de vermelho/laranja/marrom)
      3. Segmentação de cor em LAB (canais 'a' e 'b')
      4. Combinação das máscaras HSV e LAB (OR lógico)
      5. Limpeza morfológica intensiva (opening, closing, top-hat, etc.)
      6. Detecção da área do parafuso
      7. Interseção ferrugem ∩ parafuso + cálculo da porcentagem

    Args:
        image:  Imagem BGR do parafuso.
        params: Parâmetros do pipeline (usa padrões se None).

    Returns:
        RustResult com todas as máscaras intermediárias e a porcentagem final.
    """
    if params is None:
        params = RustParams()

    result = RustResult()

    # ── 1. Pré-processamento ──
    pre = preprocess(image)
    result.preprocessed = pre
    result.debug_images["Pré-processado"] = pre

    # ── 2. Segmentação HSV ──
    mask_hsv = segment_rust_hsv(pre, params)
    result.mask_hsv = mask_hsv
    result.debug_images["Máscara HSV"] = mask_hsv

    # ── 3. Segmentação LAB ──
    mask_lab = segment_rust_lab(pre, params)
    result.mask_lab = mask_lab
    result.debug_images["Máscara LAB"] = mask_lab

    # ── 4. Combinação: ferrugem = HSV OR LAB ──
    mask_combined = cv2.bitwise_or(mask_hsv, mask_lab)
    result.mask_combined = mask_combined
    result.debug_images["Máscara Combinada"] = mask_combined

    # ── 5. Limpeza morfológica ──
    mask_morph, morph_debug = morphological_cleanup(
        mask_combined, kernel_size=params.morph_kernel_size
    )
    result.mask_morph = mask_morph
    result.debug_images["Após Morfologia"] = mask_morph
    # Adiciona etapas intermediárias da morfologia no debug
    for k, v in morph_debug.items():
        result.debug_images[f"Morfo: {k}"] = v

    # ── 6. Detecção da região do parafuso ──
    mask_bolt = detect_bolt_mask(pre, params)
    result.mask_bolt = mask_bolt
    result.debug_images["Máscara do Parafuso"] = mask_bolt

    # ── 7. Cálculo final ──
    pct, bolt_area, rust_area = calculate_percentage(
        mask_morph, mask_bolt, min_area=params.min_rust_area
    )

    # Máscara final de ferrugem (apenas dentro do parafuso)
    mask_rust_final = cv2.bitwise_and(mask_morph, mask_bolt)
    result.mask_rust_final = mask_rust_final
    result.debug_images["Ferrugem Final"] = mask_rust_final

    result.percentage = pct
    result.bolt_area  = bolt_area
    result.rust_area  = rust_area

    return result
