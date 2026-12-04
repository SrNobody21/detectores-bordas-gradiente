"""
Processamento Digital de Imagens - Tema 3: Detectores de Bordas por Gradiente
Demonstração prática dos operadores Prewitt, Sobel e Scharr.

Pipeline implementado:
  1. Pré-processamento: escala de cinza + GaussianBlur (3x3, sigma=1.0)
  2. Derivação: cálculo de Gx e Gy em ponto flutuante (cv2.CV_64F) para evitar underflow
  3. Magnitude: sqrt(Gx^2 + Gy^2)
  4. Pós-processamento: convertScaleAbs + binarização automática de Otsu
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def criar_imagem_sintetica(tamanho: int = 300) -> np.ndarray:
    """Cria uma imagem sintética com formas retangulares, circulares e linhas diagonais."""
    img = np.zeros((tamanho, tamanho), dtype=np.uint8)

    # Retângulo preenchido
    cv2.rectangle(img, (30, 30), (130, 130), 200, -1)
    # Círculo preenchido
    cv2.circle(img, (215, 85), 50, 255, -1)
    # Linhas diagonais e bordas em ângulos variados
    cv2.line(img, (30, 270), (140, 160), 220, 4)
    cv2.line(img, (160, 160), (270, 270), 180, 4)
    # Triângulo/polígono para testar diagonais sutis
    pts = np.array([[150, 190], [110, 270], [190, 270]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=255, thickness=2)

    return img


def adicionar_ruido_gaussiano(img: np.ndarray, sigma_ruido: float = 18.0) -> np.ndarray:
    """Adiciona ruído gaussiano à imagem para avaliar a robustez dos operadores."""
    rng = np.random.default_rng(42)
    ruido = rng.normal(0, sigma_ruido, img.shape)
    img_ruidosa = np.clip(img.astype(np.float64) + ruido, 0, 255).astype(np.uint8)
    return img_ruidosa


def preprocessar(img: np.ndarray, ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
    """Passo 1: Converte para escala de cinza (se necessário) e aplica desfoque gaussiano."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if sigma > 0:
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return img


def aplicar_prewitt(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Passo 2 (Prewitt): Convolução com máscaras 3x3 em cv2.CV_64F."""
    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = cv2.filter2D(img, cv2.CV_64F, kernel_x)
    gy = cv2.filter2D(img, cv2.CV_64F, kernel_y)
    return gx, gy


def aplicar_sobel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Passo 2 (Sobel): Derivadas direcionais 3x3 em cv2.CV_64F."""
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy


def aplicar_scharr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Passo 2 (Scharr): Derivadas direcionais com simetria rotacional em cv2.CV_64F."""
    gx = cv2.Scharr(img, cv2.CV_64F, 1, 0)
    gy = cv2.Scharr(img, cv2.CV_64F, 0, 1)
    return gx, gy


def calcular_magnitude_e_otsu(
    gx: np.ndarray, gy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Passos 3 e 4: Magnitude euclidiana, conversão para 8 bits e limiarização de Otsu."""
    magnitude = np.sqrt(gx**2 + gy**2)
    magnitude_u8 = cv2.convertScaleAbs(magnitude)
    _, bordas_otsu = cv2.threshold(
        magnitude_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return magnitude_u8, bordas_otsu


def demonstrar_gradientes_direcionais(img: np.ndarray) -> None:
    """Exibe Original, Gx, Gy e Magnitude + Otsu usando Sobel (Slide 8)."""
    suave = preprocessar(img, ksize=3, sigma=1.0)
    gx, gy = aplicar_sobel(suave)
    _, bordas_otsu = calcular_magnitude_e_otsu(gx, gy)

    fig, eixos = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Gradientes Direcionais (Sobel) + Binarização de Otsu", fontsize=13)

    itens = [
        (img, "1. Imagem Original"),
        (cv2.convertScaleAbs(gx), "2. Gradiente Gx (Verticais)"),
        (cv2.convertScaleAbs(gy), "3. Gradiente Gy (Horizontais)"),
        (bordas_otsu, "4. Magnitude + Otsu"),
    ]

    for ax, (imagem, titulo) in zip(eixos, itens):
        ax.imshow(imagem, cmap="gray")
        ax.set_title(titulo)
        ax.axis("off")

    plt.tight_layout()


def demonstrar_comparacao_operadores(img: np.ndarray) -> None:
    """Compara Prewitt, Sobel e Scharr em imagem limpa e com ruído gaussiano (Slide 9)."""
    img_ruidosa = adicionar_ruido_gaussiano(img, sigma_ruido=18.0)

    operadores = {
        "Prewitt": aplicar_prewitt,
        "Sobel": aplicar_sobel,
        "Scharr": aplicar_scharr,
    }

    fig, eixos = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        "Comparação: Prewitt vs. Sobel vs. Scharr (Sem Ruído vs. Com Ruído Gaussiano)",
        fontsize=13,
    )

    for linha, (rotulo, entrada) in enumerate(
        [("Sem Ruído", img), ("Com Ruído", img_ruidosa)]
    ):
        suave = preprocessar(entrada, ksize=3, sigma=1.0)
        eixos[linha, 0].imshow(entrada, cmap="gray")
        eixos[linha, 0].set_title(f"Original ({rotulo})")
        eixos[linha, 0].axis("off")

        for col, (nome, funcao) in enumerate(operadores.items(), start=1):
            gx, gy = funcao(suave)
            _, bordas = calcular_magnitude_e_otsu(gx, gy)
            eixos[linha, col].imshow(bordas, cmap="gray")
            eixos[linha, col].set_title(f"{nome} ({rotulo})")
            eixos[linha, col].axis("off")

    plt.tight_layout()


def main() -> None:
    img_sintetica = criar_imagem_sintetica()
    demonstrar_gradientes_direcionais(img_sintetica)
    demonstrar_comparacao_operadores(img_sintetica)
    plt.show()


if __name__ == "__main__":
    main()
