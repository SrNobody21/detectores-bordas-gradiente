# Detectores de Bordas por Gradiente (Prewitt, Sobel e Scharr)

Código de demonstração prática para a apresentação de **Processamento Digital de Imagens (Tema 3: Operadores de Gradiente)**.

## O que o script faz

O arquivo `detectores_bordas.py` implementa o pipeline completo de detecção de bordas:

1. **Pré-processamento**: conversão para escala de cinza e suavização gaussiana (`3x3`, `sigma = 1.0`).
2. **Derivação em `cv2.CV_64F`**: cálculo dos gradientes $G_x$ e $G_y$ em ponto flutuante de 64 bits (evitando *underflow* em `uint8` para gradientes negativos).
3. **Magnitude**: cálculo de $\sqrt{G_x^2 + G_y^2}$.
4. **Pós-processamento**: conversão para 8 bits (`cv2.convertScaleAbs`) e binarização automática pelo método de Otsu.

Ao executar, o programa exibe duas janelas comparativas:
- **Gradientes Direcionais (Sobel) + Binarização de Otsu**: imagem sintética original, $G_x$, $G_y$ e Magnitude + Otsu.
- **Comparação Prewitt vs. Sobel vs. Scharr**: resultados em imagem limpa e com ruído gaussiano.

## Pré-requisitos

- Python 3.10+
- Bibliotecas: `opencv-python`, `numpy`, `matplotlib`

## Como executar

1. Clone o repositório e acesse a pasta:
   ```bash
   git clone https://github.com/SrNobody21/detectores-bordas-gradiente.git
   cd detectores-bordas-gradiente
   ```

2. Instale as dependências:
   ```bash
   pip install opencv-python numpy matplotlib
   ```

3. Execute o script:
   ```bash
   python detectores_bordas.py
   ```
