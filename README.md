# Detector de Ferrugem em Parafusos



O sistema recebe uma imagem de um parafuso e:

1. **Detecta automaticamente** as regiões com ferrugem
2. **Calcula a porcentagem** de área enferrujada em relação à área total do parafuso
3. **Sobrepõe uma máscara colorida** sobre as regiões detectadas
4. **Exibe o resultado** com porcentagem e classificação:

| Porcentagem | Classificação |
|-------------|---------------|
| 0 – 5%      | Sem Ferrugem  |
| 5 – 20%     | Pouca         |
| 20 – 50%    | Moderada      |
| > 50%       | Severa        |

---

![Demonstração do sistema](foto_demonstracao.png)

---

## Instalação e Execução

### 1. Pré-requisitos

- Python 3.10+
- pip

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Execute o aplicativo

```bash
streamlit run app.py
```

O navegador abrirá automaticamente em `http://localhost:8501`.

---

### Detalhes das Transformações Morfológicas

| Operação | Propósito |
|----------|-----------|
| **Opening** (erosão→dilatação) | Remove pequenos pontos de ruído |
| **Closing** (dilatação→erosão) | Fecha buracos dentro das manchas |
| **Dilatação extra** | Expande para cobrir bordas de ferrugem |
| **Erosão final** | Refina os contornos expandidos |
| **Top-hat** | Captura manchas de ferrugem clara menores que o kernel |
| **Black-hat** | Captura manchas de ferrugem escura (oxidação intensa) |
| **Gradiente morfológico** | Realça bordas das regiões detectadas |

---

## Parâmetros Ajustáveis (sidebar)

| Parâmetro | Descrição |
|-----------|-----------|
| H mín/máx HSV | Faixas de matiz para cada tom de ferrugem |
| Saturação mínima | Filtra pixels pouco saturados |
| Brilho mínimo | Filtra pixels muito escuros (sombras) |
| Canal 'a' e 'b' LAB | Limiar para detecção no espaço LAB |
| Kernel morfológico | Tamanho do elemento estruturante |
| Área mínima | Remove fragmentos menores que N pixels² |
| Saturação máx. metal | Calibra a detecção do parafuso |

---

## Tecnologias Utilizadas

- **Python 3.10+**
- **OpenCV 4.8+** – processamento de imagem
- **NumPy** – operações matriciais
- **Streamlit** – interface web
- **Pillow** – manipulação de imagens para download
