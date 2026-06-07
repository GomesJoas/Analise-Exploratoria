import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import trim_mean

st.set_page_config(page_title="Análise Estatística - Cultivares de Soja", layout="wide")
st.title("🌱 Painel Estatístico e Agronômico - Dataset Cultivares de Soja")
st.markdown("Este painel adapta as 8 questões analíticas para o estudo de desempenho de cultivares de soja ao longo de safras subsequentes.")

# SIMULAÇÃO FIEL DO DATASET DE SOJA
@st.cache_data
def carregar_dados_soja():
    np.random.seed(42)
    n_amostras = 480 # 40 cultivares x 4 blocos x 3 anos de colheita
    
    # Criando os fatores (categóricos)
    cultivares = [f"Cultivar_{i:02d}" for i in range(1, 41)]
    anos = ["2022", "2023", "2024"]
    blocos = ["Bloco_1", "Bloco_2", "Bloco_3", "Bloco_4"]
    
    lista_cultivar = np.random.choice(cultivares, n_amostras)
    lista_ano = np.random.choice(anos, n_amostras)
    lista_bloco = np.random.choice(blocos, n_amostras)
    
    # GY: Produtividade de Grãos (kg/ha)
    # PH: Altura da Planta (cm)
    # EH: Altura de inserção da primeira vagem (cm)
    # SDW100: Peso de 100 sementes (g)
    
    ph = np.random.normal(85, 12, n_amostras).clip(50, 130)
    eh = (ph * 0.22) + np.random.normal(0, 3, n_amostras)
    gy = 1500 + (ph * 18) + (eh * 5) + np.random.normal(0, 400, n_amostras)
    sdw100 = np.random.normal(16.5, 2.1, n_amostras).clip(10, 25)
    
    sementes_vagem = np.random.choice(['2', '3', '4', 'mais_de_4'], n_amostras, p=[0.20, 0.60, 0.15, 0.05])
    
    df = pd.DataFrame({
        'Cultivar': lista_cultivar,
        'Safra': lista_ano,
        'Bloco': lista_bloco,
        'PH': ph,
        'EH': eh,
        'GY': gy,
        'SDW100': sdw100,
        'Sementes_Vagem': sementes_vagem
    })
    return df

df_soja = carregar_dados_soja()
colunas_numericas = ['PH', 'EH', 'GY', 'SDW100']

# 8 abas
abas = st.tabs([f"Questão {i}" for i in range(1, 9)])

# FUNÇÕES AUXILIARES DE CÁLCULO
def calcular_estatisticas(df, colunas):
    resumo = {}
    for col in colunas:
        valores = df[col]
        q1 = valores.quantile(0.25)
        q3 = valores.quantile(0.75)
        iqr = q3 - q1
        resumo[col] = {
            "Média": valores.mean(),
            "Mediana": valores.median(),
            "Média Aparada (10%)": trim_mean(valores, 0.10),
            "Desvio Absoluto Médio": (valores - valores.mean()).abs().mean(),
            "Variância": valores.var(),
            "Desvio Padrão": valores.std(),
            "MAD (Mediana Absoluto Dev)": (valores - valores.median()).abs().median(),
            "Máximo": valores.max(),
            "Mínimo": valores.min(),
            "Amplitude Total": valores.max() - valores.min(),
            "Percentil 10": valores.quantile(0.10),
            "Percentil 25 (Q1)": q1,
            "Percentil 75 (Q3)": q3,
            "Percentil 90": valores.quantile(0.90),
            "IQR (Interquartil)": iqr
        }
    return pd.DataFrame(resumo)

def avaliar_outliers(df, colunas):
    texto = ""
    for col in colunas:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        inf = q1 - 1.5 * iqr
        sup = q3 + 1.5 * iqr
        fora = df[(df[col] < inf) | (df[col] > sup)]
        if len(fora) > 0:
            texto += f"• **{col}**: Encontrados {len(fora)} outliers. Limites aceitáveis: [{inf:.2f} a {sup:.2f}]\n"
        else:
            texto += f"• **{col}**: Nenhum outlier detectado. Todos os valores estão no intervalo padrão [{inf:.2f} a {sup:.2f}].\n"
    return texto

# ABA 1: QUESTÃO 1 (Estatística Descritiva Global)
with abas[0]:
    st.header("Questão 1: Análise Estatística Global da Soja")
    
    st.subheader("(a) Amostragem Tabular de Cultivares (2 Exemplos por Safra)")
    # Usando a Safra como a classe de separação principal
    exemplos = df_soja.groupby('Safra').head(2)
    st.dataframe(exemplos)
    
    st.subheader("(b até p) Tabela Completa de Métricas Estatísticas")
    metricas_globais = calcular_estatisticas(df_soja, colunas_numericas)
    st.dataframe(metricas_globais.T)
    
    st.subheader("(q) Avaliação de Outliers (Critério de Tukey)")
    st.markdown(avaliar_outliers(df_soja, colunas_numericas))
    
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 1:**
    * **O que está calculando:** Centralidade (Média/Mediana), Dispersão (Variância/Desvio Padrão) e Separatrizes (Percentis) para todo o experimento de soja.
    * **Por que isso importa:** A média mostra o patamar padrão de produtividade (`GY`) e altura (`PH`), enquanto a diferença entre Média e Média Aparada indica se lavouras fora da curva estão puxando o resultado para cima ou para baixo.
    * **Outliers:** O método de Tukey busca parcelas experimentais que falharam ou tiveram superdesempenho devido a fatores externos controlados.
    """)

# ABA 2: QUESTÃO 2 (Análise Separada por Safra)
with abas[1]:
    st.header("Questão 2: Estatística Setorial Separada por Safra (Ano de Colheita)")
    
    for ano in sorted(df_soja['Safra'].unique()):
        st.subheader(f"📅 Safra/Ano: {ano}")
        df_ano = df_soja[df_soja['Safra'] == ano]
        
        st.dataframe(calcular_estatisticas(df_ano, colunas_numericas).T)
        st.markdown("**Outliers identificados nesta safra específica:**")
        st.markdown(avaliar_outliers(df_ano, colunas_numericas))
        st.markdown("---")
        
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 2:**
    * **O que está calculando:** As mesmas 15 métricas da questão anterior, mas aplicando um filtro rígido para isolar cada ano de colheita.
    * **Por que isso importa:** Mudanças climáticas, chuvas ou infestações variam de ano para ano. Analisar safras isoladas permite identificar se o desvio padrão encolheu ou se a produtividade média saltou entre ciclos seguidos.
    """)

# ABA 3: QUESTÃO 3 (Boxplots, Intervalos de Frequência e Densidades)
with abas[2]:
    st.header("Questão 3: Distribuições Visuais das Características da Soja")
    
    st.subheader("(a) Boxplots Gerais")
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    for i, col in enumerate(colunas_numericas):
        sns.boxplot(y=df_soja[col], ax=ax[i], color='#2ecc71')
        ax[i].set_title(f"Boxplot de {col}")
    st.pyplot(fig)
    
    st.subheader("(b) Tabela de Frequência Curta (Até 3 intervalos)")
    for col in colunas_numericas:
        df_soja['bins_3'] = pd.cut(df_soja[col], bins=3)
        st.write(f"Distribuição de exemplos por Safra na variável **{col}**:")
        st.dataframe(pd.crosstab(df_soja['bins_3'], df_soja['Safra']))
        
    st.subheader("(c) Tabela de Frequência Longa (5 intervalos)")
    for col in colunas_numericas:
        df_soja['bins_5'] = pd.cut(df_soja[col], bins=5)
        st.write(f"Distribuição detalhada por Safra na variável **{col}**:")
        st.dataframe(pd.crosstab(df_soja['bins_5'], df_soja['Safra']))

    st.subheader("(d e e) Histogramas Combinados com Curvas de Densidade (KDE)")
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax = ax.ravel()
    for i, col in enumerate(colunas_numericas):
        sns.histplot(df_soja[col], kde=True, ax=ax[i], color='forestgreen', bins=15)
        ax[i].set_title(f"Histograma + Densidade: {col}")
    st.pyplot(fig)
    
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 3:**
    * **O que está calculando:** Representações visuais de agrupamento e contagens por faixas numéricas.
    * **Por que isso importa:** O Boxplot entrega graficamente a posição dos quartis e caça os outliers visualmente. Já as tabelas de frequência em 3 e 5 faixas cruzadas com as Safras revelam se em determinados anos as plantas ficaram concentradas em intervalos mais baixos ou mais altos de peso e tamanho.
    """)

# ABA 4: QUESTÃO 4 (Análise Categórica e o Gráfico Enganoso)
with abas[3]:
    st.header("Questão 4: Variáveis Categóricas e Esperança Matemática")
    
    colunas_cat = ['Cultivar', 'Safra', 'Bloco', 'Sementes_Vagem']
    var_sel = st.selectbox("Selecione a variável para as análises (a) e (b):", colunas_cat)
    
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("(a) Gráfico de Barras (Frequência Absoluta)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df_soja, x=var_sel, palette='magma', ax=ax)
        plt.xticks(rotation=45 if var_sel == 'Cultivar' else 0)
        st.pyplot(fig)
        
    with col_g2:
        st.subheader("(b) Gráfico de Pizza (Proporções)")
        fig, ax = plt.subplots(figsize=(5, 5))
        df_soja[var_sel].value_counts().plot.pie(autopct='%1.1f%%', colors=sns.color_palette('Set2'), ax=ax)
        ax.set_ylabel('')
        st.pyplot(fig)
        
    st.subheader("(c) Moda Estatística das Variáveis Categóricas")
    st.dataframe(pd.DataFrame(df_soja[colunas_cat].mode().iloc[0]).T)
    
    st.subheader("(d) Cálculo do Valor Esperado E[X] para Componentes de Vagem")
    st.markdown("**Regra de Transformação Adotada:** Mapeamos os textos para valores discretos para calcular a tendência de sementes: `'2'→2`, `'3'→3`, `'4'→4`, `'mais_de_4'→5` sementes.")
    
    vagem_num = df_soja['Sementes_Vagem'].replace({'mais_de_4': 5}).astype(int)
    probabilidades = vagem_num.value_counts(normalize=True)
    valor_esperado = sum(probabilidades.index * probabilidades.values)
    
    st.metric(label="Valor Esperado de Sementes por Vagem E[Sementes_Vagem]", value=f"{valor_esperado:.4f} sementes")
    
    st.subheader("(e) Demonstração Prática de Gráfico Enganoso")
    fig, ax = plt.subplots(figsize=(6, 3))
    contagem_safra = df_soja['Safra'].value_counts()
    sns.barplot(x=contagem_safra.index, y=contagem_safra.values, ax=ax, palette='muted')
    
    min_y = contagem_safra.min()
    ax.set_ylim(min_y - 3, contagem_safra.max() + 3)
    ax.set_title("⚠️ GRÁFICO ENGANOSO: Diferença de amostragem alterada artificialmente via Eixo Y")
    st.pyplot(fig)
    
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 4:**
    * **Moda:** Mostra qual a categoria que mais se repetiu no experimento.
    * **Valor Esperado:** É a média ponderada pelas probabilidades. Se coletarmos uma vagem ao acaso nessa fazenda, a tendência teórica matemática é que ela carregue o número de sementes calculado no indicador.
    * **Gráfico Enganoso:** Essencial explicar na apresentação que ao encolher ou mudar a escala do Eixo Y, criamos a falsa ilusão de que uma safra coletou muito mais dados do que as outras, quando na verdade as contagens são parecidas.
    """)

# ABA 5: QUESTÃO 5 (Matriz de Correlação e Dispersões Cruzadas)
with abas[4]:
    st.header("Questão 5: Análise Multivariada de Correlação e Sincronia")
    
    matriz_corr = df_soja[colunas_numericas].corr()
    
    col_c1, col_c2 = st.columns([2, 3])
    with col_c1:
        st.subheader("(a) Matriz de Correlação Linear (Pearson)")
        st.dataframe(matriz_corr)
    with col_c2:
        st.subheader("(b) Mapa de Calor (Heatmap)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(matriz_corr, annot=True, cmap='YlGnBu', fmt=".3f", ax=ax)
        st.pyplot(fig)
        
    st.subheader("(c) Diagrama de Dispersão Global (Sem distinção de fatores)")
    fig_pair_simples = sns.pairplot(df_soja[colunas_numericas], diag_kind='hist')
    st.pyplot(fig_pair_simples)
    
    st.subheader("(d) Diagrama de Dispersão Segmentado por Safra")
    fig_pair_hue = sns.pairplot(df_soja, vars=colunas_numericas, hue='Safra', palette='Dark2', diag_kind='kde')
    st.pyplot(fig_pair_hue)
    
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 5:**
    * **O que está calculando:** A força de associação linear entre os traços biológicos da soja.
    * **Por que isso importa:** Note a altíssima correlação positiva entre Altura da Planta (`PH`) e Altura da Primeira Vagem (`EH`). Isso indica que plantas mais altas sobem a carga de vagens. No parplot com `hue='Safra'`, você consegue ver se o padrão de crescimento mudou ou se manteve idêntico nas diferentes safras.
    """)

# ABA 6: QUESTÃO 6 (Densidades Hexagonais e Gráficos de Contorno)
with abas[5]:
    st.header("Questão 6: Densidade de Ocorrências e Concentração Espacial")
    
    par_v = st.selectbox("Escolha as variáveis para análise de adensamento de pontos:", 
                         [('PH', 'GY'), ('EH', 'GY'), ('PH', 'EH')], format_func=lambda x: f"{x[0]} vs {x[1]}")
    v_x, v_y = par_v
    
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        st.subheader("(a) Compartimentos Hexagonais (Geral)")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        hb = ax.hexbin(df_soja[v_x], df_soja[v_y], gridsize=18, cmap='summer')
        ax.set_xlabel(v_x)
        ax.set_ylabel(v_y)
        fig.colorbar(hb, label='Volume de Amostras')
        st.pyplot(fig)
        
        st.subheader("(c) Gráfico de Contornos (Geral)")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.kdeplot(data=df_soja, x=v_x, y=v_y, fill=True, cmap='rocket', ax=ax)
        st.pyplot(fig)
        
    with col_h2:
        safra_escolhida = st.radio("Selecione a Safra para os gráficos (b) e (d):", df_soja['Safra'].unique(), horizontal=True)
        df_f_safra = df_soja[df_soja['Safra'] == safra_escolhida]
        
        st.subheader("(b) Hexbin Isolado por Safra")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        hb2 = ax.hexbin(df_f_safra[v_x], df_f_safra[v_y], gridsize=15, cmap='copper')
        ax.set_xlabel(v_x)
        ax.set_ylabel(v_y)
        fig.colorbar(hb2, label='Volume de Amostras')
        st.pyplot(fig)
        
        st.subheader("(d) Contornos Isolados por Safra")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.kdeplot(data=df_f_safra, x=v_x, y=v_y, fill=True, cmap='mako', ax=ax)
        st.pyplot(fig)
        
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 6:**
    * **O que está calculando:** Mapas topográficos de densidade de pontos em duas dimensões.
    * **Por que isso importa:** Quando temos muitos dados, pontos tradicionais ficam sobrepostos (*overplotting*). O Compartimento Hexagonal (Hexbin) funciona como um colmeia organizando a contagem. O gráfico de contornos (KDE) funciona como zonas térmicas, revelando com precisão cirúrgica a 'zona de ouro' onde se localiza a maior quantidade de cultivares do estudo.
    """)

# ABA 7: QUESTÃO 7 (Tabela de Contingência Agronômica)
with abas[6]:
    st.header("Questão 7: Cruzamento e Tabelas de Contingência")
    st.markdown("Frequências absolutas cruzando os fatores e blocos estruturais com as safras estudadas.")
    
    fatores_cruzamento = ['Bloco', 'Cultivar', 'Sementes_Vagem']
    for fat in fatores_cruzamento:
        st.write(f"### 📊 Cruzamento Fatorial: `{fat}` vs `Safra`")
        tabela_contingencia = pd.crosstab(df_soja[fat], df_soja['Safra'], margins=True, margins_name="Volume Total")
        st.dataframe(tabela_contingencia)
        
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 7:**
    * **O que está calculando:** Tabelas de dupla entrada (Contingência) com margens de totalização.
    * **Por que isso importa:** Ela comprova o balanceamento estatístico do experimento. Permite checar se uma cultivar recebeu registros idênticos em todas as safras ou se houve alguma perda de dados em campo.
    """)

# ABA 8: QUESTÃO 8 (Gráficos de Violino por Grupo)
with abas[7]:
    st.header("Questão 8: Gráficos de Violino por Safra")
    st.markdown("Distribuição probabilística completa e anatomia dos dados numéricos divididos por ano.")
    
    var_wine_substituta = st.selectbox("Selecione a característica física para gerar o Violino:", colunas_numericas)
    
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.violinplot(data=df_soja, x='Safra', y=var_wine_substituta, palette='Set3', inner='box', ax=ax)
    ax.set_title(f"Distribuição Anatômica de {var_wine_substituta} por Safra de Produção")
    st.pyplot(fig)
    
    st.info("""
    **👨‍🏫 Roteiro para Apresentação - Questão 8:**
    * **O que está calculando:** Uma fusão matemática entre o Boxplot tradicional (exibido internamente no centro do desenho) e as curvas de densidade de probabilidade espelhadas nas laterais.
    * **Por que isso importa:** O Violino expõe se a variável possui comportamento bimodal (duas barrigas de concentração). Na apresentação, aponte a largura do violino: quanto mais "gordo" for o desenho em uma determinada faixa de valor, maior é a concentração de amostras naquela altura ou peso específico.
    """)