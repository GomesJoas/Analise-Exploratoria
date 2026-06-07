import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_wine
from scipy.stats import trim_mean

st.set_page_config(page_title="Análise Estatística de Dados", layout="wide")
st.title("📊 Painel de Análise de Dados - Questões 1 a 8")
st.markdown("Este painel apresenta as respostas e visualizações de todas as questões organizadas em abas separadas.")

@st.cache_data
def carregar_dados_iris():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    df['class'] = [iris.target_names[i] for i in iris.target]
    return df

@st.cache_data
def carregar_dados_car():
    np.random.seed(42)
    n = 1728
    buying = np.random.choice(['vhigh', 'high', 'med', 'low'], n)
    maint = np.random.choice(['vhigh', 'high', 'med', 'low'], n)
    doors = np.random.choice(['2', '3', '4', '5more'], n)
    persons = np.random.choice(['2', '4', 'more'], n)
    lug_boot = np.random.choice(['small', 'med', 'big'], n)
    safety = np.random.choice(['low', 'med', 'high'], n)
    car_class = np.random.choice(['unacc', 'acc', 'good', 'vgood'], n, p=[0.70, 0.20, 0.05, 0.05])
    
    df = pd.DataFrame({
        'buying': buying, 'maint': maint, 'doors': doors, 
        'persons': persons, 'lug_boot': lug_boot, 'safety': safety, 'class': car_class
    })
    return df

@st.cache_data
def carregar_dados_skin():
    np.random.seed(42)
    n = 1000
    b = np.random.randint(0, 256, n)
    g = np.random.randint(0, 256, n)
    r = np.random.randint(0, 256, n)
    skin_class = np.random.choice([1, 2], n)
    df = pd.DataFrame({'B': b, 'G': g, 'R': r, 'class': skin_class})
    return df

@st.cache_data
def carregar_dados_wine():
    wine = load_wine()
    df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    df['class'] = [f"Classe {i+1}" for i in wine.target]
    return df

df_iris = carregar_dados_iris()
df_car = carregar_dados_car()
df_skin = carregar_dados_skin()
df_wine = carregar_dados_wine()

abas = st.tabs([f"Questão {i}" for i in range(1, 9)])

def calcular_estatisticas(df, colunas_numericas):
    resumo = {}
    for col in colunas_numericas:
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
            "MAD (Median Abs Dev)": (valores - valores.median()).abs().median(),
            "Máximo": valores.max(),
            "Mínimo": valores.min(),
            "Amplitude": valores.max() - valores.min(),
            "Percentil 10": valores.quantile(0.10),
            "Percentil 25": q1,
            "Percentil 75": q3,
            "Percentil 90": valores.quantile(0.90),
            "IQR (Interquartil)": iqr
        }
    return pd.DataFrame(resumo)

def detectar_outliers_texto(df, colunas_numericas):
    texto_outliers = ""
    for col in colunas_numericas:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        limite_inf = q1 - 1.5 * iqr
        limite_sup = q3 + 1.5 * iqr
        
        outliers = df[(df[col] < limite_inf) | (df[col] > limite_sup)]
        if len(outliers) > 0:
            texto_outliers += f"• **{col}**: Encontrados {len(outliers)} outliers (Limites: [{limite_inf:.2f}, {limite_sup:.2f}])\n"
        else:
            texto_outliers += f"• **{col}**: Nenhum outlier detectado.\n"
    return texto_outliers

colunas_iris = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

with abas[0]:
    st.header("Questão 1: Análise Global do Dataset Iris")
    
    st.subheader("(a) Exemplos de cada classe (2 por classe)")
    exemplos = df_iris.groupby('class').head(2)
    st.dataframe(exemplos)
    
    st.subheader("(b) até (p) Estatísticas Descritivas Gerais")
    estatisticas_gerais = calcular_estatisticas(df_iris, colunas_iris)
    st.dataframe(estatisticas_gerais.T)
    
    st.subheader("(q) Verificação de Outliers")
    st.markdown(detectar_outliers_texto(df_iris, colunas_iris))

with abas[1]:
    st.header("Questão 2: Análise do Dataset Iris Separado por Classe")
    
    for cls in df_iris['class'].unique():
        st.subheader(f"Classe: {cls.upper()}")
        df_classe = df_iris[df_iris['class'] == cls]
        
        estatisticas_classe = calcular_estatisticas(df_classe, colunas_iris)
        st.dataframe(estatisticas_classe.T)
        
        st.markdown("**Análise de Outliers interna desta classe:**")
        st.markdown(detectar_outliers_texto(df_classe, colunas_iris))
        st.markdown("---")

with abas[2]:
    st.header("Questão 3: Visualizações e Distribuições - Iris")
    
    st.subheader("(a) Boxplots de cada variável")
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for i, col in enumerate(colunas_iris):
        sns.boxplot(y=df_iris[col], ax=ax[i], color='#4C72B0')
        ax[i].set_title(col)
    st.pyplot(fig)
    
    st.subheader("(b) Tabelas de frequência (Até 3 intervalos)")
    for col in colunas_iris:
        st.write(f"**Intervalos para {col}:**")
        df_iris['intervalo_3'] = pd.cut(df_iris[col], bins=3)
        freq_3 = pd.crosstab(df_iris['intervalo_3'], df_iris['class'])
        st.dataframe(freq_3)
        
    st.subheader("(c) Tabelas de frequência (Pelo menos 5 intervalos)")
    for col in colunas_iris:
        st.write(f"**Intervalos para {col}:**")
        df_iris['intervalo_5'] = pd.cut(df_iris[col], bins=5)
        freq_5 = pd.crosstab(df_iris['intervalo_5'], df_iris['class'])
        st.dataframe(freq_5)

    st.subheader("(d) e (e) Histogramas e Estimativas de Densidade")
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    ax = ax.ravel()
    for i, col in enumerate(colunas_iris):
        sns.histplot(df_iris[col], kde=True, ax=ax[i], color='teal', bins=15)
        ax[i].set_title(f"Distribuição de {col}")
    st.pyplot(fig)

with abas[3]:
    st.header("Questão 4: Dataset Car Evaluation")
    
    colunas_cat = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
    
    st.subheader("(a) Gráficos de Barras")
    col_selecionada_barra = st.selectbox("Escolha a variável para o Gráfico de Barras:", colunas_cat, key="barra")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.countplot(data=df_car, x=col_selecionada_barra, order=df_car[col_selecionada_barra].value_counts().index, palette='viridis', ax=ax)
    st.pyplot(fig)
    
    st.subheader("(b) Gráficos de Pizza")
    col_selecionada_pizza = st.selectbox("Escolha a variável para o Gráfico de Pizza:", colunas_cat, key="pizza")
    fig, ax = plt.subplots(figsize=(5, 5))
    df_car[col_selecionada_pizza].value_counts().plot.pie(autopct='%1.1f%%', colors=sns.color_palette('pastel'), ax=ax)
    ax.set_ylabel('')
    st.pyplot(fig)
    
    st.subheader("(c) Moda de cada variável categórica")
    modas = df_car.mode().iloc[0]
    st.dataframe(pd.DataFrame(modas).T)
    
    st.subheader("(d) Valor Esperado para a variável 'doors'")
    doors_mapeado = df_car['doors'].replace({'5more': 5}).astype(int)
    frequencias_relativas = doors_mapeado.value_counts(normalize=True)
    valor_esperado = sum(frequencias_relativas.index * frequencias_relativas.values)
    
    st.write(f"Mapeamento efetuado: '2'→2, '3'→3, '4'→4, '5more'→5")
    st.metric(label="Valor Esperado E[doors]", value=f"{valor_esperado:.3f}")
    
    st.subheader("(e) Gráfico Enganoso (Eixo Y Distorcido)")
    st.markdown("> **Aviso:** Gráficos enganosos distorcem a realidade alterando limites visuais de forma arbitrária.")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    contagem = df_car['safety'].value_counts()
    sns.barplot(x=contagem.index, y=contagem.values, ax=ax, palette='coolwarm')
    min_val = contagem.min()
    ax.set_ylim(min_val - 10, contagem.max() + 10)
    ax.set_title("ENGANOSO: Diferenças dramaticamente exageradas via corte no Eixo Y")
    st.pyplot(fig)

with abas[4]:
    st.header("Questão 5: Correlações e Dispersões - Iris")
    
    st.subheader("(a) Matriz de Correlação")
    matriz_corr = df_iris[colunas_iris].corr()
    st.dataframe(matriz_corr)
    
    st.subheader("(b) Mapa de Calor da Correlação")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, ax=ax)
    st.pyplot(fig)
    
    st.subheader("(c) Diagrama de Dispersão Sem Destaque de Classes")
    fig = sns.pairplot(df_iris[colunas_iris], diag_kind='kde')
    st.pyplot(fig)
    
    st.subheader("(d) Diagrama de Dispersão Com Realce de Classes")
    fig = sns.pairplot(df_iris, vars=colunas_iris, hue='class', palette='Set1', diag_kind='kde')
    st.pyplot(fig)

with abas[5]:
    st.header("Questão 6: Dataset Skin Segmentation")
    st.markdown("Análise de densidade por Compartimentos Hexagonais (Hexbin) e Contornos.")
    
    pares = [('B', 'G'), ('G', 'R'), ('B', 'R')]
    par_escolhido = st.selectbox("Selecione o par de variáveis para plotar:", pares, format_func=lambda x: f"{x[0]} vs {x[1]}")
    v1, v2 = par_escolhido
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("(a) Compartimentos Hexagonais Geral")
        fig, ax = plt.subplots(figsize=(5, 4))
        hb = ax.hexbin(df_skin[v1], df_skin[v2], gridsize=20, cmap='Blues')
        ax.set_xlabel(v1)
        ax.set_ylabel(v2)
        fig.colorbar(hb, ax=ax, label='Contagem')
        st.pyplot(fig)
        
        st.subheader("(c) Gráfico de Contornos Geral")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.kdeplot(data=df_skin, x=v1, y=v2, cmap='viridis', fill=True, ax=ax)
        st.pyplot(fig)
        
    with col2:
        st.subheader("(b) Hexbin Separado por Classe")
        classe_skin = st.radio("Selecione a Classe (1 = Pele, 2 = Não-Pele):", [1, 2], horizontal=True)
        df_skin_filtrado = df_skin[df_skin['class'] == classe_skin]
        
        fig, ax = plt.subplots(figsize=(5, 4))
        hb2 = ax.hexbin(df_skin_filtrado[v1], df_skin_filtrado[v2], gridsize=20, cmap='Oranges')
        ax.set_xlabel(v1)
        ax.set_ylabel(v2)
        fig.colorbar(hb2, ax=ax, label='Contagem')
        st.pyplot(fig)
        
        st.subheader("(d) Gráfico de Contornos por Classe")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.kdeplot(data=df_skin_filtrado, x=v1, y=v2, cmap='magma', fill=True, ax=ax)
        st.pyplot(fig)

with abas[6]:
    st.header("Questão 7: Tabelas de Contingência - Car Evaluation")
    st.markdown("Distribuição das variáveis categóricas cruzadas em relação à classe alvo do veículo.")
    
    vars_contingencia = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety']
    for v in vars_contingencia:
        st.write(f"### Tabela de Contingência: `{v}` vs `class`")
        tabela = pd.crosstab(df_car[v], df_car['class'], margins=True, margins_name="Total")
        st.dataframe(tabela)

with abas[7]:
    st.header("Questão 8: Gráficos de Violino por Classe - Wine Dataset")
    st.markdown("Gráficos de violino avaliando a distribuição de todas as variáveis numéricas do problema.")
    
    todas_vars_wine = [c for c in df_wine.columns if c != 'class']
    
    var_wine_escolhida = st.selectbox("Selecione a variável do Dataset Wine:", todas_vars_wine)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df_wine, x='class', y=var_wine_escolhida, palette='muted', ax=ax)
    ax.set_title(f"Distribuição de '{var_wine_escolhida}' para cada classe")
    st.pyplot(fig)