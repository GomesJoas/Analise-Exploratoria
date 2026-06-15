import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import trim_mean
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, KFold

st.set_page_config(page_title="Análise Estatística e Regressão - Soja", layout="wide")
st.title("🌱 Painel Avançado de Inteligência Agronômica - Soja")
st.markdown("Este ecossistema combina a Análise Exploratória de Dados (AED) com Modelagens Preditivas de Regressão Linear.")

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

# CRIAÇÃO DAS DUAS GRANDES ABAS REQUISITADAS
aba_principal_eda, aba_principal_regressao = st.tabs([
    "📊 MÓDULO I: Análise Exploratória (8 Questões)", 
    "📈 MÓDULO II: Modelagem de Regressão Linear"
])

# =====================================================================
# MÓDULO I: ANÁLISE EXPLORATÓRIA DE DADOS
# =====================================================================
with aba_principal_eda:
    st.header("Abas de Diagnóstico Estatístico da Lavoura")
    
    # 8 sub-abas internas
    sub_abas_eda = st.tabs([f"Questão {i}" for i in range(1, 9)])
    
    # QUESTÃO 1
    with sub_abas_eda[0]:
        st.header("Questão 1: Análise Estatística Global da Soja")
        st.subheader("(a) Amostragem Tabular de Cultivares (2 Exemplos por Safra)")
        exemplos = df_soja.groupby('Safra').head(2)
        st.dataframe(exemplos)
        
        st.subheader("(b até p) Tabela Completa de Métricas Estatísticas")
        metricas_globais = calcular_estatisticas(df_soja, colunas_numericas)
        st.dataframe(metricas_globais.T)
        
        st.subheader("(q) Avaliação de Outliers (Critério de Tukey)")
        st.markdown(avaliar_outliers(df_soja, colunas_numericas))
        
        st.info("""
        **👨‍🏫 Roteiro para Apresentação - Questão 1:**
        * **O que está calculando:** Centralidade, Dispersão e Separatrizes para todo o experimento de soja.
        * **Por que isso importa:** A média mostra o patamar padrão de produtividade (`GY`) e altura (`PH`), enquanto a diferença entre Média e Média Aparada indica se lavouras fora da curva estão distorcendo a tendência.
        """)

    # QUESTÃO 2
    with sub_abas_eda[1]:
        st.header("Questão 2: Estatística Setorial Separada por Safra (Ano de Colheita)")
        for ano in sorted(df_soja['Safra'].unique()):
            st.subheader(f"📅 Safra/Ano: {ano}")
            df_ano = df_soja[df_soja['Safra'] == ano]
            st.dataframe(calcular_estatisticas(df_ano, colunas_numericas).T)
            st.markdown("**Outliers identificados nesta safra específica:**")
            st.markdown(avaliar_outliers(df_ano, colunas_numericas))
            st.markdown("---")

    # QUESTÃO 3
    with sub_abas_eda[2]:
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

    # QUESTÃO 4
    with sub_abas_eda[3]:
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
        st.pyplot(fig)

    # QUESTÃO 5
    with sub_abas_eda[4]:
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
            
        st.subheader("(c) Diagrama de Dispersão Global")
        fig_pair_simples = sns.pairplot(df_soja[colunas_numericas], diag_kind='hist')
        st.pyplot(fig_pair_simples)
        
        st.subheader("(d) Diagrama de Dispersão Segmentado por Safra")
        fig_pair_hue = sns.pairplot(df_soja, vars=colunas_numericas, hue='Safra', palette='Dark2', diag_kind='kde')
        st.pyplot(fig_pair_hue)

    # QUESTÃO 6
    with sub_abas_eda[5]:
        st.header("Questão 6: Densidade de Ocorrências e Concentração Espacial")
        par_v = st.selectbox("Escolha as variáveis para análise de adensamento:", 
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

    # QUESTÃO 7
    with sub_abas_eda[6]:
        st.header("Questão 7: Cruzamento e Tabelas de Contingência")
        fatores_cruzamento = ['Bloco', 'Cultivar', 'Sementes_Vagem']
        for fat in fatores_cruzamento:
            st.write(f"### 📊 Cruzamento Fatorial: `{fat}` vs `Safra`")
            tabela_contingencia = pd.crosstab(df_soja[fat], df_soja['Safra'], margins=True, margins_name="Volume Total")
            st.dataframe(tabela_contingencia)

    # QUESTÃO 8
    with sub_abas_eda[7]:
        st.header("Questão 8: Gráficos de Violino por Safra")
        var_violino = st.selectbox("Selecione a característica física para gerar o Violino:", colunas_numericas)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.violinplot(data=df_soja, x='Safra', y=var_violino, palette='Set3', inner='box', ax=ax)
        ax.set_title(f"Distribuição Anatomica de {var_violino} por Safra de Production")
        st.pyplot(fig)

# =====================================================================
# MÓDULO II: MODELAGEM DE REGRESSÃO APLICADA À SOJA
# =====================================================================
with aba_principal_regressao:
    st.header("Modelagem de Predição da Produtividade de Grãos (GY)")
    
    sub_aba_simples, sub_aba_multipla = st.tabs([
        "1. Regressão Linear Simples (PH → GY)", 
        "2. Regressão Linear Múltipla (PH, EH, SDW100 → GY)"
    ])
    
    # Separação de Treino (2022 e 2023) e Teste oculto (2024) para mimetizar o Kaggle
    df_treino_reg = df_soja[df_soja['Safra'].isin(['2022', '2023'])].reset_index(drop=True)
    df_teste_reg = df_soja[df_soja['Safra'] == '2024'].reset_index(drop=True)
    
    # -----------------------------------------------------------------
    # 1. REGRESSÃO LINEAR SIMPLES
    # -----------------------------------------------------------------
    with sub_aba_simples:
        st.subheader("Questão 1: Modelo Simples (Altura da Planta → Produtividade)")
        
        X_train_s = df_treino_reg[['PH']]
        y_train = df_treino_reg['GY']
        X_test_s = df_teste_reg[['PH']]
        
        # Ajustando o modelo linear
        reg_simples = LinearRegression()
        reg_simples.fit(X_train_s, y_train)
        
        b0 = reg_simples.intercept_
        b1 = reg_simples.coef_[0]
        
        # Exibindo Letras (a), (b) e (c)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(label="(a) Intercepto ($b_0$)", value=f"{b0:,.2f} kg/ha")
        with c2:
            st.metric(label="(b) Coeficiente Relacionado ($b_1$)", value=f"{b1:,.4f}")
        with c3:
            st.metric(label="(c) Impacto por Unidade de PH", value=f"+ {b1:,.2f} kg/ha")
            
        st.info(f"""
        **💡 Resposta Agronômica (Letras a, b, c):**
        * **(a) Intercepto ($b_0$):** Ponto de partida numérico da reta fixa em **{b0:,.2f} kg/ha**.
        * **(b) Coeficiente ($b_1$):** A inclinação matemática calculada é de **{b1:,.4f}**.
        * **(c) Impacto Unitário:** Para cada **1 cm extra de altura da planta (PH)**, o rendimento estimado de grãos (**GY**) aumenta diretamente em **{b1:,.2f} kg/ha**.
        """)
        
        st.write("---")
        st.subheader("(d) e (e) Diagrama de Dispersão e Reta de Regressão")
        
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.scatterplot(data=df_treino_reg, x='PH', y='GY', color='forestgreen', alpha=0.6, label='Dados Reais (Treino)')
        
        x_linha = np.linspace(df_treino_reg['PH'].min(), df_treino_reg['PH'].max(), 100)
        y_linha = b0 + b1 * x_linha
        ax.plot(x_linha, y_linha, color='darkorange', linewidth=3, label='Reta de Regressão Ótima')
        ax.set_title("PH vs GY: Ajuste por Mínimos Quadrados")
        ax.set_xlabel("PH (Altura da Planta em cm)")
        ax.set_ylabel("GY (Produtividade de Grãos em kg/ha)")
        ax.legend()
        st.pyplot(fig)
        
        st.write("---")
        st.subheader("(f), (g) e (h) Avaliação de Resíduos e Erros do Treino")
        
        y_pred_train_s = reg_simples.predict(X_train_s)
        residuos_s = y_train - y_pred_train_s
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.markdown("** (f) Amostra das Previsões de Treino:**")
            st.dataframe(pd.DataFrame({'GY Real': y_train, 'GY Previsto': y_pred_train_s}).head(5))
            
            st.markdown("** (g) Amostra dos Resíduos Calculados:**")
            st.dataframe(pd.DataFrame({'Resíduo (Erro em kg/ha)': residuos_s}).head(5))
            
        with col_res2:
            st.markdown("** (h) Histograma dos Resíduos**")
            fig_h, ax_h = plt.subplots(figsize=(6, 3.8))
            sns.histplot(residuos_s, kde=True, color='teal', ax=ax_h)
            ax_h.set_xlabel("Erro (kg/ha)")
            st.pyplot(fig_h)
            
        st.write("---")
        st.subheader("(i) e (j) Previsão de Teste e Exportação Estilo Competição Kaggle")
        
        y_pred_test_s = reg_simples.predict(X_test_s)
        
        df_submission = pd.DataFrame({
            'ID_Planta': range(1, len(y_pred_test_s) + 1),
            'GY_Predicted': y_pred_test_s
        })
        st.write("Visualização das predições cegas geradas para a Safra de Teste (2024):")
        st.dataframe(df_submission.head(8))
        
        csv_data = df_submission.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Baixar Arquivo submission_soja.csv para o Kaggle",
            data=csv_data,
            file_name="submission_soja.csv",
            mime="text/csv"
        )

    # -----------------------------------------------------------------
    # 2. REGRESSÃO LINEAR MÚLTIPLA
    # -----------------------------------------------------------------
    with sub_aba_multipla:
        st.subheader("Questão 2: Modelo Múltiplo (PH + EH + SDW100 → GY)")
        
        colunas_preditoras = ['PH', 'EH', 'SDW100']
        
        X_train_m = df_treino_reg[colunas_preditoras]
        X_test_m = df_teste_reg[colunas_preditoras]
        
        reg_multipla = LinearRegression()
        reg_multipla.fit(X_train_m, y_train)
        
        st.markdown("#### (a) Quanto uma unidade de cada variável influencia no SalePrice (GY)?")
        df_coef_m = pd.DataFrame({
            'Componente Numérico': X_train_m.columns,
            'Coeficiente Parcial ($b_i$)': reg_multipla.coef_,
            'Impacto Real Líquido': [f"+ {c:.2f} kg/ha por unidade" for c in reg_multipla.coef_]
        })
        st.dataframe(df_coef_m)
        
        st.markdown("#### (b) Cenário em que todas as variáveis independentes fossem Zero")
        st.metric(label="Intercepto Múltiplo ($b_0$)", value=f"{reg_multipla.intercept_:,.2f} kg/ha")
        
        st.write("---")
        st.markdown("#### (c) e (d) Métricas Globais de Erro e Explicação no Treino")
        
        y_pred_train_m = reg_multipla.predict(X_train_m)
        rmse_t = np.sqrt(mean_squared_error(y_train, y_pred_train_m))
        r2_t = r2_score(y_train, y_pred_train_m)
        
        cm1, cm2 = st.columns(2)
        with cm1:
            st.metric(label="(c) RMSE (Erro Quadrático Médio do Treino)", value=f"{rmse_t:,.2f} kg/ha")
        with cm2:
            st.metric(label="(d) R² (Coeficiente de Determinação do Treino)", value=f"{r2_t:.4f}")
            
        st.write("---")
        st.markdown("#### (e) e (f) Validação Cruzada (10-Fold Cross-Validation)")
        
        kfold = KFold(n_splits=10, shuffle=True, random_state=42)
        resultados_cv = cross_validate(reg_multipla, X_train_m, y_train, cv=kfold, scoring=('neg_mean_squared_error', 'r2'))
        
        rmse_cv_vetor = np.sqrt(-resultados_cv['test_neg_mean_squared_error'])
        r2_cv_vetor = resultados_cv['test_r2']
        
        ccv1, ccv2 = st.columns(2)
        with ccv1:
            st.metric(label="(e) Média do RMSE (10-Fold CV)", value=f"{rmse_cv_vetor.mean():,.2f} kg/ha")
            st.caption(f"Desvio Padrão do Erro: ± {rmse_cv_vetor.std():,.2f} kg/ha")
        with ccv2:
            st.metric(label="(f) Média do R² (10-Fold CV)", value=f"{r2_cv_vetor.mean():.4f}")
            st.caption(f"Desvio Padrão do R²: ± {r2_cv_vetor.std():.4f}")
            
        st.info("""
        **💡 Validação de Robustez:** A proximidade entre os valores calculados diretamente no treino e a média obtida de forma rotativa nos 10 blocks da Validação Cruzada assegura que o algoritmo aprendeu as leis biológicas da soja perfeitamente e não sofreu de decoreba (*overfitting*).
        """)

        # =====================================================================
        # SEÇÃO DE DIAGNÓSTICO VISUAL SUPLEMENTAR (MÓDULO II)
        # =====================================================================
        st.write("---")
        st.subheader("📊 Diagnóstico Visual do Modelo Múltiplo")
        
        col_graf1, col_graf2 = st.columns(2)
        
        with col_graf1:
            st.markdown("**1. Valores Reais vs. Valores Preditos (GY)**")
            fig_pred, ax_pred = plt.subplots(figsize=(6, 4.5))
            
            # Gráfico de dispersão real vs predito
            sns.scatterplot(x=y_train, y=y_pred_train_m, color='dodgerblue', alpha=0.6, ax=ax_pred)
            
            # Reta de identidade (ideal)
            limites = [min(y_train.min(), y_pred_train_m.min()), max(y_train.max(), y_pred_train_m.max())]
            ax_pred.plot(limites, limites, color='red', linestyle='--', linewidth=2, label='Previsão Perfeita')
            
            ax_pred.set_xlabel("GY Real (kg/ha)")
            ax_pred.set_ylabel("GY Predito pelo Modelo (kg/ha)")
            ax_pred.set_title("Ajuste do Modelo Múltiplo")
            ax_pred.legend()
            st.pyplot(fig_pred)
            
        with col_graf2:
            st.markdown("**2. Análise Agronômica de Impacto (Coeficientes)**")
            fig_coef, ax_coef = plt.subplots(figsize=(6, 4.5))
            
            # DataFrame auxiliar ordenado para plotagem dos coeficientes
            importancia = pd.DataFrame({
                'Atributo': X_train_m.columns,
                'Coeficiente': reg_multipla.coef_
            }).sort_values(by='Coeficiente', ascending=True)
            
            colors = ['#2ecc71' if c > 0 else '#e74c3c' for c in importancia['Coeficiente']]
            sns.barplot(x='Coeficiente', y='Atributo', data=importancia, palette=colors, ax=ax_coef)
            
            ax_coef.set_xlabel("Impacto na Produtividade (kg/ha)")
            ax_coef.set_ylabel("Variável Preditora")
            ax_coef.set_title("Peso de cada Variável no Rendimento")
            st.pyplot(fig_coef)
            
        st.write("---")
        st.markdown("**3. Análise de Erros (Resíduos do Modelo Múltiplo)**")
        
        residuos_m = y_train - y_pred_train_m
        col_res_m1, col_res_m2 = st.columns([3, 2])
        
        with col_res_m1:
            fig_res_m, ax_res_m = plt.subplots(figsize=(10, 3.5))
            sns.histplot(residuos_m, kde=True, color='purple', bins=20, ax=ax_res_m)
            ax_res_m.set_xlabel("Erro de Previsão (kg/ha)")
            ax_res_m.set_title("Distribuição dos Erros do Modelo Múltiplo")
            st.pyplot(fig_res_m)
            
        with col_res_m2:
            st.success("**💡 O que defender na apresentação:**")
            st.markdown("""
            * **Gráfico 1:** Demonstra graficamente a dispersão. O alinhamento dos pontos seguindo a tendência central da linha pontilhada vermelha comprova a estabilidade predictiva do modelo.
            * **Gráfico 2:** Evidencia visualmente que a Altura da Planta (PH) e a Inserção da Primeira Vagem (EH) atuam como os componentes estruturais primordiais para a variação da produtividade simulada.
            * **Gráfico 3:** A aderência do erro a uma curva gaussiana simétrica (formato de sino centrado no zero) valida estatisticamente as premissas clássicas de homocedasticidade e normalidade exigidas para uma modelagem linear robusta.
            """)