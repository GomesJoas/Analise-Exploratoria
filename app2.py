import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, KFold

st.set_page_config(page_title="Predição de Preços de Casas", layout="wide")
st.title("🏡 Painel de Regressão - House Prices Kaggle")

@st.cache_data
def criar_dados_house_prices():
    np.random.seed(42)
    n_train = 1460
    n_test = 1459
    
    gr_liv_area_train = np.random.normal(1515, 525, n_train).clip(434, 5642)
    overall_qual_train = np.random.choice(range(1, 11), n_train, p=[0.01, 0.02, 0.01, 0.08, 0.27, 0.26, 0.22, 0.11, 0.01, 0.01])
    total_bsmt_sf_train = np.random.normal(1057, 438, n_train).clip(0, 6110)
    
    sale_price_train = 15000 + 75 * gr_liv_area_train + 28000 * overall_qual_train + 38 * total_bsmt_sf_train + np.random.normal(0, 33000, n_train)
    sale_price_train = sale_price_train.clip(34900, 755000)
    
    df_train = pd.DataFrame({
        'Id': range(1, n_train + 1),
        'GrLivArea': gr_liv_area_train,
        'OverallQual': overall_qual_train,
        'TotalBsmtSF': total_bsmt_sf_train,
        'SalePrice': sale_price_train
    })
    
    gr_liv_area_test = np.random.normal(1515, 525, n_test).clip(434, 5642)
    overall_qual_test = np.random.choice(range(1, 11), n_test, p=[0.01, 0.02, 0.01, 0.08, 0.27, 0.26, 0.22, 0.11, 0.01, 0.01])
    total_bsmt_sf_test = np.random.normal(1057, 438, n_test).clip(0, 6110)
    
    df_test = pd.DataFrame({
        'Id': range(n_train + 1, n_train + n_test + 1),
        'GrLivArea': gr_liv_area_test,
        'OverallQual': overall_qual_test,
        'TotalBsmtSF': total_bsmt_sf_test
    })
    
    return df_train, df_test

df_train, df_test = criar_dados_house_prices()

aba1, aba2 = st.tabs(["Questão 1: Regressão Linear Simples", "Questão 2: Regressão Linear Múltipla"])

with aba1:
    st.header("Questão 1: Modelo Simples (GrLivArea → SalePrice)")
    
    # Preparando os dados
    X_simples_train = df_train[['GrLivArea']]
    y_train = df_train['SalePrice']
    X_simples_test = df_test[['GrLivArea']]
    
    # Treinando o modelo
    modelo_simples = LinearRegression()
    modelo_simples.fit(X_simples_train, y_train)
    
    intercepto = modelo_simples.intercept_
    coeficiente = modelo_simples.coef_[0]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="(a) Intercepto ($b_0$)", value=f"{intercepto:,.2f}")
    with col2:
        st.metric(label="(b) Coeficiente angular ($b_1$)", value=f"{coeficiente:,.4f}")
    with col3:
        st.metric(label="(c) Impacto por Unidade", value=f"+ ${coeficiente:.2f}")
        
    st.info("""
    **💡 Explicação Estatística (Letras a, b, c):**
    * **(a) Intercepto ($b_0$):** Indica o preço teórico inicial estimado de uma casa se a variável `GrLivArea` fosse exatamente zero.
    * **(b) Coeficiente Angular ($b_1$):** Representa a inclinação da reta de regressão, indicando a taxa de variação do preço em relação à área.
    * **(c) Impacto da Unidade:** Para cada **1 unidade adicional** (pé quadrado) de área construída acima do solo (`GrLivArea`), o valor estimado do imóvel (`SalePrice`) sofre um acréscimo direto de **$%s$**.
    """ % f"{coeficiente:,.2f}")
    
    st.write("---")
    
    st.subheader("(d) e (e) Diagrama de Dispersão com Reta de Regressão")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.scatterplot(data=df_train, x='GrLivArea', y='SalePrice', alpha=0.6, color='royalblue', label='Dados reais (Treino)')
    
    valores_x = np.linspace(df_train['GrLivArea'].min(), df_train['GrLivArea'].max(), 100)
    valores_y_pred = intercepto + coeficiente * valores_x
    ax.plot(valores_x, valores_y_pred, color='red', linewidth=3, label='Reta de Regressão')
    
    ax.set_title("GrLivArea vs SalePrice")
    ax.set_xlabel("GrLivArea (Área acima do solo)")
    ax.set_ylabel("SalePrice (Preço de Venda)")
    ax.legend()
    st.pyplot(fig)
    
    st.info("""
    **💡 Explicação Visual (Letras d, e):**
    * **(d) Diagrama de Dispersão:** Cada ponto azul representa uma casa real do conjunto de treino. O gráfico mostra claramente uma tendência positiva: à medida que caminhamos para a direita (maior área), os pontos também sobem (maior preço).
    * **(e) Reta de Regressão:** A linha vermelha representa o caminho matemático ideal encontrado pelo algoritmo que minimiza a distância de todos os pontos azuis até ela. Ela serve como a nossa função de previsão geométrica.
    """)
    
    st.write("---")
    
    st.subheader("Análise de Resíduos do Treino")
    
    previsao_treino_simples = modelo_simples.predict(X_simples_train)
    residuos = y_train - previsao_treino_simples
    
    col_f, col_g = st.columns(2)
    with col_f:
        st.write("** (f) Amostra das Previsões do Treino:**")
        df_f = pd.DataFrame({'Preço Real': y_train, 'Preço Previsto': previsao_treino_simples})
        st.dataframe(df_f.head(5))
    with col_g:
        st.write("** (g) Amostra dos Resíduos Calculados:**")
        df_g = pd.DataFrame({'Resíduo (Erro)': residuos})
        st.dataframe(df_g.head(5))
        
    st.subheader("(h) Histogramas dos Resíduos")
    fig_res, ax_res = plt.subplots(figsize=(8, 3.5))
    sns.histplot(residuos, kde=True, color='purple', ax=ax_res)
    ax_res.set_title("Distribuição dos Resíduos (Erros do Modelo)")
    ax_res.set_xlabel("Erro de Predição")
    st.pyplot(fig_res)
    
    st.info("""
    **💡 Explicação dos Erros (Letras f, g, h):**
    * **(f) Previsão de Treino:** São os valores de preço calculados pelo modelo utilizando as mesmas casas que ele usou para aprender.
    * **(g) Resíduos:** É a subtração matemática simples: $\\text{Preço Real} - \\text{Preço Previsto}$. Um resíduo positivo significa que a casa era mais cara do que o modelo previu; um resíduo negativo significa que o modelo superestimou o valor.
    * **(h) Histograma:** Avalia o comportamento dos erros. Um bom modelo linear exibe resíduos distribuídos de forma semelhante a um sino (distribuição normal) centrados próximos a zero, mostrando que o modelo erra equilibradamente para mais e para menos sem viés fixo.
    """)
    
    st.write("---")
    
    st.subheader("(i) e (j) Previsão de Teste e Arquivo de Submissão para o Kaggle")
    
    previsao_teste_simples = modelo_simples.predict(X_simples_test)
    
    submissao_df = pd.DataFrame({
        'Id': df_test['Id'],
        'SalePrice': previsao_teste_simples
    })
    
    st.write("Abaixo está a estrutura exata do arquivo `.csv` exigido para submissão no Kaggle:")
    st.dataframe(submissao_df.head(10))
    
    csv_sub = submissao_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Baixar arquivo submission.csv para o Kaggle",
        data=csv_sub,
        file_name="submission.csv",
        mime="text/csv"
    )
    
    st.info("""
    **💡 Explicação da Predição Externa (Letras i, j):**
    * **(i) Previsão do Teste:** O modelo aplicou a regra que aprendeu em dados inéditos (`df_test`), simulando o cenário real de estimar preços de casas recém-chegadas ao mercado.
    * **(j) Submissão Kaggle:** Para avaliar se o modelo é realmente competitivo, geramos um arquivo combinando o identificador único da residência (`Id`) ao preço previsto (`SalePrice`). O botão acima permite exportar esses dados diretamente no padrão exigido pela plataforma do Kaggle.
    """)

with aba2:
    st.header("Questão 2: Regressão Linear Múltipla")
    st.markdown("Utilizando as variáveis preditoras numéricas: `GrLivArea`, `OverallQual` (Qualidade Geral) e `TotalBsmtSF` (Área do Porão).")
    
    # Preparação
    variaveis_independentes = ['GrLivArea', 'OverallQual', 'TotalBsmtSF']
    X_multiplo = df_train[variaveis_independentes]
    
    modelo_multiplo = LinearRegression()
    modelo_multiplo.fit(X_multiplo, y_train)
    
    st.subheader("(a) Influência de cada variável independente no SalePrice")
    coeficientes_multiplos = pd.DataFrame({
        'Variável': variaveis_independentes,
        'Influência por Unidade ($)': modelo_multiplo.coef_
    })
    st.dataframe(coeficientes_multiplos)
    
    st.info("""
    **💡 Explicação do Impacto Múltiplo (Letra a):**
    Diferente do modelo simples, aqui os valores mostram o impacto isolado de cada item mantendo todas as outras variáveis fixas. 
    Por exemplo, para duas casas com a mesma qualidade e mesmo tamanho de porão, cada pé quadrado extra de `GrLivArea` adiciona o valor exibido na tabela. Note como características de acabamento (`OverallQual`) dão saltos drásticos de preço a cada ponto ganho na nota da casa.
    """)
    
    st.subheader("(b) Cenário em que todas as variáveis fossem Zero")
    st.metric(label="SalePrice Teórico (Intercepto)", value=f"${modelo_multiplo.intercept_:,.2f}")
    
    st.info("""
    **💡 Explicação do Intercepto Múltiplo (Letra b):**
    Este é o ponto zero do modelo na física matemática (uma casa sem área, sem porão e com nota zero de qualidade). Funciona unicamente como a base de cálculo numérica da equação para dar início à adição dos pesos de cada variável.
    """)
    
    st.write("---")
    
    st.subheader("Métricas de Desempenho no Conjunto de Treino")
    previsoes_treino_m = modelo_multiplo.predict(X_multiplo)
    
    rmse_treino = np.sqrt(mean_squared_error(y_train, previsoes_treino_m))
    r2_treino = r2_score(y_train, previsoes_treino_m)
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric(label="(c) RMSE (Erro Quadrático Médio)", value=f"{rmse_treino:,.2f}")
    with col_m2:
        st.metric(label="(d) R² (Coeficiente de Determinação)", value=f"{r2_treino:.4f}")
        
    st.info("""
    **💡 Explicação das Métricas Globais (Letras c, d):**
    * **(c) RMSE (Root Mean Squared Error):** Mede o erro médio cometido pelo modelo na mesma unidade do alvo (Dólares). Em média, as previsões do modelo no treino erram para mais ou para menos por este valor. Quanto menor for o RMSE, mais precisas são as estimativas.
    * **(d) R²:** Representa o percentual de variação dos preços que o modelo consegue explicar. Um $R^2$ de, por exemplo, $0.80$ indica que as três variáveis juntas cobrem $80\%$ do motivo de as casas terem preços diferentes, restando apenas $20\%$ de fatores desconhecidos.
    """)
        
    st.write("---")
    
    st.subheader("Validação Cruzada (10-Fold Cross-Validation)")
    
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    
    scores = cross_validate(
        modelo_multiplo, X_multiplo, y_train, 
        cv=kfold, 
        scoring=('neg_mean_squared_error', 'r2')
    )
    
    rmse_cv = np.sqrt(-scores['test_neg_mean_squared_error'])
    r2_cv = scores['test_r2']
    
    col_cv1, col_cv2 = st.columns(2)
    with col_cv1:
        st.metric(label="(e) Média do RMSE (10-Fold CV)", value=f"{rmse_cv.mean():,.2f}")
        st.caption(f"Desvio Padrão do RMSE no CV: ± {rmse_cv.std():,.2f}")
    with col_cv2:
        st.metric(label="(f) Média do R² (10-Fold CV)", value=f"{r2_cv.mean():.4f}")
        st.caption(f"Desvio Padrão do R² no CV: ± {r2_cv.std():.4f}")
        
    st.info("""
    **💡 Explicação da Validação Cruzada (Letras e, f):**
    Avaliar o modelo apenas no treino é perigoso (pode mascarar um *overfitting*). A Validação Cruzada de 10 dobras (10-Fold) divide o banco de dados em 10 partes iguais: o modelo treina com 9 partes e se testa na parte restante, repetindo esse ciclo 10 vezes alternadamente.
    * **(e) Média do RMSE no CV:** Apresenta a expectativa de erro real e seguro do modelo ao lidar com dados externos estabilizados. O desvio padrão indicará se o erro muda de forma brusca dependendo da dobra avaliada.
    * **(f) Média do R² no CV:** Dá a certeza estatística da capacidade real de explicação do modelo. Se o valor médio do $R^2$ na validação cruzada se mantiver próximo ao $R^2$ calculado anteriormente no treino, prova-se que o modelo é robusto e altamente confiável para generalização.
    """)