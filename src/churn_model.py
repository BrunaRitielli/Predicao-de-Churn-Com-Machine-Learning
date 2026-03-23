#%%

import pandas as pd
from sklearn import model_selection
from sklearn import tree 
import matplotlib.pyplot as plt
from feature_engine import discretisation, encoding
from sklearn import pipeline
from sklearn import ensemble
from sklearn import metrics


df = pd.read_csv(r"D:\User\Desktop\machine learning\abt_churn.csv")
df.head()

# %%
df ['dtRef'].value_counts().sort_index()

# %%
#filtro para pegar a base out-of-time
oot = df[df['dtRef']==df['dtRef'].max()].copy()
oot

# %%
# Base de treino
df_train = df[df['dtRef']<df['dtRef'].max()].copy()

# %%
# separar variáveis
features = df_train.columns[2:-1]

target = 'flagChurn'

x, y = df_train[features], df_train[target]


# %%
# divisão de treino/ teste

x_train, x_test, y_train, y_test = model_selection.train_test_split(
    x,y,
    random_state=42,
    test_size=0.2,
    stratify=y,
)

print('taxa variável resposta treino:',y_train.mean())
print('taxa variável resposta test:',y_test.mean())

# %%
# explore (missings) 
x_train.isna().sum().sort_values(ascending=False)

# %%
# Análise das variáveis

df_analise = x_train.copy()
df_analise[target] = y_train

#Agrupar por churn
summario = df_analise.groupby(by=target).agg(['mean','median']).T
summario

# %%
# Diferença entre os grupos
summario['diff_abs'] = summario[0] - summario[1]
summario['diff_rel'] = summario[0] / summario[1]
summario.sort_values(by=['diff_rel'], ascending=False)

# %%
#Cria a árvore para a importância

arvore = tree.DecisionTreeClassifier(random_state=42)
arvore.fit(x_train, y_train)

# %%
# Importância das variáveis

feature_importances = (pd.Series(arvore.feature_importances_,
                                 index=x_train.columns)
                                 .sort_values(ascending=False)
                                 .reset_index())
feature_importances['acum.']=feature_importances[0].cumsum()
feature_importances[feature_importances['acum.']<0.96]

# %%
# Seleção das variáveis mais importantes para treino
best_feature=(feature_importances[feature_importances['acum.']<0.96]['index'].tolist())

best_feature

x_train[best_feature]

# %%
# Modify
# Discretizar
tre_discretization = discretisation.DecisionTreeDiscretiser(
    variables=best_feature,
    regression=False,
    bin_output='bin_number',
    cv=3,
)


#Onehot
onehot = encoding.OneHotEncoder(variables=best_feature, ignore_format=True)

# %%
# Modelo
model = ensemble.RandomForestClassifier(
    random_state=42,
    n_jobs=2,
) 

params = {
    'model__min_samples_leaf': [15,20,25,30,50],
    'model__n_estimators':[100,200,500,1000],
    'model__criterion':['gini', 'entropy', 'log_loss'],
}

model_pipeline= pipeline.Pipeline(
    steps=[
        ('discretizar', tre_discretization),
        ('onehot', onehot),
        ('model', model),
    ]
)

grid = model_selection.GridSearchCV(
    model_pipeline,
    params, 
    cv=3, 
    scoring='roc_auc',
    verbose=4,
)


grid.fit(x_train[best_feature], y_train)

model_pipeline = grid.best_estimator_

y_pred = model_pipeline.predict(x_test[best_feature])

# %%
#Avaliação do modelo no treino

y_train_predict =model_pipeline.predict(x_train[best_feature])
y_train_proba = model_pipeline.predict_proba(x_train[best_feature])[:,1]

acc_train = metrics.accuracy_score(y_train, y_train_predict)
auc_train = metrics.roc_auc_score(y_train, y_train_proba)
roc_train = metrics.roc_curve(y_train, y_train_proba)

print('acurácia treino:',acc_train)
print('auc treino:', auc_train)


# %%

# fazer previsões
y_test_predict = model_pipeline.predict(x_test[best_feature])
y_test_proba = model_pipeline.predict_proba(x_test[best_feature])[:, 1]

# calcular métricas
acc_test = metrics.accuracy_score(y_test, y_test_predict)
auc_test = metrics.roc_auc_score(y_test, y_test_proba)
roc_test = metrics.roc_curve(y_test, y_test_proba)

# mostrar resultados
print('acurácia teste:', acc_test)
print('auc teste:', auc_test)

# %%
# fazer previsões
x_oot = oot[features]

y_oot_predict = model_pipeline.predict(x_oot[best_feature])
y_oot_proba = model_pipeline.predict_proba(x_oot[best_feature])[:, 1]

# calcular métricas
acc_oot = metrics.accuracy_score(oot[target], y_oot_predict)
auc_oot = metrics.roc_auc_score(oot[target], y_oot_proba)
roc_oot = metrics.roc_curve(oot[target], y_oot_proba)

# mostrar resultados
print('acurácia oot:', acc_oot)
print('auc oot:', auc_oot)

# %%

plt.plot(roc_train[0], roc_train[1])
plt.plot(roc_test[0], roc_test[1])
plt.plot(roc_oot[0], roc_oot[1])
plt.grid(True)
plt.title('Curva Roc')
plt.legend([
    f'treino:{100*auc_train:.2f}',
    f'teste:{100*auc_test:.2f}',
    f'out-of-time:{100*auc_oot:.2f}'
])
plt.show()                                              

#%%
#salvar o modelo
model_df = pd.Series({
    'model': model_pipeline,
    'features': best_feature,
})

model_df.to_pickle('model.pkl')