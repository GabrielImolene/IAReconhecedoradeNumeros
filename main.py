#pip install matplotlib scikit-learn 
# matplotlib: serve para exibir informações em gráficos
# scikit-learn: biblioteca de aprendizado de máquina
#A ideia é a IA adivinhar o numero que esta na imagem
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
# LogisticRegression: modelo de regressão logística
from sklearn.model_selection import train_test_split # calcular a precisão do modelo
import matplotlib.pyplot as plt #exibe informações em gráficos


digitos = load_digits() 
#carrega os dados dos digitos
X_treino, X_teste, y_treino, y_teste = train_test_split (
digitos.data, digitos.target, test_size=0.2, random_state=0 
#divisão dos dados em treino e teste


)

modelo = LogisticRegression(max_iter=1000)
 #cria o modelo de regressão logística
modelo.fit(X_treino, y_treino) 
#treina o modelo com os dados de treino
pontuacao=modelo.score(X_teste, y_teste) 
#calcula a precisão do modelo com os dados de teste
print(f'Acuracia: {pontuacao:.2f}') 
#exibe
import random

indice = random.randint(0, len(digitos.images) - 1)
plt.imshow(digitos.images[indice], cmap='gray')
plt.title(f'O modelo previu: {modelo.predict([digitos.data[indice]])[0]}')
plt.show()

