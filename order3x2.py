!pip install hmmlearn
!pip install joblib
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm
from joblib import Parallel, delayed

def treinar_e_avaliar(n, obs, n_simbolos, tam_seq):
    """Função auxiliar para treinar um único modelo (será rodada em paralelo)"""
    melhor_score = -np.inf
    # Fazemos as tentativas de treino aqui dentro
    for i in range(20):
        modelo = hmm.CategoricalHMM(n_components=n,n_features=n_simbolos, n_iter=400, random_state=39+i)
        modelo.fit(obs)
        score = modelo.score(obs)
        if score > melhor_score:
            melhor_score = score

    n_parametros = 0.05*((n*(n-1)) + (n*(n_simbolos-1)))
    bic = -2 * melhor_score + n_parametros * np.log(tam_seq)
    return bic
n_estados_max = 7
def estimacao_ordem_paralela(obs, n_estados_max):
    tam_seq = len(obs)
    n_simbolos = np.max(obs) + 1

    # Parallel(n_jobs=-1) usa todos os núcleos disponíveis no Colab
    bics = Parallel(n_jobs=-1)(
        delayed(treinar_e_avaliar)(n, obs, n_simbolos, tam_seq)
        for n in range(1, n_estados_max + 1)
    )

    return np.argmin(bics) + 1

def main():
  n_estados_verdadeiros = 3
  sequencias = [1000,2000,5000,10000,20000,30000,40000,50000,60000]
  #sequencias = [30000,40000,50000,60000,70000]
  #sequencias = [50,100, 500, 1000, 2000, 5000, 10000]
  #sequencias = [10**4,10**6,10**8]
  estimacoes =[]
  modelo_verdadeiro = hmm.CategoricalHMM(n_components=n_estados_verdadeiros, random_state=42, tol=1e-1)
  modelo_verdadeiro.startprob_ = np.array([9/28,3/7,1/4])
  modelo_verdadeiro.transmat_ = np.array([[0.5,0.3,0.2],[0.2,0.6,0.2],[0.3,0.3,0.4]])
  modelo_verdadeiro.emissionprob_ = np.array([[0.9,0.1],[0.15,0.85],[0.5,0.5]])
  for s in sequencias:
    Y,_ = modelo_verdadeiro.sample(s) #dado que esse é o modelo verdadeiro, o que eu veria
    est = estimacao_ordem_paralela(Y, n_estados_max)
    estimacoes.append(est)
    print(f"Tamanho: {s} | Estimativa: {est}")



  plt.figure(figsize=(25,8))
  plt.plot(sequencias, estimacoes, marker='o', linewidth=2, label='Ordem Estimada (BIC)')
  plt.axhline(y=n_estados_verdadeiros,color='r', linestyle='--', alpha=0.7, label=f'Ordem verdadeira ({n_estados_verdadeiros})')
  plt.xscale('log')
  plt.xlabel('Tamanho da sequência (n)')
  plt.ylabel('Número de estados ocultos')
  plt.grid(True, which="both", alpha=0.3)
  plt.legend()
  plt.ylim(0, n_estados_max+1)


if __name__ == "__main__":
    main()
