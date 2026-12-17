import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm

def calculo_bic(logV, n_parametros, tam_seq):
  return -2*logV + n_parametros * np.log(tam_seq)

n_estados_max=7
def estimacao_ordem(obs, n_estados_max):
  bics = []
  tam_seq  = len(obs)
  n_simbolos = np.max(obs) + 1

  for n_components in range(1,n_estados_max+1):
    melhor_score = -np.inf
    for i in range(20): #20 é o numero de vezes que o modelo é treinado
      modelo = hmm.CategoricalHMM(n_components=n_components,n_features=n_simbolos, n_iter=400,random_state=42+i)#random_state controla a seed por iteração
      modelo.fit(obs) #treina o modelo com inicializaçoes diferentes - estima os parametros (EM)
      score = modelo.score(obs) #calcula a verossimilhança desse modelo ter gerado os dados observados (forward)
      if score > melhor_score: #dentre todas as inicializações, pega a maior verossimilhança
        melhor_score = score
    n_parametros = (n_components*(n_components-1))+(n_components*(n_simbolos-1))
    bic = calculo_bic(melhor_score, n_parametros, tam_seq)
    bics.append(bic)
  return np.argmin(bics)+1, score

def main():
  n_estados_verdadeiros = 2
  sequencias = [1000, 2000, 5000, 10000, 15000, 20000, 30000]
  estimacoes =[]
  modelo_verdadeiro = hmm.CategoricalHMM(n_components=n_estados_verdadeiros, random_state=42)
  modelo_verdadeiro.startprob_ = np.array([4/7,3/7])
  modelo_verdadeiro.transmat_ = np.array([[0.7,0.3],[0.4,0.6]])
  modelo_verdadeiro.emissionprob_ = np.array([[0.75,0.25],[0.15,0.85]])
  for s in sequencias:
    Y,_ = modelo_verdadeiro.sample(s) #gera observações a partir do modelo verdadeiro
    est, pont = estimacao_ordem(Y, n_estados_max)
    estimacoes.append(est)
    print(f"Tamanho: {s:5} | Estimativa: {est} | logV = {pont}")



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
