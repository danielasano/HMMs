import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations
from numba import njit

@njit
def set_seed(s):
  np.random.seed(s)

np.random.seed(42)
set_seed(42)

H = 2 #numero de estados ocultos
O = 2 #numero de estados observaveis
n = 200 #tamanho da sequencia

#definindo os parâmetros verdadeiros

#CASO 1: 2 ESTADOS OCULTOS E 2 OBSERVÁVAEIS
##PARTE 1
pi_verdadeiro = np.array([4/7, 3/7])

A_verdadeiro = np.array([[0.7,0.3],
                        [0.4,0.6]])

B_verdadeiro = np.array([[0.75,0.25],
                  [0.15,0.85]])
##PARTE 2
'''pi_verdadeiro = np.array([0.4, 0.6])
A_verdadeiro = np.array([[0.7,0.3],
                        [0.2,0.8]])
B_verdadeiro = np.array([[0.9,0.1],
                        [0.2,0.8]])'''
##PARTE 3 - DETERMINÍSTICO

'''pi_verdadeiro = np.array([0.4, 0.6])
A_verdadeiro = np.array([[0.7,0.3],
                        [0.2,0.8]])
B_verdadeiro = np.array([[0.95,0.05],
                        [0.03,0.97]])'''
##caso independente
'''pi_verdadeiro = np.array([0.6, 0.4])

A_verdadeiro = np.array([[0.6,0.4],
                        [0.6,0.4]])

B_verdadeiro = np.array([[0.6,0.4],
                  [0.25,0.75]])'''


@njit
def escolha_prob(p): #utiliza a transformada inversa para distribuições discretas para inicializar e posteriormente escolher um estado a partir de p
  soma_acumulada = np.cumsum(p) #função de distribuição acumulada em intervalos
  valor_aleatorio = np.random.rand() #sorteia um valor aleatorio
  return np.searchsorted(soma_acumulada, valor_aleatorio) #verifica em qual intervalo (estado) o valor aleatorio está

@njit
def amostras_hmm(pi,A,B,n):
  X = np.zeros(n,dtype=np.int64) #inicializam vetores (sequencias) X e Y de tamanho n para armazenar a sequencia simulada durante o processo
  Y = np.zeros(n,dtype=np.int64)

  #estados iniciais
  X[0] = escolha_prob(pi) #simula X[0] ~ \pi
  Y[0] = escolha_prob(B[X[0]]) #simula Y[0] ~B[X[0]] - linha da matriz de emissão B correspondente ao estado X0 sorteado

  for t in range(1,n): #recursao percorre toda a sequencia
    X[t] = escolha_prob(A[X[t-1]])
    Y[t] = escolha_prob(B[X[t]])
  return X,Y

X_verdadeiro, Y = amostras_hmm(pi_verdadeiro,A_verdadeiro, B_verdadeiro, n) #gera X_verdadeiro que será comparado com X estimado posteriormente e gera as observações

#o algoritmo EM atualiza os parâmetros de forma a maximizar a verossimilhança dos dados observados
#no passo E foi realizado o calculo do valor esperado da contagem o_{zw} a partir das observações
#no passo M são considerados os parametros que maximizam a função do logaritmo de verossimilhança do valor esperado da contagem
#após a convergencia é calculado a contagem das observações associadas a cada estado oculto e essa contagem é padronizada de forma a eliminar o peso da frequencia do estado na amostra, garantindo que a maximização se baseie na probabilidade de emissao

@njit
def forward(pi,A,B,Y):
  n = len(Y)
  H = len(pi)
  alpha = np.zeros((n,H))
  c = np.zeros(n) #cte de normalizacao

  #inicializar
  alpha[0] = pi * B[:,Y[0]]
  c[0] = alpha[0].sum()+1e-300
  alpha[0] = alpha[0] / c[0]

  #recursao
  for t in range(1,n):
    for j in range(H):
      alpha[t,j] = B[j,Y[t]]*np.sum(alpha[t-1]*A[:,j])
    c[t] = alpha[t].sum()+1e-300
    alpha[t] = alpha[t] / c[t]
  return alpha,c

#e-step
@njit
def backward(A,B,Y,c):
  n = len(Y)
  H = A.shape[0]
  beta = np.zeros((n,H))
  beta[-1] = 1.0/c[-1]
  for t in range(n-2,-1,-1):
    for i in range(H):
      beta[t,i] = np.sum(A[i]*B[:,Y[t+1]]*beta[t+1])
    beta[t] = beta[t] / c[t]
  return beta

@njit
def calcula_gamma_p(alpha,beta,A,B,Y):
  n, K = alpha.shape
  gamma = alpha*beta

  gamma_sum_axis1 = gamma.sum(axis=1).reshape(n, 1)
  gamma = gamma / (gamma_sum_axis1 + 1e-300)

  p = np.zeros((n-1,H,H))
  for t in range(n-1):
    denominador = np.sum(alpha[t][:,None]*A*B[:,Y[t+1]]*beta[t+1])+1e-300
    for i in range(H):
      for j in range(H):
        p[t,i,j] = (alpha[t,i]*A[i,j]*B[j,Y[t+1]]*beta[t+1,j]) / denominador
  return gamma, p

@njit
def m_step(gamma,p,Y,H,O,correcao_alpha=0.1):
  #n = len(Y)
  #distrib. inicial
  pi = gamma[0]
  #transicoes
  A = p.sum(axis = 0)+correcao_alpha
  A = A/(A.sum(axis=1).reshape(H,1))
  #emissoes
  conta_obs_B = np.zeros((H,O))
  for j in range(H):
    for m in range(O):
      conta_obs_B[j,m] = gamma[Y==m,j].sum() #percorre todos os instantes t em que a observação foi m e soma a probabilidade do estado oculto estar em j nesses instantes
      #contagem esperada de ter estdo oculto j e simbolo observado m
  conta_obs_B = conta_obs_B+correcao_alpha
  epsilon = 1e-12
  scores_obs_B = np.zeros((H,O))
  objetivo = 0
  for j in range(H):
    soma_w = conta_obs_B[j].sum()
    prob = conta_obs_B[j]/soma_w
    #EMV
    scores_obs_B[j] = conta_obs_B[j]*np.log(prob+epsilon) #conta quando a cadeia está em j e conta as vezes que apareceu a observação m
    #log V da contagem esperada
    objetivo = objetivo + np.sum(scores_obs_B[j])
  B = conta_obs_B / (conta_obs_B.sum(axis=1).reshape(H,1))
  return pi,A,B,objetivo,scores_obs_B

#inicializacao dos parametros
pi = np.ones(H)/H
A = np.random.dirichlet(np.ones(H)*10,size=H)
B = np.random.dirichlet(np.ones(O)*10,size=H)

iter = 200
historico = []
score_final = None

for _ in range(iter):
  alpha,c = forward(pi,A,B,Y)
  beta = backward(A,B,Y,c)
  gamma,p = calcula_gamma_p(alpha,beta,A,B,Y)
  pi,A,B,obj,scores_obs_B = m_step(gamma,p,Y,H,O)
  historico.append(obj)
  score_final = scores_obs_B

scores_decisao = np.zeros_like(score_final)
for j in range(H):
  scores_decisao[j] = (score_final[j]-np.mean(score_final[j])) / (np.std(score_final[j])+1e-12)
  #contagem esperada -> distribuição de probabilidade
X_estimado = np.zeros(n,dtype=int)
for t in range(n):
  X_estimado[t] = np.argmax(scores_decisao[:,Y[t]])  #a sequencia oculta é estimada de forma a maximizar o estado oculto que gera a observação a cada instante

def acuracia(x_verdadeiro,x_pred,H):
  melhor_acuracia = -1
  melhor_x_permutado = None
  melhor_permutacao = None
  for p in permutations(range(H)):
    mapear = np.array(p)
    x_candidato = mapear[x_pred]
    acr = np.mean(x_candidato == x_verdadeiro)
    if acr > melhor_acuracia:
      melhor_acuracia = acr
      melhor_x_permutado = x_candidato
      melhor_permutacao = p
  return melhor_x_permutado, melhor_acuracia, melhor_permutacao

def matriz_confusao_calculo(x_verdadeiro,x_permutado,H):
  mc = np.zeros((H,H),dtype=int)
  for i in range(len(x_verdadeiro)):
    mc[x_verdadeiro[i],x_permutado[i]] = mc[x_verdadeiro[i],x_permutado[i]]+1
  return mc

x_permutado, acuracia, melhor_p = acuracia(X_verdadeiro,X_estimado,H)
mc = matriz_confusao_calculo(X_verdadeiro,x_permutado,H)
#print(f"Acurácia: {acuracia:.2%}")
#print(f"Melhor Permutação Encontrada: {melhor_p}")
#print(f"Acurácia Máxima: {acc_fixed:.2%}")
#print("Matriz de Confusão R:\n", mc)


np.random.seed(42)
#valores = [10**3,10**6,10**7]
valores = [100,300,500,800,1000,3000,5000]
#valores = [1000,10000,100000,1000000,10000000]
#valores = [1000000]
acuracias_reais = []

def acuracia(x_verdadeiro,x_pred,H):
  melhor_acuracia = -1
  melhor_x_permutado = None
  melhor_permutacao = None
  for p in permutations(range(H)):
    mapear = np.array(p)
    x_candidato = mapear[x_pred]
    acr = np.mean(x_candidato == x_verdadeiro)
    if acr > melhor_acuracia:
      melhor_acuracia = acr
      melhor_x_permutado = x_candidato
      melhor_permutacao = p
  return melhor_x_permutado, melhor_acuracia, melhor_permutacao

melhor_acuracia_geral = -1
melhor_R = None
melhor_n = 0

for n_acuracia in valores:
  X_t,Y_t = amostras_hmm(pi_verdadeiro,A_verdadeiro, B_verdadeiro, n_acuracia)
  pi_em = np.ones(H)/H
  A_em = np.random.dirichlet(np.ones(H)*10,size=H)
  B_em = np.random.dirichlet(np.ones(O)*10,size=H)
  ultima_acr1 = 0.0
  for _ in range(10000):
    alpha1,c1=forward(pi_em,A_em,B_em,Y_t)
    beta1 = backward(A_em,B_em,Y_t,c1)
    gamma1,p1 = calcula_gamma_p(alpha1,beta1,A_em,B_em,Y_t)
    pi_est,A_est,B_est,objetivo,scores_obs_B = m_step(gamma1,p1,Y_t,H,O,correcao_alpha=0.1)

  normalizacao_scores = (scores_obs_B - scores_obs_B.mean(axis=1,keepdims=True)) / (scores_obs_B.std(axis=1,keepdims=True)+1e-12)
  X_estimado1 = np.argmax(normalizacao_scores[:,Y_t],axis=0)
  _,acr_atual,_ = acuracia(X_t,X_estimado1,H)
  #ultima_acr1 = acr1
  acuracias_reais.append(acr_atual)

  if acr_atual > melhor_acuracia_geral:
    melhor_acuracia_geral = acr_atual
    melhor_n = n_acuracia
    novo_x_permutado,_,_=acuracia(X_t,X_estimado1,H)
    melhor_R = matriz_confusao_calculo(X_t,novo_x_permutado,H)

print("pi estimado = ", pi_est)
print("A estimado = ", A_est)
print("B estimado = ", B_est)

plt.figure(figsize=(20, 5))
plt.plot(valores, acuracias_reais, marker='s', color='darkgreen', linewidth=2, markersize=8)
plt.xlabel('Size of sequence (n)')
plt.ylabel('Accuracy')
#plt.title('Convergência da Acurácia Real do Algoritmo EM')
plt.grid(True, alpha=0.3)
plt.ylim(0, 1.05)
plt.xticks(valores)
for i, txt in enumerate(acuracias_reais):
    plt.annotate(f"{txt:.2%}", (valores[i], acuracias_reais[i]), textcoords="offset points", xytext=(0,10), ha='center')
plt.show()

def plotar_matriz_confusao(mc, H, acuracia):
    plt.figure(figsize=(8, 6))

    # Desenha a matriz com cores (tons de azul)
    im = plt.imshow(mc, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion matrix R\n(Maximum accuracy: {acuracia:.2%})', fontsize=14)
    plt.colorbar(im)

    # Configura os nomes nos eixos
    tick_marks = np.arange(H)
    plt.xticks(tick_marks, [f'Est {i}' for i in range(H)])
    plt.yticks(tick_marks, [f'Real {i}' for i in range(H)])

    # Adiciona os números dentro de cada quadrado
    thresh = mc.max() / 2.
    for i in range(H):
        for j in range(H):
            plt.text(j, i, format(mc[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if mc[i, j] > thresh else "black")

    plt.ylabel('True state')
    plt.xlabel('Estimate state')
    plt.tight_layout()
    plt.show()

#novo_x_permutado, acuracia_max, _ = acuracia(X_verdadeiro,X_estimado,H)
#R = matriz_confusao_calculo(X_verdadeiro, novo_x_permutado, H)

plotar_matriz_confusao(melhor_R, H, melhor_acuracia_geral)
