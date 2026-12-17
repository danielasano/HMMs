!pip install hmmkay
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import permutations
from hmmkay import HMM
from hmmkay.utils import make_proba_matrices

pi_vdd = np.array([4/7, 3/7])
A_vdd  = np.array([[0.7, 0.3],
                   [0.4, 0.6]])
B_vdd = np.array([[0.7,0.2,0.1],
                  [0.1,0.3,0.6]])

'''pi_vdd = np.array([0.67, 0.33])
A_vdd  = np.array([[0.9, 0.1],
                   [0.1, 0.9]])
B_vdd  = np.array([[0.475, 0.475, 0.05],
                   [0.05, 0.05, 0.9]])'''

hmm_vdd = HMM(pi_vdd,A_vdd,B_vdd)
num_seq = 1
tam_seq = list(range(100,90000,2000))
seed = 32

def alinhamento(pi_estimado,A_estimado,B_estimado,pi,A,B):
  melhor_erro = np.inf
  melhor_perm = list(range(len(pi)))
  for perm in permutations(range(len(pi))):
    p = list(perm)
    pi_p = pi_estimado[p]
    A_p = A_estimado[np.ix_(p,p)]
    B_p = B_estimado[p,:]

    erro = (np.sum((pi_p-pi)**2)+
            np.sum((A_p-A)**2)+
            np.sum((B_p-B)**2))
    if erro < melhor_erro:
      melhor_erro = erro
      melhor_perm = p
  p = melhor_perm
  return pi_estimado[p], A_estimado[np.ix_(p,p)],B_estimado[p,:]

historico_pi = []
historico_A = []
historico_B = []

for i in tam_seq:
    sequencias = hmm_vdd.sample(n_seq=num_seq,n_obs=i,random_state=seed)[1]
    pi_inicial,A_inicial,B_inicial = make_proba_matrices(2,3,random_state=seed)
    hmm_estimado = HMM(pi_inicial,A_inicial,B_inicial,n_iter=1000)
    hmm_estimado.fit(sequencias)

    pi_corr, A_corr,B_corr = alinhamento(hmm_estimado.pi,hmm_estimado.A,hmm_estimado.B,pi_vdd,A_vdd,B_vdd)
    historico_pi.append(pi_corr)
    historico_A.append(A_corr.ravel())
    historico_B.append(B_corr.ravel())

historico_pi = np.array(historico_pi)
historico_A = np.array(historico_A)
historico_B = np.array(historico_B)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black"
})

#COLS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
COLS = ["#1f77b4", "#d62728", "#2ca02c",
        "#ff7f0e", "#9467bd", "#17becf"]

fig, axs = plt.subplots(3, 1, figsize=(14, 12))

# ── π ─────────────────────────
labels_pi = [r"$\hat{\pi}_0$", r"$\hat{\pi}_1$"]
for i in range(2):
    axs[0].plot(tam_seq, historico_pi[:, i], color=COLS[i], label=labels_pi[i])
    axs[0].axhline(pi_vdd[i], color=COLS[i], linestyle="--")

axs[0].set_title("Distribuição inicial π")
axs[0].set_xlabel("Tamanho da sequência")
axs[0].set_ylabel("Probabilidade")
axs[0].legend()
axs[0].grid(True)

# ── A ─────────────────────────
labels_A = [r"$A_{11}$", r"$A_{12}$", r"$A_{21}$", r"$A_{22}$"]

for i in range(4):
    axs[1].plot(tam_seq, historico_A[:, i], color=COLS[i], label=labels_A[i])
    axs[1].axhline(A_vdd.ravel()[i], color=COLS[i], linestyle="--")

axs[1].set_title("Matriz de transição A")
axs[1].set_xlabel("Tamanho da sequência")
axs[1].set_ylabel("Probabilidade")
axs[1].legend(ncol=2)
axs[1].grid(True)

# ── B ─────────────────────────
# Determine H and O dynamically from B_vdd to ensure correct sizing for labels_B and loop range
H_dynamic = B_vdd.shape[0]
O_dynamic = B_vdd.shape[1]

labels_B = [f"$B_{{{r+1}{c+1}}}$" for r in range(H_dynamic) for c in range(O_dynamic)]

for i in range(H_dynamic * O_dynamic):
    axs[2].plot(tam_seq, historico_B[:, i], color=COLS[i], label=labels_B[i])
    axs[2].axhline(B_vdd.ravel()[i], color=COLS[i], linestyle="--")

axs[2].set_title("Matriz de emissão B")
axs[2].set_xlabel("Tamanho da sequência")
axs[2].set_ylabel("Probabilidade")
axs[2].legend(ncol=6)
axs[2].grid(True)

plt.tight_layout()
plt.show()
