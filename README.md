# HMMs
Simulações em Python da estimação dos parâmetros dos HMMs, a análise da acurácia do EMV da sequência oculta e a simulação da ordem do HMM considerando modelos com diferentes números de estados ocultos e de estados observáveis.

Os arquivos "parameter_estimation_2x2.py", "parameter_estimation_2x3.py" e "parameter_estimation_3x2.py" fazem a estimação dos parâmetros dos modelos de Markov ocultos (HMMs) discretos considerando modelos com 2 estados ocultos e 2 observáveis, 2 estados ocultos e 3 observáveis, 3 estados ocultos e 2 observáveis, respectivamente utilizando o algoritmo Expectation-Maximization (EM) conforme o tamanho da sequência oculta cresce.

Os arquivos "accuracy_EMV_2x2.py", "accuracy_EMV_2x3.py" e "accuracy_EMV_3x2.py" analisam a acurácia do estimador de máxima verossimilhança da sequência oculta, definida por $`\hat{X}_{0:n} = \arg\max_{x_{0:n}} Q_{ML}(X_{0:n}),`$ em que $`Q_{ML} = \sum_{i=1}^N\sum_{w=1}^M o_{zw}(X_{0:n},Y_{0:n})\log \left(\frac{o_{zw}(X_{0:n},Y_{0:n})}{\sum_w o_{zw}(X_{0:n},Y_{0:n})}\right)`$ e $` o_{zw}=\sum_{t=0}^n\mathbb{I}\{X_t=z,Y_t=w\}.`$ Além disso, o código plota a matriz de confusão. Utilizamos novamente o algoritmo EM.

Os arquivos "order2x2.py", "order2x2indep.py", "order2x3.py" e "order3x2.py" estimam o número de estados ocultos dos HMMs utilizando o critério de informação Bayesiano (BIC) e o algoritmo EM. 
