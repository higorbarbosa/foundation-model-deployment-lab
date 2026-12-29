# Hands-on | Estratégias de implantação de foundation models na AWS com Amazon Bedrock e SageMaker AI

[English](README.md) · **FinRoute** · AIP-C01 · Skill 2.2.1

Quando uma equipe incorpora IA a um produto, escolher o modelo é só uma parte do trabalho. Alguém também precisa decidir quanta infraestrutura manter ligada entre as chamadas. A resposta pode mudar bastante entre um domingo tranquilo e uma segunda-feira movimentada.

## O caso de uso

No nosso banco fictício, o FinRoute explica termos bancários aos clientes, resume solicitações pendentes para os analistas e categoriza compras. O analista precisa de uma frase sobre um documento que falta. Já no extrato, uma palavra basta para classificar a corrida de táxi. Será que vale enviar os dois pedidos a um modelo de linguagem?

Vamos encaminhar requisições reais ao **Nova Micro sob demanda** e a um **endpoint de CPU com scikit-learn**. Depois, vamos simular capacidade dedicada para a fila de análise. O exercício não toma decisões de crédito nem contrata Provisioned Throughput.

[Respostas registradas](sample/run.json) · [Painel para download](report.html) · [Guia do código](code/README.md)

**Dois caminhos para acompanhar.** Para explorar em 10 minutos sem custo, abra report.html no GitHub, clique em **Download raw file** e abra o arquivo baixado no navegador. Para executar na AWS, reserve de 20 a 35 minutos. As duas últimas abas contêm projeções editáveis.

## Inferência híbrida com requisições assinadas, API Gateway, Lambda e SageMaker AI

![Uma API, dois destinos de inferência e métricas separadas por serviço.](architecture/flow-pt.png)

*Uma API, dois destinos de inferência e métricas separadas por serviço.* · [SVG](architecture/flow-pt.svg)

1. No **CloudShell**, o cliente Python assina POST /route com credenciais temporárias. O API Gateway verifica a permissão execute-api:Invoke.
2. O **Lambda** valida a operação e o tamanho do texto. Para inferência, a função só tem permissão para chamar o modelo e o endpoint definidos.
3. O **Bedrock** recebe uma chamada Converse para explicar um termo ou resumir um caso. Registramos tokens, resposta e tempo.
4. O **SageMaker AI** hospeda um classificador treinado na inicialização com 12 exemplos. A categoria volta pela mesma API. Um bucket privado no S3 armazena o código e os exemplos.
5. O **CloudWatch** coleta métricas separadamente. O EventBridge Scheduler solicita a exclusão do endpoint após uma hora. Ainda é preciso executar a limpeza.

<details><summary>Mermaid</summary>

```mermaid
flowchart LR
 subgraph AWS[us-east-1]
 CS[CloudShell] -->|SigV4| API[API Gateway]
 API --> L[Lambda]
 L -->|faq / priority| B[Bedrock On-Demand]
 L -->|transaction| S[SageMaker AI]
 S3[S3] -.->|model.tar.gz| S
 T[Scheduler] -.->|DeleteEndpoint| S
 L --> C[CloudWatch]
 S --> C
 end
```
</details>

## Pré-requisitos

- [ ] Entre em uma conta AWS de testes e selecione **US East (N. Virginia)**. Use uma função que possa gerenciar os recursos acima, o bucket privado, grupos de logs e as três funções IAM do lab, delegá-las com iam:PassRole e invocar a API assinada. Evite o usuário raiz.
- [ ] Em **Service Quotas → AWS services → Amazon SageMaker**, verifique se há uma unidade livre de **ml.m5.large for endpoint usage**. Confira o [acesso ao Nova Micro](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) em us-east-1. Aparecer no catálogo não garante permissão.
- [ ] Abra o [AWS CloudShell](https://docs.aws.amazon.com/cloudshell/latest/userguide/welcome.html) pelo ícone de terminal no topo do console. Use o ambiente padrão com internet, Git, Python 3, boto3 e AWS CLI. Ele usa a sessão do console. Você não precisa instalar nada localmente.

**Custo · us-east-1 · 28/12/2026.** Usamos US$ 0,115/h para o [SageMaker AI](https://aws.amazon.com/sagemaker/ai/pricing/), inclusive ocioso. No [Bedrock](https://aws.amazon.com/bedrock/pricing/), o Nova Micro padrão custa US$ 0,035 por milhão de tokens de entrada e US$ 0,14 por milhão de saída. Estime US$ 0,03 a US$ 0,25 por execução curta com serviços auxiliares, antes de impostos e créditos. Os preços podem mudar. O agendamento não limita a cobrança.

### 1. Prepare o classificador

#### Conhecendo a estrutura do projeto

📂 **foundation-model-deployment-lab/**<br>
├─ 📄 [`code/inference.py`](code/inference.py) — executa o classificador<br>
├─ 📄 [`lab.py`](lab.py) — gerencia a implantação<br>
└─ 📄 [`report.html`](report.html) — exibe a execução gravada localmente

☁️ **O que será criado** · `lab.py prepare` — A etapa prepare cria um bucket S3 para os artefatos. A etapa start inicia um endpoint pago do SageMaker. A etapa api adiciona API Gateway e Lambda para roteamento.

Execute as verificações no CloudShell e confira a conta em particular. Use uma pasta nova por execução. Preserve o arquivo oculto .session até terminar a limpeza.

```bash
aws sts get-caller-identity
aws --version
git --version
python3 -c 'import boto3; print(boto3.__version__)'
git clone https://github.com/higorbarbosa/foundation-model-deployment-lab.git
cd foundation-model-deployment-lab
ls -1
```

Confira se a listagem inclui `code`. Se faltar, confira a pasta com `pwd` antes de continuar.

```bash
python3 lab.py prepare
```

O [lab.py](lab.py) cria um bucket com nome exclusivo e envia model.tar.gz. Confira os [rótulos](code/examples.json) e o [classificador](code/inference.py). O TF-IDF atribui pesos às palavras. O Naive Bayes multinomial escolhe uma das três categorias. Até uma entrada desconhecida recebe um rótulo. Em produção, os casos incertos precisariam de revisão.

Quando o prepare terminar, anote o nome do bucket no CloudShell. As telas da AWS mostram uma nova execução do lab. O painel conserva as medições originais, por isso os identificadores e tempos podem variar.

![Saída do prepare no AWS CloudShell.](images/infra-create-cloudshell.png)

*Saída do prepare no AWS CloudShell.*

No S3, abra o bucket finroute da sua execução e entre em weights/. Confira se model.tar.gz tem tamanho maior que zero. Sem esse pacote, o contêiner não terá o código do classificador.

![Pacote do classificador no S3.](images/infra-console-s3.png)

*Pacote do classificador no S3.*

### 2. Inicie o endpoint e a API assinada

```bash
python3 lab.py start
python3 lab.py api
python3 lab.py status
```

O comando start agenda a exclusão antes de solicitar a instância. Enquanto o SageMaker carrega o contêiner, api instala o roteador. Repita apenas **python3 lab.py status** até aparecer **InService**. Em caso de **Failed**, leia o motivo, confira o CloudWatch Logs e siga para a limpeza. Use **Deployment** no relatório de referência e exporte o seu na etapa 5.

Em SageMaker AI → Inference → Models, abra o modelo finroute. Confira se Model data location aponta para o mesmo pacote. A imagem fornece o scikit-learn e a variável SAGEMAKER_PROGRAM indica qual script executar.

![Imagem do scikit-learn e script de inferência.](images/infra-console-model.png)

*Imagem do scikit-learn e script de inferência.*

Em Endpoint configurations, abra a configuração com o mesmo sufixo. Na linha AllTraffic, confira se há uma única instância ml.m5.large. É aqui que você escolhe o hardware da inferência.

![Variante de produção e quantidade de instâncias.](images/infra-console-variant.png)

*Variante de produção e quantidade de instâncias.*

Em Endpoints, procure o nome exibido pelo comando status. Enquanto aparecer Creating, o SageMaker ainda está preparando o ambiente. Repetir start agora pode atrapalhar a implantação.

![Provisionamento em andamento.](images/infra-console-creating.png)

*Provisionamento em andamento.*

Atualize a página até ver InService. Esse estado confirma que o endpoint está pronto para receber tráfego. Ainda precisamos testar o caminho completo pela API.

![Endpoint pronto para receber chamadas.](images/infra-verify-endpoint.png)

*Endpoint pronto para receber chamadas.*

No API Gateway, abra a API do lab e acesse Routes → POST /route. Confira se Authorization mostra IAM (built-in). Abrir a URL no navegador envia um GET sem assinatura e não testa essa rota.

![Autorização da rota POST.](images/infra-console-route.png)

*Autorização da rota POST.*

Agora compare a configuração com o registro da implantação no painel.

![Gateway. AWS_IAM exige assinatura e permissão na rota.](images/01.png)

*Gateway. AWS_IAM exige assinatura e permissão na rota.*

Na função Lambda, abra Configuration → General configuration. Compare o timeout de 28 segundos com o tempo de resposta do modelo. A função pode encerrar a espera mesmo com o endpoint saudável.

![Limites de memória e tempo da função.](images/infra-console-lambda.png)

*Limites de memória e tempo da função.*

O tempo limite do Lambda é de 28 segundos. Aumentá-lo por si só não estende o prazo do cliente. Um 502 pode indicar erro do serviço chamado ou problema na integração.

![Router. Compare os 512 MB com a configuração da função.](images/02.png)

*Router. Compare os 512 MB com a configuração da função.*

O limite de 64 restringe a geração. Você não paga pelos tokens que sobraram. Confira o motivo de parada se uma frase terminar pela metade.

![On-Demand. FAQ e priority compartilham o mesmo ID de modelo.](images/03.png)

*On-Demand. FAQ e priority compartilham o mesmo ID de modelo.*

Em **SageMaker AI → Inference → Endpoints**, procure o nome exibido por status. Uma instância mantém o lab econômico, mas não há segunda réplica para assumir em caso de falha.

![CPU endpoint. A tag identifica a versão do contêiner scikit-learn.](images/04.png)

*CPU endpoint. A tag identifica a versão do contêiner scikit-learn.*

Em EventBridge Scheduler → Schedules, procure o nome do lab e confira se o agendamento está Enabled. Compare o horário em UTC com o tempo que falta para os testes. A proteção cobre o endpoint. A limpeza final continua necessária.

![Exclusão agendada do endpoint.](images/infra-console-schedule.png)

*Exclusão agendada do endpoint.*

Confira o horário UTC. O agendamento só atua no endpoint. Se já foi executado, pule as chamadas restantes e faça a limpeza.

![Cleanup timer. O horário da sua execução será diferente.](images/05.png)

*Cleanup timer. O horário da sua execução será diferente.*

### 3. Acompanhe a decisão de roteamento

![A operação é explícita. Não há classificador de intenção oculto nem transferência automática de excedentes.](architecture/routes-pt.png)

*A operação é explícita. Não há classificador de intenção oculto nem transferência automática de excedentes.* · [SVG](architecture/routes-pt.svg)

1. **faq** pede ao Nova Micro que explique um termo.
2. **priority** pede ao mesmo modelo um resumo dos fatos. Só a instrução muda. Em produção, valide o nível de acesso com dados confiáveis de identidade.
3. **transaction** chama o endpoint de CPU. Esse texto não segue para o Bedrock.

Use o [cliente assinado](code/api.py) apenas com texto fictício. Estas chamadas opcionais entram nos totais do CloudWatch. O [handler](code/handler.py) aceita de 1 a 400 caracteres após remover espaços nas extremidades.

```bash
python3 lab.py ask faq "What is a pending charge?"
python3 lab.py ask priority "The application is waiting for proof of address."
python3 lab.py ask transaction "city taxi fare"
python3 lab.py ask unknown "test"
```

Abra **Playground → Case 1**. O comprovante de renda chegou, mas falta o de endereço. O resumo preservou essa diferença?

![Case 1. O modelo identificou o documento ausente.](images/06.png)

*Case 1. O modelo identificou o documento ausente.*

No segundo caso, receber os documentos não significa ter validado as assinaturas. Repare no verbo usado.

![Case 2. A análise ainda está em andamento.](images/07.png)

*Case 2. A análise ainda está em andamento.*

Agora confira a validação com o empregador. Um resumo que sugerisse aprovação seria um erro grave mesmo com HTTP 200.

![Case 3. A confirmação do vínculo ainda está pendente.](images/08.png)

*Case 3. A confirmação do vínculo ainda está pendente.*

Passe para FAQ. O destino continua o mesmo, mas a instrução de sistema pede uma explicação.

![FAQ 1. A resposta não presume que a cobrança pendente foi concluída.](images/09.png)

*FAQ 1. A resposta não presume que a cobrança pendente foi concluída.*

O exemplo do ciclo da fatura levou mais de um segundo. Vale investigar. Uma resposta lenta, sozinha, não demonstra que contratar capacidade resolveria o problema.

![FAQ 2. Os tempos do cliente e do SDK cobrem intervalos diferentes.](images/10.png)

*FAQ 2. Os tempos do cliente e do SDK cobrem intervalos diferentes.*

Pense em um cartão virtual ao ler a terceira resposta. Dizer que todo cartão é de plástico restringe demais a definição. Vale guardar esse caso no teste de qualidade.

![FAQ 3. A requisição funcionou, mas a explicação ficou incompleta.](images/11.png)

*FAQ 3. A requisição funcionou, mas a explicação ficou incompleta.*

Selecione Taxi. Para categorizar o lançamento, o Lambda segue direto para o classificador.

![Taxi. O endpoint de CPU retornou transport.](images/12.png)

*Taxi. O endpoint de CPU retornou transport.*

Compare a descrição do mercado com o vocabulário de treino. As palavras conhecidas tornam esse exemplo fácil.

![Market. A categoria retornada foi groceries.](images/13.png)

*Market. A categoria retornada foi groceries.*

Teste uma conta de luz. Os três exemplos demonstram o roteamento. Várias palavras também aparecem no treino, então os exemplos não medem a precisão para novos estabelecimentos.

![Power. A categoria é utilities. Essa rota não contabiliza tokens.](images/14.png)

*Power. A categoria é utilities. Essa rota não contabiliza tokens.*

Por fim, envie uma operação desconhecida. A chamada assinada chega à função, que interrompe o fluxo antes de invocar qualquer modelo.

![Invalid. HTTP 400 é o resultado esperado.](images/15.png)

*Invalid. HTTP 400 é o resultado esperado.*

### 4. Execute o teste de tráfego controlado

```bash
python3 lab.py run
```

Espere uma rejeição, três aquecimentos e 39 chamadas medidas. Em cada cenário, assim que um cliente termina uma requisição, ele inicia a próxima. É um teste curto em circuito fechado. Ele não mede uma taxa contínua de chegada nem a capacidade máxima.

![Steady. Um cliente envia nove resumos prioritários em sequência.](images/16.png)

*Steady. Um cliente envia nove resumos prioritários em sequência.*

Burst muda tanto a operação quanto a concorrência. Compare a distribuição dos tempos sem atribuir toda a diferença à concorrência.

![Burst. Três clientes dividem nove perguntas.](images/17.png)

*Burst. Três clientes dividem nove perguntas.*

O terminal chama o próximo cenário de Local. Isso identifica o modelo especializado da nossa implantação. Ele continua rodando remotamente no SageMaker.

![CPU. Nove classificações sem tokens generativos.](images/18.png)

*CPU. Nove classificações sem tokens generativos.*

Mixed alterna as tarefas. Conte quatro chamadas de CPU e oito gerações. As 12 usam a mesma API pública protegida por IAM.

![Mixed. O tipo de requisição determina o destino em cada linha.](images/19.png)

*Mixed. O tipo de requisição determina o destino em cada linha.*

Leia os códigos por grupo no CloudShell. Nesta repetição, as 39 chamadas de Steady, Burst, Local e Mixed retornaram 200. O erro da operação inválida é intencional e fica fora dessa conta.

![Resultados dos quatro grupos de tráfego.](images/infra-verify-request.png)

*Resultados dos quatro grupos de tráfego.*

### 5. Salve as medições e abra seu painel

Aguarde alguns minutos pelo CloudWatch. Se faltar uma série, repita metrics antes da limpeza. Gere o painel com o seu run.json. Se omitir o argumento, o script usará a amostra do GitHub.

```bash
python3 lab.py metrics
python3 replay.py run.json
pwd
```

Em **Actions → Download file**, informe o caminho exibido por pwd seguido de /report.html. Repita com /run.json se quiser os dados brutos. Abra o HTML localmente. **Você já pode ir à etapa 9** para interromper a cobrança e continuar offline.

### 6. Interprete os resultados

| Cenário | Clientes | HTTP 200 | Média em ms | p95 em ms | Chamadas/s |
|---|---:|---:|---:|---:|---:|
| Steady | 1 | 9 | 329,67 | 382 | 3,03 |
| Burst | 3 | 9 | 494,89 | 1033 | 5,44 |
| CPU | 3 | 9 | 81,22 | 128 | 33,71 |
| Mixed | 3 | 12 | 249,67 | 392 | 11,08 |

O cronômetro do cliente mede a ida e volta HTTP após a assinatura. O do SDK mede a chamada ao modelo dentro do Lambda, incluindo a leitura da resposta. Nenhum mede o tempo até o primeiro token.

![Mean. As 12 chamadas mistas levaram cerca de 250 ms em média.](images/20.png)

*Mean. As 12 chamadas mistas levaram cerca de 250 ms em média.*

A média mista esconde tarefas diferentes. Com 9 ou 12 observações, o p95 pelo método da posição mais próxima é o máximo. Repita com uma carga representativa antes de assumir um SLA.

![p95. A pergunta mais lenta levou 1.033 ms.](images/21.png)

*p95. A pergunta mais lenta levou 1.033 ms.*

Divida os sucessos pelo tempo total do cenário. Somar as durações dos clientes contaria os intervalos simultâneos mais de uma vez.

![Throughput. O cenário misto concluiu 12 chamadas em 1,083 segundo.](images/22.png)

*Throughput. O cenário misto concluiu 12 chamadas em 1,083 segundo.*

Confira o denominador. O teste inválido e os aquecimentos ficam fora do benchmark.

![Success. As 39 chamadas medidas retornaram HTTP 200.](images/23.png)

*Success. As 39 chamadas medidas retornaram HTTP 200.*

**Custo dos tokens registrados.** Incluindo os dois aquecimentos generativos, o Nova Micro processou 800 tokens de entrada e 496 de saída. Pelos preços acima, a geração custaria cerca de US$ 0,00009744. O endpoint de CPU foi a parte mais cara do teste. Execute `python3 code/check.py` para conferir a amostra publicada offline.

### 7. Concilie o CloudWatch com o cliente

Abra **CloudWatch → Metrics → All metrics → Lambda → By Function Name**. Selecione a função do lab, períodos de um minuto e Sum para Invocations. Executamos apenas o benchmark. Se você fez as quatro chamadas manuais, espere invocações adicionais.

![Lambda calls. 39 medidas + 3 aquecimentos + 1 inválida = 43.](images/24.png)

*Lambda calls. 39 medidas + 3 aquecimentos + 1 inválida = 43.*

Mude para Duration e Average. Uma execução do Lambda pode incluir validação e espera pela rede. O cliente ainda aguarda o gateway.

![Duration. A média registrada em um minuto foi de 205,83 ms.](images/25.png)

*Duration. A média registrada em um minuto foi de 205,83 ms.*

Filtre por EndpointName e VariantName **AllTraffic**. A primeira exportação mostrou 13 invocações. Uma segunda consulta ao mesmo minuto retornou 14, exatamente nove chamadas de CPU, quatro classificações mistas e um aquecimento. O JSON contém as duas leituras.

![Endpoint calls. O CloudWatch retornou 14 invocações após a consolidação.](images/26.png)

*Endpoint calls. O CloudWatch retornou 14 invocações após a consolidação.*

ModelLatency usa microssegundos. Converta o valor antes de comparar com o cliente. As amostras e as janelas de agregação também precisam coincidir.

![Model latency. 5.180,07 µs equivalem a cerca de 5,18 ms.](images/27.png)

*Model latency. 5.180,07 µs equivalem a cerca de 5,18 ms.*

### 8. Compare custos e dimensione unidades de modelo

Abra **Cost explorer** no FinRoute. São estimativas editáveis, separadas do console de cobrança da AWS. Multiplique as gerações diárias pelos dias e pelas médias de tokens de entrada e saída. Aplique o preço de cada tipo. Some as horas de CPU à parte. Gastar o mesmo valor não torna as duas rotas equivalentes.

![Pilot. Com duas horas por dia, a hospedagem de CPU soma US$ 6,90 em 30 dias.](images/28.png)

*Pilot. Com duas horas por dia, a hospedagem de CPU soma US$ 6,90 em 30 dias.*

Growing considera oito horas diárias. Para isso, seria preciso gerenciar o ciclo de vida do endpoint. O endpoint criado no lab permanece ativo até a exclusão.

![Growing. Altere as horas e a demanda de tokens separadamente.](images/29.png)

*Growing. Altere as horas e a demanda de tokens separadamente.*

Busy considera 100 mil gerações por dia. Os prompts curtos deixam o gasto com tokens baixo. Experimente outros preços para avaliar a sensibilidade e meça o consumo real dos seus prompts antes de projetar.

![Busy. Doze horas diárias de CPU custam US$ 41,40 neste exemplo.](images/30.png)

*Busy. Doze horas diárias de CPU custam US$ 41,40 neste exemplo.*

Mantenha a demanda e selecione Always on. A diferença vem das 360 horas adicionais de hospedagem. Nenhum cenário comprova que uma CPU suporta esse volume.

![Always on. Um mês de 30 dias soma 720 horas de hospedagem.](images/31.png)

*Always on. Um mês de 30 dias soma 720 horas de hospedagem.*

![Limites ilustrativos de vazão. Não são especificações do Nova Micro nem uma cotação da AWS.](architecture/capacity-pt.png)

*Limites ilustrativos de vazão. Não são especificações do Nova Micro nem uma cotação da AWS.* · [SVG](architecture/capacity-pt.svg)

Antes de considerar [Provisioned Throughput](https://docs.aws.amazon.com/bedrock/latest/userguide/prov-throughput.html), confirme modelo, versão, região, cotas e condições de contratação. Consulte a opção no console do Bedrock sem fazer uma compra. A calculadora usa um modelo hipotético compatível. Chamadas reais à capacidade provisionada exigem o ARN do modelo provisionado e permissões IAM adequadas.

1. Divida o pico de tokens de entrada por minuto pelo limite de entrada de uma unidade de modelo (MU) e arredonde para cima.
2. Repita para a saída. Respostas mais longas podem mudar o fator limitante.
3. Use o maior resultado como estimativa inicial. Valide com as condições do serviço e as latências medidas.

![Input bound. Sessenta mil tokens de entrada por minuto exigem três unidades fictícias.](images/32.png)

*Input bound. Sessenta mil tokens de entrada por minuto exigem três unidades fictícias.*

Em Output bound, 30 mil tokens de entrada e 12 mil de saída por minuto exigem duas e três unidades, respectivamente. As mesmas unidades atendem às duas dimensões.

![Output bound. Use três unidades em vez de cinco.](images/33.png)

*Output bound. Use três unidades em vez de cinco.*

Balanced chega exatamente aos dois limites. Um pequeno aumento em qualquer uma das dimensões pode exigir outra unidade.

![Balanced. Duas unidades não deixam folga nessa conta simplificada.](images/34.png)

*Balanced. Duas unidades não deixam folga nessa conta simplificada.*

Peak pede seis unidades. Com preço fictício de US$ 2 por MU-hora, a cobertura total custa US$ 12 por hora ou US$ 8.640 por 720 horas. Para o **mesmo modelo elegível e perfil de tokens**, divida esse preço por hora pelo custo sob demanda por geração. A US$ 0,002 por geração, o equilíbrio seria de 6 mil gerações por hora. Confira se esse volume cabe na reserva.

![Peak. Inclua as horas ociosas no custo da reserva.](images/35.png)

*Peak. Inclua as horas ociosas no custo da reserva.*

Mantenha o pico e reduza a alocação para três. Overflow mostra o déficit. Em produção, o roteador poderia enfileirar o excedente ou chamar outro destino sob demanda, se a política permitisse. Evite processamento duplicado. O lab não implementa failover automático.

![Overflow. Faltariam três unidades nas condições simuladas.](images/36.png)

*Overflow. Faltariam três unidades nas condições simuladas.*

### 9. Exclua os recursos e confira

Na mesma pasta do CloudShell, execute o comando mesmo se a implantação falhar. Baixe o relatório antes. Mantenha o terminal aberto durante a exclusão.

```bash
python3 lab.py clean
```

Espere **Endpoint absent** e a confirmação final. Procure o prefixo finroute- da sua execução em Endpoints, Endpoint configurations e Models do SageMaker. Confira Lambda, API Gateway, S3, funções IAM, EventBridge Scheduler e grupos de logs do CloudWatch. O script apaga o conteúdo do bucket do lab. Não armazene outros arquivos nele. As métricas expiram separadamente. Remova a cópia temporária no CloudShell só depois da conferência.

Confira as duas mensagens finais no CloudShell. Endpoint absent confirma a remoção da instância hospedada. A mensagem seguinte registra o fim da limpeza dos recursos auxiliares.

![Fim da limpeza no CloudShell.](images/infra-cleanup-cloudshell.png)

*Fim da limpeza no CloudShell.*

## Se algo der errado

- **403** — Confira região, credenciais temporárias e execute-api:Invoke. Mantenha IAM habilitado.
- **502** — Consulte o erro e os logs da função e do endpoint. Confira disponibilidade do Nova Micro, permissões e InService. Faça a limpeza antes de repetir uma implantação com falha.
- **Métricas ausentes** — Aguarde a ingestão e repita metrics. Os números incluem a última hora desse identificador. Se a limpeza for interrompida, preserve .session e repita clean.

## Dicas para o exame

> **1. Demanda imprevisível.** Comece com inferência sob demanda e verifique as cotas. Baixo volume por si só não garante latência.

> **2. Demanda contínua.** Compare taxas medidas de tokens e custo do compromisso para o mesmo modelo antes de reservar capacidade.

> **3. Classificação específica.** Considere um endpoint especializado para um conjunto pequeno de categorias. Valide precisão e custo ocioso.

## Resumo

O FinRoute precisava de uma explicação, um resumo fiel e uma categoria. Usamos geração sob demanda nos dois primeiros casos e um classificador de CPU no terceiro. Agora falta saber se o volume de análises é estável a ponto de justificar um compromisso. Poucos segundos de teste ajudam a conferir as rotas. Para decidir uma compra, use um histórico mais longo.
