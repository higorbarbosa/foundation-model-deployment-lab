# FinRoute · Code guide / Guia do código

Run commands from the repository root in CloudShell, us-east-1. Use synthetic text only. / Execute na raiz do repositório no CloudShell, us-east-1. Use somente texto fictício.

| File / Arquivo | Responsibility / Responsabilidade |
|---|---|
| [lab.py](../lab.py) | Deployment, status, timer and cleanup / Implantação, estado, agendamento e limpeza |
| [examples.json](examples.json) | Twelve labeled purchases / Doze compras rotuladas |
| [inference.py](inference.py) | TF-IDF and MultinomialNB in the AWS scikit-learn image / Classificador na imagem scikit-learn da AWS |
| [handler.py](handler.py) | Validates input, routes and times SDK calls / Valida a entrada, encaminha e mede as chamadas |
| [api.py](api.py) | IAM HTTP API, signed client, benchmark and metrics / API HTTP com IAM, cliente assinado, teste e métricas |
| [replay.py](../replay.py) | Embeds a local recording into [viewer.html](../viewer.html) / Incorpora a execução local ao painel |
| [check.py](check.py) | Offline checks for the published run / Verifica a amostra publicada sem acessar a AWS |

Python 3.9+ with boto3 in CloudShell. The Lambda Python 3.12 runtime supplies boto3. The hosted image supplies scikit-learn. Local replay uses only the Python standard library. No web server or AWS keys are needed. Never publish .session or private requests.

Use Python 3.9+ com boto3 no CloudShell. O ambiente Python 3.12 do Lambda inclui boto3. A imagem de inferência fornece scikit-learn. A reprodução local usa apenas a biblioteca padrão do Python. Dispensa servidor web e chaves AWS. Não publique .session nem requisições privadas.

The endpoint receives only the transaction text. The generative route sends the prompt to Bedrock. Never accept an arbitrary destination ARN. Client-supplied operation names are for demonstration. Authorize each operation separately before production use.

O endpoint recebe apenas o texto da transação. A rota generativa envia o prompt ao Bedrock. Não aceite um ARN de destino arbitrário. Os nomes de operação enviados pelo cliente servem para demonstração. Em produção, autorize cada operação separadamente.
